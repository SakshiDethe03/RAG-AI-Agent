import base64
import logging
import os
import tempfile
import uuid
from pathlib import Path

import httpx
import inngest
import inngest.fast_api
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from inngest.experimental import ai

from custom_types import RAGChunkAndSrc, RAGIngestPathRequest, RAGQueryResult, RAGSearchResult, RAGUpsertResult
from data_loader import embed_text, load_and_chunk_pdf
from vector_db import QdrantStorage

load_dotenv()

UPLOAD_DIR = Path(__file__).resolve().parent / "uploads"
INNGEST_API_BASE_URL = os.getenv("INNGEST_BASE_URL", "http://127.0.0.1:8288").rstrip("/")

# Initialize FastAPI
app = FastAPI(title="RAG AI Agent API")

# Initialize Inngest client
inngest_client = inngest.Inngest(
    app_id="rag_app",
    logger=logging.getLogger("uvicorn"),
    is_production=False,
    serializer=inngest.PydanticSerializer(),
)


def _save_base64_pdf(pdf_base64: str, filename: str) -> Path:
    """Decode base64 PDF content into a temporary file and return its path."""
    raw_bytes = base64.b64decode(pdf_base64)
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    safe_name = Path(filename).name or "upload.pdf"
    with tempfile.NamedTemporaryFile(
        dir=UPLOAD_DIR,
        prefix=f"{uuid.uuid4().hex}_",
        suffix=f"_{safe_name}",
        delete=False,
    ) as tmp:
        tmp.write(raw_bytes)
        return Path(tmp.name)


async def _send_ingest_event(pdf_path: str, source_id: str) -> list[str]:
    """Send a rag/ingest_pdf event to Inngest and return the created event IDs."""
    try:
        return await inngest_client.send(
            inngest.Event(
                name="rag/ingest_pdf",
                data={
                    "pdf_path": pdf_path,
                    "source_id": source_id,
                },
            )
        )
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Failed to send event to Inngest (ensure Inngest Dev Server is running): {exc}",
        ) from exc


# Define Inngest function
@inngest_client.create_function(
    fn_id="rag-ingest-pdf",
    trigger=inngest.TriggerEvent(event="rag/ingest_pdf"),
)
async def rag_ingest_pdf(ctx: inngest.Context):
    def _load() -> RAGChunkAndSrc:
        pdf_path = ctx.event.data.get("pdf_path")
        pdf_base64 = ctx.event.data.get("pdf_base64")
        cleanup_temp = False

        if pdf_path:
            resolved_path = Path(str(pdf_path))
            if not resolved_path.is_file():
                raise FileNotFoundError(f"PDF file not found: {resolved_path}")
            source_id = str(ctx.event.data.get("source_id") or resolved_path)
        elif pdf_base64:
            filename = str(ctx.event.data.get("filename") or "upload.pdf")
            resolved_path = _save_base64_pdf(str(pdf_base64), filename)
            source_id = str(ctx.event.data.get("source_id") or filename)
            cleanup_temp = True
        else:
            raise ValueError("Event data must include 'pdf_path' or 'pdf_base64'.")

        try:
            chunks = load_and_chunk_pdf(resolved_path)
        finally:
            if cleanup_temp and resolved_path.exists():
                resolved_path.unlink(missing_ok=True)

        return RAGChunkAndSrc(chunks=chunks, source_id=source_id)

    def _upsert(data: RAGChunkAndSrc) -> RAGUpsertResult:
        chunks = data.chunks
        source_id = data.source_id or "unknown"
        vecs = embed_text(chunks)
        ids = [str(uuid.uuid5(uuid.NAMESPACE_URL, f"{source_id}: {i}")) for i in range(len(chunks))]
        payloads = [{"source": source_id, "text": chunks[i]} for i in range(len(chunks))]
        if ids:
            QdrantStorage().upsert(ids, vecs, payloads)
        return RAGUpsertResult(ingested=len(chunks), source_id=source_id, chunks=chunks)

    chunks_and_src = await ctx.step.run("load-and-chunk", _load, output_type=RAGChunkAndSrc)
    ingested = await ctx.step.run(
        "embed-and-upsert",
        lambda: _upsert(chunks_and_src),
        output_type=RAGUpsertResult,
    )
    return ingested.model_dump()


@app.post("/api/ingest-pdf")
async def ingest_pdf_upload(
    file: UploadFile = File(..., description="PDF file to ingest"),
    source_id: str | None = Form(None, description="Optional source identifier"),
):
    """Upload a PDF file and trigger the rag-ingest-pdf Inngest workflow."""
    filename = Path(file.filename or "").name
    if not filename.lower().endswith(".pdf") and file.content_type != "application/pdf":
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded PDF file is empty.")

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    safe_name = filename or "upload.pdf"
    if not safe_name.lower().endswith(".pdf"):
        safe_name = f"{safe_name}.pdf"
    saved_path = UPLOAD_DIR / f"{uuid.uuid4().hex}_{safe_name}"
    saved_path.write_bytes(content)

    resolved_source_id = source_id or safe_name
    event_ids = await _send_ingest_event(str(saved_path), resolved_source_id)
    return {
        "status": "queued",
        "event_ids": event_ids,
        "pdf_path": str(saved_path),
        "source_id": resolved_source_id,
    }


@app.post("/api/ingest-pdf-path")
async def ingest_pdf_by_path(payload: RAGIngestPathRequest):
    """Trigger the rag-ingest-pdf Inngest workflow for an existing local PDF path."""
    pdf_file = Path(payload.pdf_path)
    if not pdf_file.is_file():
        raise HTTPException(status_code=404, detail=f"PDF file not found: {payload.pdf_path}")

    resolved_source_id = payload.source_id or payload.pdf_path
    event_ids = await _send_ingest_event(str(pdf_file), resolved_source_id)
    return {
        "status": "queued",
        "event_ids": event_ids,
        "pdf_path": str(pdf_file),
        "source_id": resolved_source_id,
    }


@app.get("/api/ingest-status/{event_id}")
async def get_ingest_status(event_id: str):
    """Fetch the Inngest run status and output data for a given event_id."""
    url = f"{INNGEST_API_BASE_URL}/v1/events/{event_id}/runs"
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.get(url)
            resp.raise_for_status()
            return resp.json()
    except httpx.HTTPError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Could not fetch run status from Inngest at {url}: {exc}",
        ) from exc
        
@inngest_client.create_function(
    fn_id="RAG: Query PDF",
    trigger=inngest.TriggerEvent(event="rag/query_pdf_ai"),
)
async def rag_query_pdf_ai(ctx: inngest.Context) -> dict[str, object]:
    def search(question: str, top_k: int = 5) -> RAGSearchResult:
        query_vec = embed_text([question])[0]
        store = QdrantStorage()
        found = store.search(query_vec, top_k)
        return RAGSearchResult(contexts=found["contexts"], sources=found["sources"])

    question = ctx.event.data["question"]
    top_k = int(ctx.event.data.get("top_k", 5))

    found = await ctx.step.run("embed-and-search", lambda: search(question, top_k), output_type=RAGSearchResult)

    context_block = "\n\n".join(f"- {c}" for c in found.contexts)

    user_content = (
        "Use the following context to answer the question.\n\n"
        f"Context:\n{context_block}\n\n"
        f"Question: {question}\n"
        "Answer concisely using the context above."
    )

    openrouter_api_key = os.getenv("OPENROUTER_API_KEY")
    if not openrouter_api_key:
        raise ValueError("OPENROUTER_API_KEY environment variable is not set.")

    adapter = ai.openai.Adapter(
        auth_key=openrouter_api_key,
        base_url="https://openrouter.ai/api/v1",
        model="nvidia/nemotron-3-ultra-550b-a55b:free",
    )

    res = await ctx.step.ai.infer(
        "llm-answer",
        adapter=adapter,
        body={
            "max_tokens": 1024,
            "temperature": 0.2,
            "messages": [
                {"role": "system", "content": "You answer questions using only the provided context."},
                {"role": "user", "content": user_content},
            ],
        },
    )

    answer = (res["choices"][0]["message"]["content"] or "").strip()
    return RAGQueryResult(
        answer=answer,
        sources=found.sources,
        num_contexts=len(found.contexts),
    ).model_dump()


# Register Inngest functions with FastAPI
inngest.fast_api.serve(
    app,
    inngest_client,
    [rag_ingest_pdf, rag_query_pdf_ai],
)
