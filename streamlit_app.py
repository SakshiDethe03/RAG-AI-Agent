import json
import os
import time
from pathlib import Path

import inngest
import requests
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

st.set_page_config(page_title="RAG Ingest PDF", page_icon="📄", layout="centered")


@st.cache_resource
def get_inngest_client() -> inngest.Inngest:
    return inngest.Inngest(app_id="rag_app", is_production=False)


def save_uploaded_pdf(file) -> Path:
    uploads_dir = Path("uploads")
    uploads_dir.mkdir(parents=True, exist_ok=True)
    file_path = uploads_dir / Path(file.name).name
    file_bytes = file.getbuffer()
    file_path.write_bytes(file_bytes)
    return file_path


def send_rag_ingest_event(pdf_path: Path) -> str:
    client = get_inngest_client()
    result = client.send_sync(
        inngest.Event(
            name="rag/ingest_pdf",
            data={
                "pdf_path": str(pdf_path.resolve()),
                "source_id": pdf_path.name,
            },
        )
    )
    return result[0]


def send_rag_query_event(question: str, top_k: int) -> str:
    client = get_inngest_client()
    result = client.send_sync(
        inngest.Event(
            name="rag/query_pdf_ai",
            data={
                "question": question,
                "top_k": top_k,
            },
        )
    )
    return result[0]


def _inngest_api_base() -> str:
    # Local dev server default; configurable via env
    return os.getenv("INNGEST_API_BASE", "http://127.0.0.1:8288/v1").rstrip("/")


def fetch_runs(event_id: str) -> list[dict]:
    url = f"{_inngest_api_base()}/events/{event_id}/runs"
    resp = requests.get(url, headers={"Cache-Control": "no-cache"}, timeout=10)
    resp.raise_for_status()
    data = resp.json()
    return data.get("data", [])


def _parse_run_output(raw_output: object) -> dict:
    """Normalize Inngest run output whether it arrives as a dict, JSON string, or wrapped body."""
    if raw_output is None:
        return {}
    parsed = raw_output
    if isinstance(parsed, str):
        try:
            parsed = json.loads(parsed)
        except json.JSONDecodeError:
            return {"answer": parsed}
    if not isinstance(parsed, dict):
        return {}

    for key in ("body", "data", "output"):
        if "answer" not in parsed and key in parsed:
            nested = parsed[key]
            if isinstance(nested, str):
                try:
                    nested = json.loads(nested)
                except json.JSONDecodeError:
                    pass
            if isinstance(nested, dict):
                return nested
    return parsed


def wait_for_run_output(event_id: str, timeout_s: float = 120.0, poll_interval_s: float = 0.5) -> dict:
    start = time.time()
    completed_seen_at: float | None = None
    last_status = None
    while True:
        runs = fetch_runs(event_id)
        if runs:
            run = runs[0]
            status = run.get("status")
            last_status = status or last_status
            status_norm = str(status or "").strip().lower()
            if status_norm in ("completed", "succeeded", "success", "finished"):
                parsed = _parse_run_output(run.get("output"))
                if parsed:
                    return parsed
                if completed_seen_at is None:
                    completed_seen_at = time.time()
                elif time.time() - completed_seen_at >= 20.0:
                    return parsed
            if status_norm in ("failed", "cancelled", "canceled"):
                raise RuntimeError(f"Function run {status}: {run.get('output')}")
        if time.time() - start > timeout_s:
            raise TimeoutError(f"Timed out waiting for run output (last status: {last_status})")
        time.sleep(poll_interval_s)


st.title("Upload a PDF to Ingest")
uploaded = st.file_uploader("Choose a PDF", type=["pdf"], accept_multiple_files=False)

if uploaded is not None:
    file_key = (uploaded.name, uploaded.size)
    if st.session_state.get("last_ingested_file") != file_key:
        try:
            with st.spinner("Uploading and triggering ingestion..."):
                path = save_uploaded_pdf(uploaded)
                event_id = send_rag_ingest_event(path)
                wait_for_run_output(event_id)
                st.session_state["last_ingested_file"] = file_key
                st.session_state["last_ingested_name"] = path.name
        except Exception as exc:
            st.error(f"Failed to ingest PDF: {exc}")
    if st.session_state.get("last_ingested_file") == file_key:
        st.success(f"Ingested: {st.session_state.get('last_ingested_name', uploaded.name)}")
        st.caption("You can upload another PDF if you like.")

st.divider()
st.title("Ask a question about your PDFs")

with st.form("rag_query_form"):
    question = st.text_input("Your question")
    top_k = st.number_input("How many chunks to retrieve", min_value=1, max_value=100, value=5, step=1)
    submitted = st.form_submit_button("Ask")

if submitted and question.strip():
    try:
        with st.spinner("Sending event and generating answer..."):
            event_id = send_rag_query_event(question.strip(), int(top_k))
            output = wait_for_run_output(event_id)
            st.session_state["last_query_result"] = {
                "event_id": event_id,
                "answer": output.get("answer", ""),
                "sources": output.get("sources", []),
                "raw_output": output,
            }
    except Exception as exc:
        st.error(f"Failed to get answer from Inngest: {exc}")

if "last_query_result" in st.session_state:
    result = st.session_state["last_query_result"]
    st.subheader("Answer")
    st.write(result["answer"] or "(No answer)")
    if result["sources"]:
        st.caption("Sources")
        for s in result["sources"]:
            st.write(f"- {s}")
    if not result["answer"] and result.get("event_id"):
        if st.button("Refresh answer from Inngest"):
            try:
                refreshed = wait_for_run_output(result["event_id"], timeout_s=25.0)
                st.session_state["last_query_result"] = {
                    "event_id": result["event_id"],
                    "answer": refreshed.get("answer", ""),
                    "sources": refreshed.get("sources", []),
                    "raw_output": refreshed,
                }
                st.rerun()
            except Exception as exc:
                st.error(f"Could not refresh run output: {exc}")
        with st.expander("Debug run details"):
            st.json({"event_id": result["event_id"], "raw_output": result.get("raw_output")})
