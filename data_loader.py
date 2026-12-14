from pathlib import Path

from openrouter import OpenRouter
from llama_index.readers.file import PDFReader
from llama_index.core.node_parser import SentenceSplitter
from dotenv import load_dotenv

load_dotenv()

client = OpenRouter()

reader = PDFReader()

EMBED_MODEL = "text-embedding-3-large"
EMBED_DIM = 3072

splitter = SentenceSplitter(chunk_size=1000, chunk_overlap=0)

def load_and_chunk_pdf(path: str | Path) -> list[str]:
    docs = reader.load_data(file=Path(path))
    texts = [d.text for d in docs if getattr(d, "text", None)]
    chunks = []
    for t in texts:
        chunks.extend(splitter.split_text(t))
    return chunks

def embed_text(texts: list[str]) -> list[list[float]]:
    if not texts:
        return []
    response = client.embeddings.generate(
        model=EMBED_MODEL,
        input=texts,
    )
    return [item.embedding for item in response.data]
