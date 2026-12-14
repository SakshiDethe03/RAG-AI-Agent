import pydantic

class RAGChunkAndSrc(pydantic.BaseModel):
    chunks: list[str]
    source_id: str | None = None

class RAGUpsertResult(pydantic.BaseModel):
    ingested: int
    source_id: str | None = None
    chunks: list[str] = []

class RAGIngestPathRequest(pydantic.BaseModel):
    pdf_path: str
    source_id: str | None = None

class RAGSearchResult(pydantic.BaseModel):
    contexts: list[str]
    sources: list[str]

class RAGQueryResult(pydantic.BaseModel):
    answer: str
    sources: list[str]
    num_contexts: int