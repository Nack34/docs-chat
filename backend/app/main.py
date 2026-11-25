"""HTTP API: upload PDFs, list/delete them, and ask questions with cited answers."""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime
from functools import lru_cache

from fastapi import Depends, FastAPI, HTTPException, UploadFile
from pydantic import BaseModel, Field

from app.chunking import chunk_pages
from app.config import Settings, get_settings
from app.embeddings import Embedder, make_embedder
from app.llm import LLM, cited_sources, make_llm
from app.pdf import InvalidPdf, extract_pages
from app.store import MemoryStore, PgVectorStore, Store

app = FastAPI(title="Docs Chat", version="1.0.0", description="Ask questions about your PDFs, with cited answers.")


@lru_cache
def get_embedder() -> Embedder:
    s = get_settings()
    return make_embedder(s.embeddings, s.openai_api_key)


@lru_cache
def get_store() -> Store:
    s = get_settings()
    if not s.database_url:
        return MemoryStore()
    embedder = get_embedder()
    return PgVectorStore(s.database_url, embedder.dim, embedder.name)


@lru_cache
def get_llm() -> LLM:
    s = get_settings()
    return make_llm(s.llm_provider, s.llm_model, s.anthropic_api_key, s.openai_api_key)


class DocumentOut(BaseModel):
    id: int
    filename: str
    pages: int
    chunks: int
    created_at: datetime


class AskIn(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    document_ids: list[int] | None = None


class SourceOut(BaseModel):
    number: int
    document_id: int
    filename: str
    page: int
    text: str
    score: float
    cited: bool


class AskOut(BaseModel):
    answer: str
    sources: list[SourceOut]
    provider: str


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "llm": get_llm().name, "embeddings": get_embedder().name}


@app.post("/documents", response_model=DocumentOut, status_code=201)
async def upload(
    file: UploadFile,
    settings: Settings = Depends(get_settings),
    store: Store = Depends(get_store),
    embedder: Embedder = Depends(get_embedder),
):
    if not (file.filename or "").lower().endswith(".pdf"):
        raise HTTPException(415, "Only PDF files are supported")
    data = await file.read(settings.max_upload_mb * 1024 * 1024 + 1)
    if len(data) > settings.max_upload_mb * 1024 * 1024:
        raise HTTPException(413, f"The file is larger than {settings.max_upload_mb} MB")
    try:
        pages = extract_pages(data)
    except InvalidPdf as exc:
        raise HTTPException(422, str(exc)) from exc
    chunks = chunk_pages(pages, settings.chunk_size, settings.chunk_overlap)
    vectors = embedder.embed([c.text for c in chunks])
    info = store.add_document(file.filename, pages[-1][0], chunks, vectors)
    return asdict(info)


@app.get("/documents", response_model=list[DocumentOut])
def list_documents(store: Store = Depends(get_store)):
    return [asdict(d) for d in store.list_documents()]


@app.delete("/documents/{document_id}", status_code=204)
def delete_document(document_id: int, store: Store = Depends(get_store)):
    if not store.delete_document(document_id):
        raise HTTPException(404, "Document not found")


@app.post("/ask", response_model=AskOut)
def ask(
    body: AskIn,
    settings: Settings = Depends(get_settings),
    store: Store = Depends(get_store),
    embedder: Embedder = Depends(get_embedder),
    llm: LLM = Depends(get_llm),
):
    if not store.list_documents():
        raise HTTPException(409, "Upload a PDF first")
    hits = store.search(embedder.embed([body.question])[0], settings.top_k, body.document_ids)
    answer = llm.answer(body.question, hits)
    cited = set(cited_sources(answer, len(hits)))
    return AskOut(
        answer=answer,
        provider=llm.name,
        sources=[
            SourceOut(
                number=i,
                document_id=h.document_id,
                filename=h.filename,
                page=h.page,
                text=h.text,
                score=round(h.score, 4),
                cited=i in cited,
            )
            for i, h in enumerate(hits, 1)
        ],
    )
