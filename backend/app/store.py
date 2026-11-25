"""Vector storage: PostgreSQL + pgvector in production, an in-memory store for tests and quick runs."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Protocol

import numpy as np
from pgvector.sqlalchemy import Vector
from sqlalchemy import DateTime, ForeignKey, Integer, String, Text, create_engine, delete, func, select, text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker

from app.chunking import Chunk


@dataclass
class DocumentInfo:
    id: int
    filename: str
    pages: int
    chunks: int
    created_at: datetime


@dataclass
class Hit:
    document_id: int
    filename: str
    page: int
    text: str
    score: float  # cosine similarity, 1 = identical


class Store(Protocol):
    def add_document(self, filename: str, pages: int, chunks: list[Chunk], vectors: np.ndarray) -> DocumentInfo: ...
    def list_documents(self) -> list[DocumentInfo]: ...
    def delete_document(self, document_id: int) -> bool: ...
    def search(self, vector: np.ndarray, k: int, document_ids: list[int] | None = None) -> list[Hit]: ...


class MemoryStore:
    def __init__(self) -> None:
        self._docs: dict[int, DocumentInfo] = {}
        self._rows: list[tuple[int, Chunk, np.ndarray]] = []
        self._next = 1

    def add_document(self, filename, pages, chunks, vectors):
        info = DocumentInfo(self._next, filename, pages, len(chunks), datetime.now(UTC))
        self._docs[info.id] = info
        self._rows += [(info.id, c, v) for c, v in zip(chunks, vectors, strict=True)]
        self._next += 1
        return info

    def list_documents(self):
        return sorted(self._docs.values(), key=lambda d: d.created_at, reverse=True)

    def delete_document(self, document_id):
        existed = self._docs.pop(document_id, None) is not None
        self._rows = [r for r in self._rows if r[0] != document_id]
        return existed

    def search(self, vector, k, document_ids=None):
        rows = [r for r in self._rows if document_ids is None or r[0] in document_ids]
        if not rows:
            return []
        matrix = np.stack([r[2] for r in rows])
        scores = matrix @ vector / (np.linalg.norm(matrix, axis=1) * (np.linalg.norm(vector) or 1) + 1e-12)
        best = np.argsort(scores)[::-1][:k]
        return [
            Hit(rows[i][0], self._docs[rows[i][0]].filename, rows[i][1].page, rows[i][1].text, float(scores[i]))
            for i in best
        ]


class Base(DeclarativeBase):
    pass


def _tables(dim: int):
    class DocumentRow(Base):
        __tablename__ = "documents"
        id: Mapped[int] = mapped_column(primary_key=True)
        filename: Mapped[str] = mapped_column(String(255))
        pages: Mapped[int] = mapped_column(Integer)
        embedding_model: Mapped[str] = mapped_column(String(80))
        created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(UTC))

    class ChunkRow(Base):
        __tablename__ = "chunks"
        id: Mapped[int] = mapped_column(primary_key=True)
        document_id: Mapped[int] = mapped_column(ForeignKey("documents.id", ondelete="CASCADE"), index=True)
        page: Mapped[int] = mapped_column(Integer)
        position: Mapped[int] = mapped_column(Integer)
        content: Mapped[str] = mapped_column(Text)
        embedding = mapped_column(Vector(dim))

    return DocumentRow, ChunkRow


class PgVectorStore:
    """Cosine search with pgvector's `<=>` operator and an HNSW index."""

    def __init__(self, url: str, dim: int, model_name: str) -> None:
        self.engine = create_engine(url, pool_pre_ping=True)
        self.Session = sessionmaker(self.engine, expire_on_commit=False)
        self.model_name = model_name
        Base.metadata.clear()
        self.Document, self.Chunk = _tables(dim)
        with self.engine.begin() as conn:
            conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        Base.metadata.create_all(self.engine)
        with self.engine.begin() as conn:
            conn.execute(
                text(
                    "CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw ON chunks USING hnsw (embedding vector_cosine_ops)"
                )
            )

    def add_document(self, filename, pages, chunks, vectors):
        with self.Session.begin() as s:
            doc = self.Document(filename=filename, pages=pages, embedding_model=self.model_name)
            s.add(doc)
            s.flush()
            s.add_all(
                self.Chunk(document_id=doc.id, page=c.page, position=c.index, content=c.text, embedding=v.tolist())
                for c, v in zip(chunks, vectors, strict=True)
            )
            return DocumentInfo(doc.id, filename, pages, len(chunks), doc.created_at)

    def list_documents(self):
        with self.Session() as s:
            rows = s.execute(
                select(self.Document, func.count(self.Chunk.id))
                .outerjoin(self.Chunk, self.Chunk.document_id == self.Document.id)
                .group_by(self.Document.id)
                .order_by(self.Document.created_at.desc())
            ).all()
            return [DocumentInfo(d.id, d.filename, d.pages, n, d.created_at) for d, n in rows]

    def delete_document(self, document_id):
        with self.Session.begin() as s:
            s.execute(delete(self.Chunk).where(self.Chunk.document_id == document_id))
            return s.execute(delete(self.Document).where(self.Document.id == document_id)).rowcount > 0

    def search(self, vector, k, document_ids=None):
        distance = self.Chunk.embedding.cosine_distance(vector.tolist())
        query = (
            select(self.Chunk, self.Document.filename, distance.label("distance"))
            .join(self.Document, self.Document.id == self.Chunk.document_id)
            .order_by(distance)
            .limit(k)
        )
        if document_ids:
            query = query.where(self.Chunk.document_id.in_(document_ids))
        with self.Session() as s:
            return [
                Hit(c.document_id, filename, c.page, c.content, 1 - float(dist))
                for c, filename, dist in s.execute(query).all()
            ]
