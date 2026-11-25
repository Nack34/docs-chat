import numpy as np
import pytest

from app.chunking import chunk_pages
from app.embeddings import LocalEmbedder
from app.pdf import extract_pages
from app.store import MemoryStore, PgVectorStore
from tests.conftest import PG_URL, requires_pg

QUESTIONS = [
    ("¿Cuánto es el viático diario en el país?", 2),
    ("cuanto dinero me dan por dia si viajo al exterior", 2),
    ("¿En cuántos días tengo que rendir los gastos?", 3),
    ("¿Qué pasa si cancelo un viaje?", 4),
    ("¿Con cuánta anticipación se aprueba un viaje?", 1),
]


def index(store, sample_pdf):
    embedder = LocalEmbedder()
    chunks = chunk_pages(extract_pages(sample_pdf), size=300, overlap=60)
    store.add_document("policy.pdf", 4, chunks, embedder.embed([c.text for c in chunks]))
    return embedder


def check_store(store, sample_pdf):
    embedder = index(store, sample_pdf)
    for question, page in QUESTIONS:
        hits = store.search(embedder.embed([question])[0], k=2)
        assert page in [h.page for h in hits], question
    assert store.list_documents()[0].chunks > 0
    doc_id = store.list_documents()[0].id
    assert store.search(embedder.embed(["viático"])[0], k=3, document_ids=[999]) == []
    assert store.delete_document(doc_id)
    assert store.list_documents() == []


def test_local_embeddings_are_normalized_and_deterministic():
    e = LocalEmbedder()
    a, b = e.embed(["Rendición de gastos", "rendicion de gastos"])
    assert np.isclose(np.linalg.norm(a), 1)
    assert np.allclose(a, b)  # accents and case don't matter


def test_memory_store_finds_the_right_pages(sample_pdf):
    check_store(MemoryStore(), sample_pdf)


@requires_pg
def test_pgvector_store_finds_the_right_pages(sample_pdf):
    store = PgVectorStore(PG_URL, LocalEmbedder.dim, LocalEmbedder.name)
    for doc in store.list_documents():
        store.delete_document(doc.id)
    check_store(store, sample_pdf)


@pytest.mark.parametrize("k", [1, 3])
def test_search_returns_k_hits_sorted(sample_pdf, k):
    store = MemoryStore()
    embedder = index(store, sample_pdf)
    hits = store.search(embedder.embed(["viático"])[0], k=k)
    assert len(hits) == k
    assert [h.score for h in hits] == sorted([h.score for h in hits], reverse=True)
