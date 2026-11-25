# Docs Chat

Ask questions about your PDFs and get answers **with citations to the exact page**. A retrieval-augmented generation (RAG) app: **FastAPI**, **PostgreSQL + pgvector**, and a **React** chat UI. It works with Anthropic or OpenAI models, and also fully offline without any API key.

![Chat with cited answers](docs/chat.png)

## Features

- Upload PDFs; text is extracted page by page, split into overlapping chunks and embedded
- Questions are embedded and matched with pgvector's cosine search (HNSW index)
- The LLM gets the top passages as numbered sources and must cite them (`[1]`, `[2]`); the UI turns citations into buttons that open the passage and page
- Says it couldn't find the answer instead of inventing one
- Pluggable providers via environment variables:

| Setting | Options |
| --- | --- |
| `LLM_PROVIDER` | `anthropic`, `openai`, or `none` (extractive: returns the best-matching sentences, still cited) |
| `EMBEDDINGS` | `local` (default: hashed word and character n-grams, offline, no model download) or `openai` (`text-embedding-3-small`) |

## Tech stack

| Part | Choice |
| --- | --- |
| API | Python 3.12, FastAPI, Pydantic settings, httpx |
| Retrieval | pypdf, custom sentence-aware chunker, scikit-learn hashing vectors or OpenAI embeddings |
| Storage | PostgreSQL 16 + pgvector (HNSW, cosine); in-memory store for quick runs |
| UI | React 19, TypeScript, Vite |
| Tests | pytest (19, including retrieval on a real pgvector database), Vitest |
| Delivery | Docker Compose (`pgvector/pgvector` image), GitHub Actions with a pgvector service |

## Run it

```bash
cp .env.example .env     # optional: add an Anthropic or OpenAI key
docker compose up --build
# open http://localhost:8080 and upload backend/samples/travel-policy.pdf
```

Local development:

```bash
cd backend && pip install -r requirements-dev.txt
uvicorn app.main:app --reload              # in-memory store unless DATABASE_URL is set
cd web && npm install && npm run dev        # http://localhost:5173, proxies /api to :8000
```

## How it works

```
PDF ─► pages ─► chunks (≈900 chars, 150 overlap, sentence boundaries) ─► embeddings ─► pgvector
question ─► embedding ─► top-k chunks by cosine similarity ─► prompt with numbered sources ─► LLM ─► answer + citations
```

## Design decisions

- **Citations are part of the contract.** The prompt numbers each source with file and page; the API reports which sources the answer actually cited, so the UI can show them and a reviewer can check every claim.
- **Providers behind small interfaces** (`Embedder`, `LLM`, `Store`). Tests use the in-memory store, a mocked HTTP transport for the LLM APIs and the offline embedder, so the suite runs without keys or network.
- **Retrieval is tested on real questions.** The sample policy PDF has known answers on known pages; the tests check that the right page is retrieved, both in memory and on pgvector.
- **Offline mode is honest about what it is.** Without an LLM it doesn't paraphrase: it returns the matching sentences with their citations.
- **Embedding model recorded per document,** so switching models later can be detected instead of silently mixing vector spaces.

## Tests

```bash
cd backend
pytest                                                       # in-memory
TEST_DATABASE_URL=postgresql+psycopg://user:pass@localhost/db pytest   # + pgvector
cd ../web && npm test
```

## Possible next steps

- Hybrid search (pgvector + PostgreSQL full-text) with reranking
- Streaming answers
- OCR for scanned PDFs

## License

MIT
