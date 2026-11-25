import json

import httpx
import pytest
from fastapi.testclient import TestClient

from app import main
from app.config import Settings
from app.llm import AnthropicLLM, ExtractiveAnswerer, OpenAILLM, build_prompt, cited_sources
from app.store import Hit, MemoryStore

HITS = [
    Hit(1, "policy.pdf", 2, "El viático diario para viajes nacionales es de 45.000 pesos.", 0.8),
    Hit(1, "policy.pdf", 4, "Si un viaje se cancela, hay que avisar dentro de las 24 horas.", 0.3),
]


def test_prompt_numbers_the_sources_with_page():
    prompt = build_prompt("¿Viático?", HITS)
    assert "[1] (policy.pdf, page 2)" in prompt and "[2] (policy.pdf, page 4)" in prompt


def test_extractive_answer_cites_the_matching_sentence():
    answer = ExtractiveAnswerer().answer("¿Cuál es el viático diario?", HITS)
    assert "45.000 pesos" in answer and answer.endswith("[1]")
    assert "couldn't find" in ExtractiveAnswerer().answer("¿Quién ganó el mundial?", HITS)


def test_cited_sources_ignores_out_of_range_numbers():
    assert cited_sources("A [2] and [1][2], not [7]", 3) == [2, 1]


def fake_client(reply: dict, captured: list) -> httpx.Client:
    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return httpx.Response(200, json=reply)

    return httpx.Client(transport=httpx.MockTransport(handler))


def test_anthropic_request_shape():
    captured: list[httpx.Request] = []
    llm = AnthropicLLM(
        "key-123", client=fake_client({"content": [{"type": "text", "text": "45.000 pesos [1]"}]}, captured)
    )
    assert llm.answer("¿Viático?", HITS) == "45.000 pesos [1]"
    body = json.loads(captured[0].content)
    assert captured[0].headers["x-api-key"] == "key-123"
    assert "ONLY the numbered sources" in body["system"]
    assert "[1] (policy.pdf, page 2)" in body["messages"][0]["content"]


def test_openai_request_shape():
    captured: list[httpx.Request] = []
    llm = OpenAILLM("sk-1", client=fake_client({"choices": [{"message": {"content": "ok [2]"}}]}, captured))
    assert llm.answer("q", HITS) == "ok [2]"
    assert captured[0].headers["authorization"] == "Bearer sk-1"


def test_providers_require_keys():
    with pytest.raises(ValueError):
        AnthropicLLM("")


@pytest.fixture
def client():
    main.get_store.cache_clear()
    main.app.dependency_overrides[main.get_settings] = lambda: Settings(chunk_size=300, chunk_overlap=60)
    store = MemoryStore()
    main.app.dependency_overrides[main.get_store] = lambda: store
    main.app.dependency_overrides[main.get_llm] = ExtractiveAnswerer
    yield TestClient(main.app)
    main.app.dependency_overrides.clear()


def test_full_flow(client, sample_pdf):
    assert client.post("/ask", json={"question": "¿Viático?"}).status_code == 409

    up = client.post("/documents", files={"file": ("policy.pdf", sample_pdf, "application/pdf")})
    assert up.status_code == 201, up.text
    assert up.json()["pages"] == 4 and up.json()["chunks"] >= 4

    answer = client.post("/ask", json={"question": "¿Cuánto es el viático diario para viajes nacionales?"}).json()
    assert "45.000" in answer["answer"]
    assert answer["provider"] == "extractive"
    cited = [s for s in answer["sources"] if s["cited"]]
    assert cited and cited[0]["page"] == 2

    doc_id = client.get("/documents").json()[0]["id"]
    assert client.delete(f"/documents/{doc_id}").status_code == 204
    assert client.delete(f"/documents/{doc_id}").status_code == 404


def test_upload_validation(client):
    assert client.post("/documents", files={"file": ("notes.txt", b"hi", "text/plain")}).status_code == 415
    assert client.post("/documents", files={"file": ("broken.pdf", b"garbage", "application/pdf")}).status_code == 422
    assert client.post("/ask", json={"question": "?"}).status_code == 422
