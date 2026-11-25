"""Answer generation. Every provider gets the same grounded prompt with numbered sources."""

from __future__ import annotations

import re
from typing import Protocol

import httpx

from app.store import Hit
from app.text import normalize

SYSTEM_PROMPT = (
    "You answer questions using ONLY the numbered sources provided. "
    "Cite the sources you use with their number in brackets, like [1] or [2][3]. "
    "If the sources don't contain the answer, say you couldn't find it in the documents. "
    "Answer in the same language as the question. Be concise."
)


def build_prompt(question: str, hits: list[Hit]) -> str:
    sources = "\n\n".join(f"[{i}] ({h.filename}, page {h.page})\n{h.text}" for i, h in enumerate(hits, 1))
    return f"Sources:\n\n{sources}\n\nQuestion: {question}"


class LLM(Protocol):
    name: str

    def answer(self, question: str, hits: list[Hit]) -> str: ...


class ExtractiveAnswerer:
    """No LLM configured: returns the sentences from the sources that best match the question."""

    name = "extractive"

    def answer(self, question: str, hits: list[Hit]) -> str:
        if not hits:
            return "I couldn't find anything about that in the documents."
        terms = {w for w in re.findall(r"\w{4,}", normalize(question))}
        scored = []
        for i, hit in enumerate(hits, 1):
            for sentence in re.split(r"(?<=[.!?])\s+", hit.text):
                overlap = len(terms & set(re.findall(r"\w{4,}", normalize(sentence))))
                if overlap:
                    scored.append((overlap, hit.score, sentence.strip(), i))
        if not scored:
            return "I couldn't find anything about that in the documents."
        scored.sort(key=lambda s: (s[0], s[1]), reverse=True)
        # Keep only sentences that share at least half as many terms as the best one.
        threshold = max(1, scored[0][0] // 2 + scored[0][0] % 2)
        lines = [f"{sentence} [{source}]" for overlap, _, sentence, source in scored[:3] if overlap >= threshold]
        return " ".join(lines)


class AnthropicLLM:
    def __init__(self, api_key: str, model: str = "", client: httpx.Client | None = None) -> None:
        if not api_key:
            raise ValueError("ANTHROPIC_API_KEY is required for LLM_PROVIDER=anthropic")
        self.model = model or "claude-sonnet-5-5"
        self.name = f"anthropic:{self.model}"
        self._key = api_key
        self._client = client or httpx.Client(timeout=120)

    def answer(self, question: str, hits: list[Hit]) -> str:
        response = self._client.post(
            "https://api.anthropic.com/v1/messages",
            headers={"x-api-key": self._key, "anthropic-version": "2023-06-01"},
            json={
                "model": self.model,
                "max_tokens": 800,
                "system": SYSTEM_PROMPT,
                "messages": [{"role": "user", "content": build_prompt(question, hits)}],
            },
        )
        response.raise_for_status()
        return "".join(block.get("text", "") for block in response.json()["content"]).strip()


class OpenAILLM:
    def __init__(self, api_key: str, model: str = "", client: httpx.Client | None = None) -> None:
        if not api_key:
            raise ValueError("OPENAI_API_KEY is required for LLM_PROVIDER=openai")
        self.model = model or "gpt-4o-mini"
        self.name = f"openai:{self.model}"
        self._key = api_key
        self._client = client or httpx.Client(timeout=120)

    def answer(self, question: str, hits: list[Hit]) -> str:
        response = self._client.post(
            "https://api.openai.com/v1/chat/completions",
            headers={"Authorization": f"Bearer {self._key}"},
            json={
                "model": self.model,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": build_prompt(question, hits)},
                ],
            },
        )
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"].strip()


def make_llm(provider: str, model: str = "", anthropic_key: str = "", openai_key: str = "") -> LLM:
    if provider == "anthropic":
        return AnthropicLLM(anthropic_key, model)
    if provider == "openai":
        return OpenAILLM(openai_key, model)
    if provider == "none":
        return ExtractiveAnswerer()
    raise ValueError(f"Unknown LLM_PROVIDER={provider!r}")


def cited_sources(answer: str, count: int) -> list[int]:
    """Source numbers the answer actually cites, in order of first appearance."""
    seen: list[int] = []
    for n in re.findall(r"\[(\d+)\]", answer):
        i = int(n)
        if 1 <= i <= count and i not in seen:
            seen.append(i)
    return seen
