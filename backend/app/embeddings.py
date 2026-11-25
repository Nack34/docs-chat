"""Embedding providers. The local one needs no network or model download."""

from __future__ import annotations

from typing import Protocol

import httpx
import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer

from app.text import normalize


class Embedder(Protocol):
    name: str
    dim: int

    def embed(self, texts: list[str]) -> np.ndarray: ...


class LocalEmbedder:
    """Hashed word + character n-grams, L2-normalized.

    Not semantic like a neural model, but deterministic, fast, offline, and good at matching
    the vocabulary of a question to the passages that use it. Swap in OpenAI for semantic search.
    """

    name = "local-hashing-v1"
    dim = 1024

    def __init__(self) -> None:
        self._words = HashingVectorizer(
            n_features=self.dim, ngram_range=(1, 2), alternate_sign=False, norm=None, preprocessor=normalize
        )
        self._chars = HashingVectorizer(
            n_features=self.dim,
            analyzer="char_wb",
            ngram_range=(4, 5),
            alternate_sign=False,
            norm=None,
            preprocessor=normalize,
        )

    def embed(self, texts: list[str]) -> np.ndarray:
        words = self._words.transform(texts).toarray()
        chars = self._chars.transform(texts).toarray()
        vectors = np.log1p(words) * 2.0 + np.log1p(chars)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        return vectors / np.where(norms == 0, 1, norms)


class OpenAIEmbedder:
    name = "openai:text-embedding-3-small"
    dim = 1536

    def __init__(self, api_key: str, client: httpx.Client | None = None) -> None:
        if not api_key:
            raise ValueError("OPENAI_API_KEY is required for EMBEDDINGS=openai")
        self._client = client or httpx.Client(timeout=60)
        self._key = api_key

    def embed(self, texts: list[str]) -> np.ndarray:
        response = self._client.post(
            "https://api.openai.com/v1/embeddings",
            headers={"Authorization": f"Bearer {self._key}"},
            json={"model": "text-embedding-3-small", "input": texts},
        )
        response.raise_for_status()
        data = sorted(response.json()["data"], key=lambda d: d["index"])
        return np.array([d["embedding"] for d in data], dtype=np.float32)


def make_embedder(kind: str, openai_api_key: str = "") -> Embedder:
    if kind == "openai":
        return OpenAIEmbedder(openai_api_key)
    if kind == "local":
        return LocalEmbedder()
    raise ValueError(f"Unknown EMBEDDINGS={kind!r}")
