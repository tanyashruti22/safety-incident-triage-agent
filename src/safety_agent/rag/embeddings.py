"""Embedding providers for the SOP vector store.

HashEmbeddingProvider is a deterministic, offline, dependency-light bag-of-
words hashing vectorizer (no model download, no network, no API key) --
default so RAG retrieval is reproducible in CI and works with zero
credentials. GeminiEmbeddingProvider calls the real Gemini text-embedding
API, reusing the same GEMINI_API_KEY as the LLM provider, for genuine
semantic retrieval quality in production.
"""

from __future__ import annotations

import re
from typing import Protocol

import numpy as np

_TOKEN_RE = re.compile(r"[a-z0-9]+")

# Generic/boilerplate words that appear in nearly every SOP section and would
# otherwise dominate a small hashed vector space, drowning out the specific
# hazard/equipment terms that actually distinguish one SOP from another.
_STOPWORDS = frozenset(
    [
        "a",
        "an",
        "the",
        "this",
        "that",
        "these",
        "those",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "must",
        "shall",
        "will",
        "should",
        "may",
        "might",
        "can",
        "could",
        "not",
        "no",
        "nor",
        "and",
        "or",
        "but",
        "if",
        "then",
        "than",
        "so",
        "of",
        "to",
        "in",
        "on",
        "at",
        "by",
        "for",
        "with",
        "without",
        "from",
        "as",
        "per",
        "any",
        "all",
        "every",
        "each",
        "other",
        "such",
        "it",
        "its",
        "their",
        "his",
        "her",
        "they",
        "them",
        "he",
        "she",
        "we",
        "you",
        "your",
        "our",
        "procedure",
        "procedures",
        "defines",
        "defining",
        "define",
        "applies",
        "applicable",
        "scope",
        "purpose",
        "requirement",
        "requirements",
        "section",
        "employee",
        "employees",
        "area",
        "areas",
        "activity",
        "activities",
        "before",
        "after",
        "during",
        "while",
        "immediately",
        "when",
        "where",
        "which",
        "who",
        "whom",
        "into",
        "onto",
        "within",
        "above",
        "below",
        "near",
        "around",
        "also",
    ]
)


class EmbeddingProvider(Protocol):
    dimension: int
    name: str

    async def embed_batch(self, texts: list[str]) -> list[list[float]]: ...


def _stable_hash(token: str) -> int:
    # Python's built-in hash() is salted per-process (PYTHONHASHSEED), which
    # would make embeddings non-reproducible run-to-run -- use a fixed-seed
    # FNV-1a style hash instead so retrieval is byte-for-byte deterministic.
    h = 2166136261
    for ch in token:
        h = ((h ^ ord(ch)) * 16777619) & 0xFFFFFFFF
    return h


class HashEmbeddingProvider:
    """A real (if simple) embedding: hashes unigrams and bigrams into a
    fixed-size vector with sign-flipping (the "hashing trick"), after
    dropping generic boilerplate stopwords so the vector is dominated by
    distinctive hazard/equipment terms. Bigrams are weighted higher since
    two-word phrases ("hard hat", "lockout tagout") are far more specific
    than either word alone. L2-normalized for cosine similarity. Two texts
    sharing distinctive vocabulary land closer together -- genuine bag-of-
    words/n-grams semantics, just not a trained neural embedding.
    """

    name = "hash"

    def __init__(self, dimension: int = 512) -> None:
        self.dimension = dimension

    def _terms(self, text: str) -> list[tuple[str, float]]:
        tokens = [t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS]
        terms: list[tuple[str, float]] = [(t, 1.0) for t in tokens]
        terms += [(f"{a}_{b}", 1.6) for a, b in zip(tokens, tokens[1:], strict=False)]
        return terms

    def _embed_one(self, text: str) -> list[float]:
        vec = np.zeros(self.dimension, dtype=np.float64)
        for term, weight in self._terms(text):
            h = _stable_hash(term)
            idx = h % self.dimension
            sign = 1.0 if (h // self.dimension) % 2 == 0 else -1.0
            vec[idx] += sign * weight
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm
        return vec.tolist()

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(t) for t in texts]


class GeminiEmbeddingProvider:
    name = "gemini"

    def __init__(
        self, api_key: str, *, model: str = "models/gemini-embedding-001", dimension: int = 768
    ) -> None:
        from google import genai
        from google.genai import types

        self._client = genai.Client(api_key=api_key)
        self._model = model
        self.dimension = dimension
        self._config = types.EmbedContentConfig(output_dimensionality=dimension)

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for text in texts:
            response = await self._client.aio.models.embed_content(
                model=self._model, contents=text, config=self._config
            )
            assert response.embeddings, "Gemini embed_content returned no embeddings"
            values = response.embeddings[0].values
            assert values is not None
            out.append(list(values))
        return out
