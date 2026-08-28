from __future__ import annotations

from functools import lru_cache

from safety_agent.config import Settings, get_settings
from safety_agent.rag.embeddings import EmbeddingProvider, HashEmbeddingProvider
from safety_agent.rag.store import SOPVectorStore


def build_embedder(settings: Settings) -> EmbeddingProvider:
    if settings.embedding_provider == "gemini":
        if not settings.gemini_api_key:
            raise RuntimeError(
                "EMBEDDING_PROVIDER=gemini requires GEMINI_API_KEY in .env, "
                "or switch EMBEDDING_PROVIDER back to 'hash'."
            )
        from safety_agent.rag.embeddings import GeminiEmbeddingProvider

        return GeminiEmbeddingProvider(settings.gemini_api_key, model=settings.embedding_model_name)
    return HashEmbeddingProvider(dimension=settings.embedding_dim)


@lru_cache
def get_sop_store() -> SOPVectorStore:
    settings = get_settings()
    embedder = build_embedder(settings)
    return SOPVectorStore(settings.chroma_persist_dir, embedder)
