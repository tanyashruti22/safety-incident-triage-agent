"""Thin wrapper around a persistent Chroma collection. Embeddings are always
computed by our own EmbeddingProvider (never Chroma's default downloader) so
retrieval quality/determinism is explicit and swappable -- see embeddings.py.
"""

from __future__ import annotations

import re

import chromadb

from safety_agent.models import SOPDocument
from safety_agent.rag.chunking import SOPChunk
from safety_agent.rag.embeddings import _STOPWORDS, EmbeddingProvider

COLLECTION_NAME = "sop_documents"
_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _keywords(text: str) -> set[str]:
    return {t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS}


def _lexical_overlap(query_terms: set[str], chunk_text: str) -> float:
    if not query_terms:
        return 0.0
    chunk_terms = _keywords(chunk_text)
    if not chunk_terms:
        return 0.0
    hits = len(query_terms & chunk_terms)
    return hits / len(query_terms)


class SOPVectorStore:
    def __init__(self, persist_dir: str, embedder: EmbeddingProvider) -> None:
        self._embedder = embedder
        self._client = chromadb.PersistentClient(path=persist_dir)
        self._collection = self._client.get_or_create_collection(
            name=f"{COLLECTION_NAME}_{embedder.name}",
            metadata={"hnsw:space": "cosine"},
        )

    async def reset(self) -> None:
        self._client.delete_collection(self._collection.name)
        self._collection = self._client.get_or_create_collection(
            name=self._collection.name, metadata={"hnsw:space": "cosine"}
        )

    async def upsert_chunks(self, chunks: list[SOPChunk]) -> None:
        if not chunks:
            return
        embeddings = await self._embedder.embed_batch([c.chunk_text for c in chunks])
        self._collection.upsert(
            ids=[c.doc_id for c in chunks],
            embeddings=embeddings,  # type: ignore[arg-type]  # chroma's stub overloads don't match list[list[float]] cleanly
            documents=[c.chunk_text for c in chunks],
            metadatas=[
                {"title": c.title, "section": c.section, "source": c.source} for c in chunks
            ],
        )

    def count(self) -> int:
        return self._collection.count()

    async def query(
        self, query_text: str, *, k: int = 5, pool_size: int = 20, hybrid: bool = True
    ) -> list[SOPDocument]:
        """Dense cosine similarity over a candidate pool, optionally re-ranked
        by lexical keyword overlap. With a small, offline (non-neural)
        embedding, pure dense retrieval is noisy on a corpus this small --
        blending in lexical overlap noticeably improves recall on exact
        equipment/hazard terms (e.g. "forklift", "lockout") without needing a
        hosted embedding model. See rag/embeddings.py. `hybrid=False` (the
        agent's v0/v1 baseline) uses dense-only ranking -- see docs/evaluation.md
        for how much this costs SOP-grounding quality.
        """
        if self._collection.count() == 0:
            return []
        [query_embedding] = await self._embedder.embed_batch([query_text])
        n = min(pool_size, self._collection.count())
        results = self._collection.query(
            query_embeddings=[query_embedding],  # type: ignore[arg-type]
            n_results=n,
        )

        ids = results["ids"][0]
        documents = results["documents"] or []
        metadatas = results["metadatas"] or []
        distances = results["distances"] or []
        assert documents and metadatas and distances, "chroma query missing expected fields"
        query_terms = _keywords(query_text)

        scored: list[tuple[float, SOPDocument]] = []
        for doc_id, chunk_text, meta, distance in zip(
            ids, documents[0], metadatas[0], distances[0], strict=True
        ):
            dense = max(0.0, min(1.0, 1.0 - distance))
            lexical = _lexical_overlap(query_terms, chunk_text)
            rank_score = 0.5 * dense + 0.5 * lexical if hybrid else dense
            doc = SOPDocument(
                doc_id=doc_id,
                title=str(meta["title"]),
                section=str(meta["section"]),
                source=str(meta["source"]),
                chunk_text=chunk_text,
                similarity_score=round(rank_score, 4),
                metadata={
                    "dense_score": str(round(dense, 4)),
                    "lexical_score": str(round(lexical, 4)),
                },
            )
            scored.append((rank_score, doc))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [doc for _, doc in scored[:k]]

    async def get(self, doc_id: str) -> SOPDocument | None:
        result = self._collection.get(ids=[doc_id])
        if not result["ids"]:
            return None
        metadatas = result["metadatas"]
        documents = result["documents"]
        assert metadatas and documents, "chroma get() missing expected fields"
        meta = metadatas[0]
        return SOPDocument(
            doc_id=doc_id,
            title=str(meta["title"]),
            section=str(meta["section"]),
            source=str(meta["source"]),
            chunk_text=documents[0],
            similarity_score=1.0,
            metadata={},
        )
