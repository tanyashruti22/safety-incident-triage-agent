"""Chunk fixtures/sops/*.md and load them into the SOP vector store.

Run: python scripts/ingest_sops.py
Safe to re-run: resets the collection for the active embedding provider
before re-upserting, so it's always in sync with the fixture files.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

from safety_agent.config import get_settings
from safety_agent.rag.chunking import parse_sop_markdown
from safety_agent.rag.factory import get_sop_store

SOPS_DIR = Path(__file__).resolve().parents[1] / "fixtures" / "sops"


async def main() -> None:
    settings = get_settings()
    store = get_sop_store()
    await store.reset()

    all_chunks = []
    for path in sorted(SOPS_DIR.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        chunks = parse_sop_markdown(path.stem, text, source=path.name)
        all_chunks.extend(chunks)
        print(f"{path.name}: {len(chunks)} chunks")

    await store.upsert_chunks(all_chunks)
    print(
        f"Ingested {len(all_chunks)} chunks from {len(list(SOPS_DIR.glob('*.md')))} SOPs "
        f"using embedding provider '{settings.embedding_provider}'. Store size: {store.count()}"
    )


if __name__ == "__main__":
    asyncio.run(main())
