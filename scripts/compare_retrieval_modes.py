"""Supporting evidence for the v1->v2 "improved retrieval" claim in
docs/evaluation.md: the golden dataset's task_success metric saturates at
100% for both v1 (dense-only) and v2 (hybrid) because its queries are built
from structured keywords/tags rather than noisy free text (see
agent/nodes/retrieve_sop.py). This script instead directly compares
dense-only vs hybrid top-1 SOP retrieval on realistic free-text queries,
where the difference is visible.

Run: python scripts/compare_retrieval_modes.py
"""

from __future__ import annotations

import asyncio

from safety_agent.rag.factory import get_sop_store

QUERIES = [
    "forklift near pedestrian without spotter",
    "guard open on press machine, interlock bypassed",
    "worker not wearing hard hat at loading dock",
    "smoke from electrical panel near line 4",
    "lockout tagout not applied during maintenance",
    "liquid spill on walkway no wet floor sign",
]


async def main() -> None:
    store = get_sop_store()
    print(f"{'query':55s} {'dense-only top-1':38s} {'hybrid top-1':38s}")
    print("-" * 135)
    for q in QUERIES:
        [dense_top] = (await store.query(q, k=1, hybrid=False)) or [None]
        [hybrid_top] = (await store.query(q, k=1, hybrid=True)) or [None]
        dense_label = (
            f"{dense_top.title[:30]} ({dense_top.similarity_score:.2f})" if dense_top else "none"
        )
        hybrid_label = (
            f"{hybrid_top.title[:30]} ({hybrid_top.similarity_score:.2f})" if hybrid_top else "none"
        )
        print(f"{q:55s} {dense_label:38s} {hybrid_label:38s}")


if __name__ == "__main__":
    asyncio.run(main())
