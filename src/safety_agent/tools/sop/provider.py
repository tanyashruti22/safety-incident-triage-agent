from __future__ import annotations

from safety_agent.models import SOPDocument
from safety_agent.rag.store import SOPVectorStore
from safety_agent.tools.retry import with_retry


class SOPTool:
    """search_sops / get_sop_document -- spec section 4. A thin, retryable
    wrapper over the vector store; the store itself is intentionally free of
    tool-call concerns (retries, fault injection)."""

    def __init__(self, store: SOPVectorStore, *, fault_plan: dict[str, str] | None = None) -> None:
        self._store = store
        self._fault_plan = fault_plan or {}
        self._fault_used: set[str] = set()
        self.search_sops = with_retry(self._search_sops)

    def _check_fault(self, key: str) -> None:
        from safety_agent.tools.errors import PermanentToolError, TransientToolError

        plan = self._fault_plan.get(key)
        if plan == "permanent":
            raise PermanentToolError(f"{key} is permanently unavailable (simulated)", tool=key)
        if plan == "transient" and key not in self._fault_used:
            self._fault_used.add(key)
            raise TransientToolError(f"{key} timed out (simulated transient failure)", tool=key)

    async def _search_sops(
        self, query: str, *, k: int = 5, hybrid: bool = True
    ) -> list[SOPDocument]:
        self._check_fault("sop_search")
        return await self._store.query(query, k=k, hybrid=hybrid)

    async def get_sop_document(self, doc_id: str) -> SOPDocument | None:
        return await self._store.get(doc_id)
