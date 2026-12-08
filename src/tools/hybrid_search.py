from typing import Protocol

from src.contracts import Filters, HybridResult, HybridSearch
from src.retrieval.hybrid import Index
from src.tools.sql_search import SqlSearch


class HybridTool(Protocol):
    def hybrid_search(self, request: HybridSearch) -> HybridResult: ...


class CorpusMismatch(ValueError):
    """SQLite and retrieval use different corpus identities."""


class IndexedHybridTool:
    def __init__(self, index: Index, sqlite: SqlSearch) -> None:
        self._index = index
        self._sqlite = sqlite

    def hybrid_search(
        self, request: HybridSearch, *, operations: list[str] | None = None,
    ) -> HybridResult:
        if self._index.corpus != self._sqlite.corpus:
            raise CorpusMismatch("SQLite and retrieval artifacts disagree")
        performed = [] if operations is None else operations
        allowed = None
        if request.filters != Filters():
            performed.append("matching_doc_ids")
            allowed = self._sqlite.matching_doc_ids(request.filters)
        performed.append("hybrid_search")
        result = self._index.search(request.query, request.top_k, mode="hybrid", allowed_doc_ids=allowed)
        if result.corpus != self._sqlite.corpus:
            raise CorpusMismatch("Hybrid result refers to a different corpus")
        if result.mode != "hybrid" or len(result.hits) > request.top_k:
            raise RuntimeError("Hybrid result violates the search contract")
        if allowed is not None and any(hit.doc_id not in allowed for hit in result.hits):
            raise RuntimeError("Hybrid result lies outside the allowed corpus mask")
        return HybridResult(request, result, allowed)
