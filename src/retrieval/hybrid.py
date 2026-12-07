from typing import Protocol

from src.config import RetrievalSettings
from src.contracts import CorpusIdentity, Hit, RetrievalMode, RetrievalResult
from src.models.embedder import Embedder
from src.retrieval.bm25_index import SparseIndex
from src.retrieval.faiss_index import DenseIndex
from src.retrieval.query_cleaning import WhitespaceQueryCleaner


class Index(Protocol):
    @property
    def corpus(self) -> CorpusIdentity: ...

    def search(
        self, query: str, top_k: int, *, mode: RetrievalMode = "hybrid",
        allowed_doc_ids: frozenset[str] | None = None,
    ) -> RetrievalResult: ...


class HybridIndex:
    def __init__(
        self, *, corpus: CorpusIdentity, index_version: str, dense: DenseIndex,
        sparse: SparseIndex, embedder: Embedder, settings: RetrievalSettings,
    ) -> None:
        self.corpus = corpus
        self.index_version = index_version
        self.dense = dense
        self.sparse = sparse
        self.embedder = embedder
        self.settings = settings
        self._first = {doc_id: dense.chunks[rows[0]] for doc_id, rows in dense.rows_by_doc.items()}

    def search(
        self, query: str, top_k: int, *, mode: RetrievalMode = "hybrid",
        allowed_doc_ids: frozenset[str] | None = None,
    ) -> RetrievalResult:
        query = WhitespaceQueryCleaner().clean(query)
        if not query or type(top_k) is not int or top_k < 1:
            raise ValueError("Search requires nonempty query and positive top_k")
        if mode not in ("sparse", "dense", "hybrid"):
            raise ValueError("Unknown retrieval mode")
        if allowed_doc_ids is not None:
            allowed_doc_ids = allowed_doc_ids.intersection(self._first)
            if not allowed_doc_ids:
                return RetrievalResult(query, mode, self.corpus, self.index_version, ())
        sparse = {}
        dense = {}
        if mode != "dense":
            sparse = {
                doc_id: (rank, score)
                for rank, (doc_id, score) in enumerate(
                    self.sparse.search(query, self.settings.sparse_candidates, allowed_doc_ids), 1,
                )
            }
        if mode != "sparse":
            dense = {
                chunk.doc_id: (rank, score, chunk)
                for rank, (chunk, score) in enumerate(
                    self.dense.search(self.embedder.encode_query(query),
                                      self.settings.dense_candidates, allowed_doc_ids), 1,
                )
            }
        ids = sparse.keys() | dense.keys()
        fused = {}
        if mode == "hybrid":
            k = self.settings.rrf_k
            for doc_id in ids:
                fused[doc_id] = sum(
                    1 / (k + branch[doc_id][0]) for branch in (sparse, dense) if doc_id in branch
                )

        def rank_key(doc_id: str) -> tuple[float, str]:
            if mode == "sparse":
                return sparse[doc_id][0], doc_id
            if mode == "dense":
                return dense[doc_id][0], doc_id
            return -fused[doc_id], doc_id

        hits = []
        for rank, doc_id in enumerate(sorted(ids, key=rank_key)[:top_k], 1):
            sparse_rank, bm25_score = sparse.get(doc_id, (None, None))
            dense_rank, similarity, chunk = dense.get(doc_id, (None, None, self._first[doc_id]))
            hits.append(Hit(chunk, rank, bm25_score, sparse_rank, similarity, dense_rank, fused.get(doc_id)))
        return RetrievalResult(query, mode, self.corpus, self.index_version, tuple(hits))
