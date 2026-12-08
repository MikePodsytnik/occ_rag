import faiss
import numpy as np
from numpy.typing import NDArray

from src.contracts import Chunk


def build_faiss(vectors: NDArray[np.float32]) -> faiss.IndexFlatIP:
    if vectors.dtype != np.float32 or vectors.ndim != 2 or not vectors.size:
        raise ValueError("Expected a nonempty FP32 vector matrix")
    if not np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-4):
        raise ValueError("Dense vectors must be finite and L2-normalized")
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(np.ascontiguousarray(vectors))
    return index


class DenseIndex:
    def __init__(self, index: faiss.IndexFlatIP, chunks: tuple[Chunk, ...]) -> None:
        self.index = index
        self.chunks = chunks
        self.rows_by_doc: dict[str, list[int]] = {}
        for i, chunk in enumerate(chunks):
            self.rows_by_doc.setdefault(chunk.doc_id, []).append(i)

    def search(
        self, vector: NDArray[np.float32], depth: int,
        allowed_doc_ids: frozenset[str] | None = None,
    ) -> list[tuple[Chunk, float]]:
        if vector.shape != (self.index.d,) or vector.dtype != np.float32:
            raise ValueError("Incompatible dense query vector")
        if not np.isclose(np.linalg.norm(vector), 1.0, atol=1e-4):
            raise ValueError("Dense query vector must be finite and L2-normalized")
        query = np.ascontiguousarray(vector.reshape(1, -1))
        if allowed_doc_ids is None:
            scores, rows = self.index.search(query, self.index.ntotal)
        else:
            eligible = np.array(
                [row for doc_id in sorted(allowed_doc_ids) for row in self.rows_by_doc.get(doc_id, ())],
                dtype=np.int64,
            )
            if not eligible.size:
                return []
            selector = faiss.IDSelectorBatch(eligible)
            params = faiss.SearchParameters()
            params.sel = selector
            scores, rows = self.index.search(query, int(eligible.size), params=params)
        # Collapse fragments before component depth. Prefer the earliest fragment on ties.
        best: dict[str, tuple[float, int]] = {}
        for score, row in zip(scores[0], rows[0], strict=True):
            if row < 0:
                continue
            doc_id = self.chunks[row].doc_id
            candidate = (-float(score), int(row))
            if doc_id not in best or candidate < best[doc_id]:
                best[doc_id] = candidate
        ranked = sorted(best.items(), key=lambda item: (item[1][0], item[0]))[:depth]
        return [(self.chunks[row], -negative) for _, (negative, row) in ranked]
