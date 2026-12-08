import re
from collections.abc import Sequence

import bm25s

TOKENIZER_VERSION = "technical-v1"
BM25_PARAMETERS = {"method": "lucene", "k1": 1.2, "b": 0.75, "dtype": "float32", "backend": "numpy"}
TOKEN = re.compile(r"[^\W_]+(?:[._/\-‑–+][^\W_]+)*(?:\+\+|#)?")


def tokenize_bm25(text: str) -> list[str]:
    return [match.group().casefold() for match in TOKEN.finditer(text)]


def build_bm25(texts: Sequence[str]) -> bm25s.BM25:
    index = bm25s.BM25(**BM25_PARAMETERS)
    index.index([tokenize_bm25(text) for text in texts], show_progress=False)
    return index


class SparseIndex:
    def __init__(self, index: bm25s.BM25, doc_ids: tuple[str, ...]) -> None:
        self.index = index
        self.doc_ids = doc_ids
        self.rows_by_doc = {doc_id: i for i, doc_id in enumerate(doc_ids)}

    def search(
        self, query: str, depth: int, allowed_doc_ids: frozenset[str] | None = None,
    ) -> list[tuple[str, float]]:
        tokens = tokenize_bm25(query)
        if not tokens or allowed_doc_ids == frozenset():
            return []
        rows = (range(len(self.doc_ids)) if allowed_doc_ids is None else
                [self.rows_by_doc[doc_id] for doc_id in allowed_doc_ids if doc_id in self.rows_by_doc])
        scores = self.index.get_scores(tokens)
        ranked = [(self.doc_ids[row], float(scores[row])) for row in rows if scores[row] > 0]
        ranked.sort(key=lambda result: (-result[1], result[0]))
        return ranked[:depth]
