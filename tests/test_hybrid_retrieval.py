import json
import tempfile
import unittest
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from src.config import RetrievalSettings
from src.contracts import Chunk, Filters, GetStatistics, Hit, Paper
from src.models.embedder import EmbeddingSpec
from src.retrieval.artifacts import build_index, digest, json_bytes, load_index, read_corpus
from src.retrieval.bm25_index import tokenize_bm25
from src.retrieval.chunking import document_text
from src.retrieval.context import select_context
from src.tools.dispatch import ToolDispatcher, tool_payload
from src.tools.sql_search import SQLiteSearch, build_sqlite


class FixtureModel:
    spec = EmbeddingSpec("local", "local", 2, 1024)
    queries = 0

    def encode_documents(self, texts):
        choices = {"A": (1, 0), "B": (0.8, 0.6), "C": (0.6, 0.8)}
        return np.array([choices[text[0]] for text in texts], dtype=np.float32)

    def encode_query(self, query):
        self.queries += 1
        return np.array([1, 0], dtype=np.float32)

    def split(self, paper):
        text = document_text(paper)
        parts = (text[:1], text[1:]) if paper.doc_id == "a" else (text,)
        return tuple(Chunk(f"{paper.doc_id}:{i}", paper.doc_id, part, paper.title, paper.url)
                     for i, part in enumerate(parts))


class HybridTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        folder = Path(temporary.name)
        self.folder = folder / "indices"
        papers = [
            Paper("a", "AAA BM25", "AAA BM25 BM25", (), 2000, (), "https://example.org/a", "fixture"),
            Paper("b", "B BM25", "second", (), 2023, (), "https://example.org/b", "fixture"),
            Paper("c", "C", "dense only", (), 2024, (), "https://example.org/c", "fixture"),
        ]
        payload = b"".join(json_bytes(asdict(paper)) for paper in reversed(papers))
        (folder / "papers.jsonl").write_bytes(payload)
        (folder / "corpus.json").write_bytes(json_bytes({
            "sha256": digest(payload), "version": "fixture-v1", "document_count": len(papers),
        }))
        self.corpus = read_corpus(folder / "papers.jsonl", folder / "corpus.json")
        self.model = FixtureModel()
        self.manifest = build_index(self.folder, self.corpus, self.model, self.model,
                                    batch_size=2, progress=lambda _: None)

    def test_modes_depths_and_deduplication(self):
        engine = load_index(self.folder, self.corpus, self.model, RetrievalSettings(2, 2, 10))
        result = engine.search(" BM25 ", 10)
        self.assertEqual(result.query, "BM25")
        self.assertEqual([hit.doc_id for hit in result.hits], ["a", "b"])
        self.assertEqual(result.hits[0].chunk.chunk_id, "a:0")
        self.assertEqual(result.hits[1].dense_rank, 2)
        self.assertAlmostEqual(result.hits[0].rrf_score, 2 / 11)
        sparse = engine.search("BM25", 1, mode="sparse").hits
        dense = engine.search("BM25", 1, mode="dense").hits
        self.assertIsNone(sparse[0].dense_similarity)
        self.assertIsNone(dense[0].bm25_score)
        self.assertIsNone(dense[0].rrf_score)
        self.assertFalse(engine.search("absent", 1, mode="sparse").hits)

    def test_filters_recompute_candidate_ranks_before_rrf(self):
        engine = load_index(self.folder, self.corpus, self.model, RetrievalSettings(1, 1))
        result = engine.search("BM25", 1, allowed_doc_ids=frozenset({"b", "unknown"}))
        (hit,) = result.hits
        self.assertEqual((hit.doc_id, hit.sparse_rank, hit.dense_rank), ("b", 1, 1))
        self.assertAlmostEqual(hit.rrf_score, 2 / 61)
        calls = self.model.queries
        self.assertFalse(engine.search("BM25", 1, allowed_doc_ids=frozenset()).hits)
        self.assertEqual(self.model.queries, calls)

    def test_sqlite_mask_and_full_aggregates_with_hybrid_top_k(self):
        path = self.folder.parent / "papers.sqlite"
        build_sqlite(path, self.corpus.identity, self.corpus.papers)
        engine = load_index(self.folder, self.corpus, self.model, RetrievalSettings(1, 1))
        store = SQLiteSearch(path, expected_corpus=engine.corpus)
        filters = Filters(year_from=2023)
        allowed = store.matching_doc_ids(filters)
        self.assertEqual(allowed, frozenset({"b", "c"}))
        self.assertEqual(engine.search("BM25", 1).hits[0].doc_id, "a")
        (hit,) = engine.search("BM25", 1, allowed_doc_ids=allowed).hits
        self.assertEqual((hit.doc_id, hit.sparse_rank, hit.dense_rank), ("b", 1, 1))
        self.assertEqual(store.get_statistics(GetStatistics("year", filters)).counts,
                         {"2023": 1, "2024": 1})

        tools = ToolDispatcher(engine, store)
        hybrid = tools.dispatch(
            '{"action":"hybrid_search","arguments":{"query":"BM25","top_k":1,"filters":{"year_from":2023}}}'
        )
        self.assertEqual(hybrid.operations, ("matching_doc_ids", "hybrid_search"))
        self.assertEqual(hybrid.result.retrieval.hits[0].doc_id, "b")
        self.assertEqual(hybrid.result.allowed_doc_ids, allowed)
        self.assertNotIn("allowed_doc_ids", json.dumps(tool_payload(hybrid)))
        empty = tools.dispatch(
            '{"action":"hybrid_search","arguments":{"query":"BM25","top_k":1,"filters":{"year_from":9999}}}'
        )
        self.assertEqual(empty.status, "OK")
        self.assertEqual(empty.result.retrieval.hits, ())
        metadata = tools.dispatch('{"action":"search_metadata","arguments":{"limit":1}}')
        self.assertEqual(metadata.result.papers[0].doc_id, "c")
        stats = tools.dispatch(
            '{"action":"get_statistics","arguments":{"group_by":"year","filters":{"year_from":2023}}}'
        )
        self.assertEqual(stats.result.counts, {"2023": 1, "2024": 1})

    def test_candidate_depths_are_independent_of_top_k(self):
        engine = load_index(self.folder, self.corpus, self.model, RetrievalSettings(1, 3))
        hybrid = engine.search("BM25", 10).hits
        self.assertEqual([hit.doc_id for hit in hybrid], ["a", "b", "c"])
        self.assertEqual([hit.sparse_rank for hit in hybrid], [1, None, None])
        self.assertEqual([hit.dense_rank for hit in hybrid], [1, 2, 3])
        self.assertEqual(engine.search("BM25", 1).hits, hybrid[:1])

    def test_invalid_fingerprint_and_changed_rows_are_rejected(self):
        wrong = replace(self.corpus, identity=replace(self.corpus.identity, version="different"))
        with self.assertRaisesRegex(ValueError, "corpus"):
            load_index(self.folder, wrong, self.model)
        wrong_model = FixtureModel()
        wrong_model.spec = replace(wrong_model.spec, tokenizer_revision="different")
        with self.assertRaisesRegex(ValueError, "embedding"):
            load_index(self.folder, self.corpus, wrong_model)
        rows = self.folder / self.manifest["index_version"] / "doc_ids.json"
        rows.write_text(json.dumps(["b", "a", "c"]), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "hashes"):
            load_index(self.folder, self.corpus, self.model)

    def test_tokenizer_preserves_technical_terms(self):
        self.assertEqual(
            tokenize_bm25("BM25, ColBERT-v2 Qwen3-Embedding-0.6B C++ C# DPR HNSW IR/NLP X_Y"),
            ["bm25", "colbert-v2", "qwen3-embedding-0.6b", "c++", "c#", "dpr", "hnsw", "ir/nlp", "x_y"],
        )


class ContextTests(unittest.TestCase):
    def test_context_budget_uses_exact_template_and_keeps_original_question(self):
        question = "  исходный\nвопрос  "

        class Template:
            def apply_chat_template(inner, conversation, *, documents, **kwargs):
                self.assertEqual(conversation[0]["content"], question)
                self.assertFalse(kwargs["truncation"])
                return [0] * (5 + sum(1 + len(d["text"]) for d in documents))

        hits = tuple(Hit(Chunk(chunk_id, doc_id, text, "", ""), rank) for rank, (chunk_id, doc_id, text)
                     in enumerate([("a:0", "a", "x" * 50), ("b:0", "b", "ok"), ("b:1", "b", "x"),
                                   ("c:0", "c", "y")], 1))
        selection = select_context(
            question, hits, Template(), max_prompt_tokens=20, max_new_tokens=8, model_max_tokens=18,
        )
        self.assertEqual([hit.chunk.chunk_id for hit in selection.hits], ["b:0", "c:0"])
        self.assertEqual(selection.prompt_tokens, 10)
        with self.assertRaisesRegex(ValueError, "prompt budget"):
            select_context(question, hits, Template(), max_prompt_tokens=4,
                           max_new_tokens=8, model_max_tokens=18)
