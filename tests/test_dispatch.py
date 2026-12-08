import json
import unittest
from dataclasses import replace
from typing import get_type_hints
from unittest.mock import Mock

from src.agent.state import AgentState
from src.config import MAX_QUERY_CHARS
from src.contracts import CorpusIdentity, Hit, Chunk, RetrievalResult, ToolResult, ToolOutcome
from src.models.embedder import EmbeddingLimitError
from src.retrieval.hybrid import Index
from src.tools.dispatch import ToolDispatcher, tool_payload
from src.tools.sql_search import SqlSearch


def envelope(action, **arguments):
    return json.dumps({"action": action, "arguments": arguments})


class DispatcherTests(unittest.TestCase):
    def setUp(self):
        self.identity = CorpusIdentity("fixture", "abc")
        self.db = Mock(spec=SqlSearch, corpus=self.identity, themes=frozenset({"dense"}))
        self.index = Mock(spec=Index, corpus=self.identity)
        self.dispatcher = ToolDispatcher(self.index, self.db)

    def test_strict_envelope_and_limits_precede_all_backend_operations(self):
        failures = [
            "{}", "[]", '{"action":"finish","action":"finish","arguments":{}}',
            '{"action":"finish","arguments":{}} {}',
            '{"action":"hybrid_search","arguments":{"query":"x","top_k":NaN}}',
            envelope("execute_sql", sql="SELECT 1"), envelope("finish", extra=True),
            envelope("search_metadata", limit=0), envelope("search_metadata", limit=101),
            envelope("get_statistics", group_by="author"),
            envelope("hybrid_search", query="x", top_k=1, mode="dense"),
            envelope("hybrid_search", query="x", top_k=1, filters={"doc_ids": ["a"]}),
            envelope("hybrid_search", query="x", top_k=1, filters={"theme": "missing"}),
            envelope("hybrid_search", query="x", top_k=1, filters={"year_from": "2020"}),
            envelope("hybrid_search", query="x", top_k=1, filters={"year_from": 4, "year_to": 3}),
            envelope("hybrid_search", query="x", top_k=1, filters={"author": " "}),
            *[envelope("hybrid_search", query="x", top_k=k) for k in (0, 11, True, 1.0, "1")],
            envelope("hybrid_search", query="\t\n", top_k=1),
            envelope("hybrid_search", query="x" * (MAX_QUERY_CHARS + 1), top_k=1),
        ]
        for raw in failures:
            with self.subTest(raw=raw[:90]):
                out = self.dispatcher.dispatch(raw)
                self.assertEqual(out.status, "INVALID_ACTION")
                self.assertEqual(out.error.code, "INVALID_ACTION")
                self.assertEqual(out.operations, ())
        self.assertEqual(self.index.mock_calls, [])
        self.assertEqual(self.db.mock_calls, [])

    def test_normalization_repeat_and_finish_transport(self):
        self.index.search.return_value = RetrievalResult("x", "hybrid", self.identity, "index", ())
        self.db.matching_doc_ids.return_value = frozenset()
        first = self.dispatcher.dispatch(envelope("hybrid_search", query=" x ", top_k=10,
                                                  filters={"author": " CAFÉ "}))
        self.assertEqual(first.status, "OK")
        duplicate = self.dispatcher.dispatch(envelope("hybrid_search", query="x", top_k=10,
                                                      filters={"author": "Cafe\u0301"}), history=(first.action,))
        self.assertEqual(duplicate.error.reason, "repeat_action")
        self.assertEqual(duplicate.operations, ())
        finish = self.dispatcher.dispatch(envelope("finish"))
        self.assertEqual(tool_payload(finish), {"status": "OK", "action": "finish", "result": None, "error": None})
        self.assertEqual(finish.operations, ())
        self.assertEqual(get_type_hints(AgentState)["result"], ToolResult | None)
        self.assertIsInstance(first, ToolOutcome)

    def test_entire_mask_is_forwarded_with_independent_top_k(self):
        allowed = frozenset(f"d{i}" for i in range(125))
        query = "x" * MAX_QUERY_CHARS
        self.db.matching_doc_ids.return_value = allowed
        self.index.search.return_value = RetrievalResult(query, "hybrid", self.identity, "index", ())
        out = self.dispatcher.dispatch(envelope("hybrid_search", query=query, top_k=10, filters={"year_from": 1}))
        self.assertEqual(out.status, "OK")
        self.index.search.assert_called_once_with(query, 10, mode="hybrid", allowed_doc_ids=allowed)
        self.assertEqual(out.result.allowed_doc_ids, allowed)
        self.assertNotIn("allowed_doc_ids", json.dumps(tool_payload(out)))

    def test_failures_have_safe_reasons_and_attempted_operations(self):
        raw = envelope("hybrid_search", query="x", top_k=1, filters={"theme": "dense"})
        self.index.corpus = replace(self.identity, sha256="other")
        out = self.dispatcher.dispatch(raw)
        self.assertEqual((out.error.reason, out.operations), ("corpus_mismatch", ()))
        self.index.corpus = self.identity
        self.db.matching_doc_ids.side_effect = OSError("private SQL details")
        out = self.dispatcher.dispatch(raw)
        self.assertEqual((out.error.reason, out.operations), ("execution_failed", ("matching_doc_ids",)))
        self.assertNotIn("private", json.dumps(tool_payload(out)))
        self.db.matching_doc_ids.side_effect = None
        self.db.matching_doc_ids.return_value = frozenset({"allowed"})
        self.index.search.side_effect = EmbeddingLimitError("private tokenizer details")
        out = self.dispatcher.dispatch(raw)
        self.assertEqual((out.status, out.error.reason), ("INVALID_ACTION", "query_token_limit"))
        self.assertEqual(out.operations, ("matching_doc_ids", "hybrid_search"))
        self.index.search.side_effect = None
        hit = Hit(Chunk("a:0", "outside", "text", "title", "url"), 1)
        self.index.search.return_value = RetrievalResult("x", "hybrid", self.identity, "index", (hit,))
        self.assertEqual(self.dispatcher.dispatch(raw).status, "TOOL_ERROR")
