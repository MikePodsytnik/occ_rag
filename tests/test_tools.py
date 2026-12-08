"""Contract checks only. No storage backend is exercised here."""

import unittest
from typing import get_args, get_type_hints

from pydantic import ValidationError

from src.contracts import Action, HybridResult, MetadataResult, RetrievalMode, StatisticsResult
from src.retrieval.hybrid import Index
from src.tools.hybrid_search import HybridTool
from src.tools.schemas import ACTION_SCHEMA
from src.tools.sql_search import SqlSearch


class ToolContracts(unittest.TestCase):
    def test_actions_match_tool_signatures(self):
        expected = {
            "hybrid_search": (HybridTool, HybridResult),
            "search_metadata": (SqlSearch, MetadataResult),
            "get_statistics": (SqlSearch, StatisticsResult),
        }
        self.assertEqual({kind.action for kind in get_args(Action)}, set(expected))
        for kind in get_args(Action):
            owner, result = expected[kind.action]
            hints = get_type_hints(getattr(owner, kind.action))
            self.assertEqual(hints, {"request": kind, "return": result})

    def test_filter_can_pass_all_matching_ids_to_index(self):
        ids = get_type_hints(SqlSearch.matching_doc_ids)["return"]
        search = get_type_hints(Index.search)
        self.assertEqual(ids, frozenset[str])
        self.assertEqual(search["allowed_doc_ids"], ids | None)
        self.assertEqual(get_args(RetrievalMode), ("sparse", "dense", "hybrid"))

    def test_planner_wire_schema_exposes_one_retrieval_mode(self):
        args = {"query": " BM25\t ColBERT ", "top_k": 3, "filters": {"year_from": 2020}}
        parsed = ACTION_SCHEMA.validate_python({"action": "hybrid_search", "arguments": args})
        self.assertEqual(parsed.arguments.query, "BM25 ColBERT")
        for invalid in (
            {"action": "semantic_search", "arguments": args},
            {"action": "hybrid_search", "arguments": args | {"mode": "dense"}},
            {"action": "hybrid_search", "arguments": args | {"top_k": True}},
            {"action": "finish", "arguments": {"sql": "SELECT 1"}},
            {"action": "get_statistics", "arguments": {"group_by": "year", "filters": {
                "year_from": 2024, "year_to": 2020}}},
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValidationError):
                ACTION_SCHEMA.validate_python(invalid)
