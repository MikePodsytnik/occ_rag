import io
import json
import unittest
from contextlib import nullcontext, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from src.agent.graph import GraphAssistant
from src.agent.nodes import Nodes
from src.cli import main
from src.config import Settings
from src.contracts import (
    Chunk, CorpusIdentity, Hit, MetadataResult, Paper, RetrievalResult, StatisticsResult,
)
from src.models.occ_agent import Planner
from src.models.occ_rag import Generator
from src.models.occ_runtime import InferenceMetrics, OccSession, _WeightCache
from src.retrieval.context import ContextSelection
from src.tools.dispatch import ToolDispatcher


def action(name, **args):
    return json.dumps(dict(action=name, arguments=args))


def search(query, k=3, **filters):
    return action("hybrid_search", query=query, top_k=k, filters=filters)


def hit(key, part="0"):
    return Hit(Chunk(key + part, key, "private evidence", "title", "url"), 1)


NO = '{"status":"UNANSWERABLE","answer":"","sources":[]}'
YES = '{"status":"ANSWERABLE","answer":"ok","sources":[1]}'
QUESTION = "  private   question? "


class FlowTests(unittest.TestCase):
    def setUp(self):
        self.corpus = CorpusIdentity("v1", "abc")
        self.index = Mock(corpus=self.corpus)
        self.store = Mock(corpus=self.corpus, themes=frozenset({"dense"}))
        self.planner = Mock(spec=Planner)
        self.rag = Mock(spec=Generator)
        self.rag.select.side_effect = lambda q, hits: ContextSelection(hits, 42)
        self.rag.generate.return_value = YES
        self.graph = self.build()

    def build(self, **kw):
        nodes = Nodes(self.planner, self.rag, ToolDispatcher(self.index, self.store),
                      self.store.themes, Settings(**kw))
        return GraphAssistant(nodes, self.corpus, "idx")

    def results(self, *hits):
        return RetrievalResult("normalized", "hybrid", self.corpus, "idx", hits)

    def ask(self, *actions):
        self.planner.plan.side_effect = actions
        return self.graph.run(QUESTION, request_id="test")

    def test_retry_uses_latest_hit_filters_and_actual_citation_order(self):
        self.store.matching_doc_ids.return_value = frozenset({"a", "c", "d", "hidden"})
        self.index.search.side_effect = [self.results(hit("a"), hit("b"), hit("d")),
                                         self.results(hit("c"), hit("a", "2"))]
        self.rag.generate.side_effect = [NO, YES]
        self.rag.select.side_effect = lambda q, hits: ContextSelection(hits[1:], 41)
        result = self.ask(search("one"), search("two", 2, theme="dense"))
        self.assertEqual((result.status, result.attempts, result.tool_calls), ("ANSWERABLE", 2, 3))
        self.assertEqual((result.planner_calls, result.generator_calls), (2, 2))
        self.assertEqual(self.rag.select.call_args.args[1], (hit("c"), hit("a", "2"), hit("d")))
        self.rag.generate.assert_called_with(QUESTION, (hit("a", "2"), hit("d")))
        self.assertEqual(result.sources[0].chunk_id, "a2")
        first, second = self.planner.plan.call_args_list
        self.assertEqual(first.args, (QUESTION, "private question?", (), None))
        self.assertEqual(second.args[0], QUESTION)
        self.assertEqual(second.args[2][0].query, "one")
        self.assertNotIn("hidden", second.args[3])
        self.assertNotIn("private", str(result.trace))
        self.assertEqual(result.trace[-2].prompt_tokens, 41)

    def test_empty_retry_finish_and_no_carry_over(self):
        self.index.search.return_value = self.results()
        response = self.ask(search("x"), action("finish"))
        self.assertEqual((response.stop_reason, response.tool_calls, response.attempts), ("finish", 1, 2))
        self.assertEqual(response.sources, ())
        self.assertEqual(response.trace[-1].tool, "finish")
        self.rag.select.assert_not_called()
        self.assertEqual(self.ask(action("finish")).tool_calls, 0)
        self.assertEqual(self.planner.plan.call_args.args[2], ())

    def test_combined_cost_preflight_and_six_operation_limit(self):
        self.store.matching_doc_ids.return_value = frozenset()
        self.index.search.return_value = self.results()
        self.graph = self.build(max_tool_calls=1)
        blocked = self.ask(search("one", year_from=2020))
        self.assertEqual((blocked.stop_reason, blocked.tool_calls), ("operation_limit", 0))
        self.store.matching_doc_ids.assert_not_called()
        self.graph = self.build()
        end = self.ask(*(search("one", k=k, year_from=2020) for k in (1, 2, 3)))
        self.assertEqual((end.status, end.attempts, end.tool_calls), ("UNANSWERABLE", 3, 6))
        self.assertEqual(end.stop_reason, "round_limit")

    def test_refusal_after_three_generations_and_no_source_leak(self):
        self.index.search.return_value = self.results(hit("a"))
        self.rag.generate.return_value = NO
        end = self.ask(*(search(q) for q in ("a", "b", "c")))
        self.assertEqual((end.status, end.stop_reason, end.sources), ("UNANSWERABLE", "round_limit", ()))
        self.assertEqual((end.planner_calls, end.generator_calls, end.tool_calls), (3, 3, 3))

    def test_reject_stale_index_and_invalid_input(self):
        for question in ("  ", "x" * 2049):
            self.assertEqual(self.graph.run(question, request_id="q").status, "INVALID_ACTION")
        self.planner.plan.assert_not_called()
        self.index.search.return_value = RetrievalResult("q", "hybrid", self.corpus, "old", (hit("a"),))
        stale = self.ask(search("q"))
        self.assertEqual((stale.status, stale.error), ("TOOL_ERROR", "artifact_mismatch"))
        self.rag.select.assert_not_called()

    def test_invalid_action_repeat_and_budget(self):
        self.index.search.return_value = self.results()
        self.assertEqual(self.ask(action("execute_sql")).status, "INVALID_ACTION")
        self.index.search.assert_not_called()
        repeat = self.ask(search("a b"), search(" a   b "))
        self.assertEqual((repeat.status, repeat.error, repeat.tool_calls), ("INVALID_ACTION", "repeat_action", 1))
        self.index.search.return_value = self.results(hit("a"))
        self.rag.select.side_effect = ValueError("private budget")
        result = self.ask(search("query"))
        self.assertEqual(result.status, "TOOL_ERROR")
        self.rag.generate.assert_not_called()
        self.assertNotIn("private", str(result))

    def test_invalid_source_empty_context_and_tool_failure(self):
        self.index.search.return_value = self.results(hit("a"), hit("b"))
        self.rag.select.side_effect = [ContextSelection((), 30), ContextSelection((hit("b"),), 40)]
        self.rag.generate.return_value = YES.replace("[1]", "[2]")
        bad = self.ask(search("one"), search("two"))
        self.assertEqual((bad.status, bad.sources, bad.generator_calls), ("FORMAT_ERROR", (), 1))
        self.index.search.side_effect = RuntimeError("private database")
        failed = self.ask(search("one"))
        self.assertEqual((failed.status, failed.tool_calls), ("TOOL_ERROR", 1))
        self.assertNotIn("private", str(failed))

    def test_sql_exact_and_empty_do_not_call_rag(self):
        paper = Paper("doc", "title", "private abstract", ("author",), 2020, ("dense",), "url", "seed")
        for papers in [(), (paper,)]:
            self.store.search_metadata.side_effect = lambda req: MetadataResult(req, self.corpus, papers)
            result = self.ask(action("search_metadata", limit=1))
            self.assertEqual(result.status, "ANSWERABLE")
            self.assertEqual(len(json.loads(result.answer)), len(papers))
            if papers:
                self.assertIsNone(result.sources[0].chunk_id)
            self.assertNotIn("abstract", result.answer)
        self.store.get_statistics.side_effect = lambda req: StatisticsResult(req, self.corpus, {"2020": 175})
        agg = self.ask(action("get_statistics", group_by="year"))
        self.assertEqual((json.loads(agg.answer), agg.sources), ({"2020": 175}, ()))
        self.rag.select.assert_not_called()

    def test_cli_batch_and_redacted_metrics(self):
        self.planner.plan.side_effect = [search("sensitive"), action("finish"), RuntimeError("private")]
        self.index.search.return_value = self.results(hit("doc"))
        factory = lambda: nullcontext((self.graph, {}, []))
        with TemporaryDirectory() as folder, redirect_stdout(io.StringIO()) as out:
            path = Path(folder) / "metrics.jsonl"
            code = main(["--question", QUESTION] * 3 + ["--metrics", str(path)], factory=factory)
            log = path.read_text(encoding="utf-8")
        rows = list(map(json.loads, out.getvalue().splitlines()))
        self.assertEqual(code, 1)
        self.assertEqual([r["status"] for r in rows], ["ANSWERABLE", "UNANSWERABLE", "TOOL_ERROR"])
        self.assertEqual(rows[0]["sources"][0]["doc_id"], "doc")
        self.assertNotIn("trace", rows[0])
        self.assertEqual(len(log.splitlines()), 3)
        for word in ("sensitive", "private", "evidence"):
            self.assertNotIn(word, log)
        self.planner.plan.side_effect = [action("get_statistics", group_by="year")]
        self.store.get_statistics.side_effect = lambda req: StatisticsResult(req, self.corpus, {})
        with redirect_stdout(io.StringIO()) as out:
            self.assertEqual(main(["--question", QUESTION, "--trace"], factory=factory), 0)
        row = json.loads(out.getvalue())
        self.assertEqual(row["answer"], "{}")
        self.assertEqual(row["trace"][-1]["tool"], "get_statistics")


class SessionTests(unittest.TestCase):
    def test_file_backed_weights_keep_dtype_and_release_files(self):
        import torch

        model = torch.nn.Linear(1024, 512, dtype=torch.float16)
        expected = model.weight.detach().clone()
        with TemporaryDirectory() as folder:
            cache = _WeightCache(torch, model, Path(folder))
            for _ in range(2):
                model.weight.data = torch.zeros_like(model.weight)
                cache.park(model)
                self.assertEqual(model.weight.dtype, torch.float16)
                self.assertTrue(torch.equal(model.weight, expected))
            del model
            cache.close()
            self.assertFalse(list(Path(folder).iterdir()))

    def test_lazy_switch_and_cleanup(self):
        torch = Mock()
        torch.cuda.memory_allocated.return_value = 0
        torch.cuda.max_memory_allocated.return_value = 0
        torch.cuda.max_memory_reserved.return_value = 0
        session = OccSession(torch)
        a, b = Mock(), Mock()
        stats = InferenceMetrics(1, 2, 3)
        with (patch("src.models.occ_runtime._load", side_effect=[(a, stats), (b, stats)]) as load,
              patch("src.models.occ_runtime.sys") as platform):
            platform.platform = "linux"
            for name in ("agent", "agent", "rag", "agent"):
                session.activate(Path(name), quantized=name == "agent")
            self.assertEqual(load.call_count, 2)
            self.assertEqual(len(session.events), 3)
            b._model.to.assert_called_once_with("cpu")
            a._model.to.assert_called_with("cuda:0")
        session.close()
        a.close.assert_called_once()
        b.close.assert_called_once()
