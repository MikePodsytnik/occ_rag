"""State updates for a single question. No model or storage access at import."""

import json
from time import perf_counter

from src.agent.state import AgentState
from src.config import Settings
from src.contracts import (
    Filters, HybridResult, HybridSearch, MetadataResult, Response, Source, StatisticsResult, TraceEvent,
)
from src.models.occ_agent import Planner
from src.models.occ_rag import Generator
from src.retrieval.query_cleaning import WhitespaceQueryCleaner
from src.security.validation import FormatError, InvalidAction, resolve_sources, validate_action, validate_answer
from src.tools.dispatch import ToolDispatcher


def elapsed(start):
    return (perf_counter() - start) * 1000


def failure(status, reason):
    return dict(status=status, error=reason, stop_reason=reason)


def structured_answer(result):
    if isinstance(result, StatisticsResult):
        return json.dumps(result.counts, ensure_ascii=False, sort_keys=True), ()
    sources = tuple(Source(p.doc_id, p.title, p.url, None) for p in result.papers)
    rows = [dict(doc_id=p.doc_id, title=p.title, year=p.year, authors=p.authors,
                 themes=p.themes, url=p.url, doi=p.doi, arxiv_id=p.arxiv_id, source=p.source)
            for p in result.papers]
    return json.dumps(rows, ensure_ascii=False), sources


class Nodes:
    def __init__(self, planner: Planner, generator: Generator, tools: ToolDispatcher,
                 themes: frozenset[str], settings: Settings):
        self.planner = planner
        self.generator = generator
        self.tools = tools
        self.themes = themes
        self.settings = settings
        if not (1 <= settings.max_attempts <= 3 and 1 <= settings.max_tool_calls <= 6):
            raise ValueError("Invalid graph limits")

    def normalize_query(self, s: AgentState):
        query = WhitespaceQueryCleaner().clean(s["question"])
        if not query or len(query) > self.settings.max_query_chars:
            return failure("INVALID_ACTION", "invalid_question")
        return dict(search_query=query)

    def plan(self, s: AgentState):
        start = perf_counter()
        try:
            raw = self.planner.plan(s["question"], s["search_query"], s["tool_history"], s["feedback"])
            update = dict(raw_action=raw)
        except InvalidAction as exc:
            update = failure("INVALID_ACTION", exc.reason)
        except Exception:
            update = failure("TOOL_ERROR", "planner_failed")
        event = TraceEvent("plan", elapsed(start), 0, update.get("status", "OK"))
        return dict(update, attempts=s["attempts"] + 1, trace=(*s["trace"], event))

    def validate_action(self, s: AgentState):
        start = perf_counter()
        try:
            action = validate_action(s["raw_action"], history=s["tool_history"], themes=self.themes)
        except InvalidAction as exc:
            event = TraceEvent("validate_action", elapsed(start), 0, "INVALID_ACTION")
            return dict(failure("INVALID_ACTION", exc.reason), trace=(*s["trace"], event))
        if action == "finish":
            event = TraceEvent("finish", elapsed(start), 0, "OK")
            return dict(action=action, status="UNANSWERABLE", stop_reason="finish", trace=(*s["trace"], event))
        cost = 1 + int(isinstance(action, HybridSearch) and action.filters != Filters())
        if s["tool_calls"] + cost > self.settings.max_tool_calls:
            return dict(status="UNANSWERABLE", stop_reason="operation_limit")
        return dict(action=action)

    def execute_tool(self, s: AgentState):
        start = perf_counter()
        action = s["action"]
        out = self.tools.dispatch(s["raw_action"], history=s["tool_history"])
        result = out.result
        update = dict(result=result, tool_history=(*s["tool_history"], action),
                      tool_calls=s["tool_calls"] + len(out.operations))
        count = 0
        if out.error:
            update.update(failure(out.error.code, out.error.reason))
        elif isinstance(result, HybridResult):
            retrieval = result.retrieval
            if (retrieval.corpus, retrieval.index_version) != (s["corpus"], s["index_version"]):
                update.update(failure("TOOL_ERROR", "artifact_mismatch"))
            else:
                count = len(retrieval.hits)
                mask = result.allowed_doc_ids
                hits = {hit.doc_id: hit for hit in retrieval.hits}
                for hit in s["hits"]:
                    if mask is None or hit.doc_id in mask:
                        hits.setdefault(hit.doc_id, hit)
                update.update(hits=tuple(hits.values()), search_query=retrieval.query)
                if not count:
                    update.update(status="UNANSWERABLE", stop_reason="empty_search")
        elif isinstance(result, (MetadataResult, StatisticsResult)) and result.corpus == s["corpus"]:
            count = len(result.papers if isinstance(result, MetadataResult) else result.counts)
            update.update(status="ANSWERABLE", stop_reason="structured")
        else:
            update.update(failure("TOOL_ERROR", "artifact_mismatch"))
        status = update["status"] if "error" in update else "OK"
        event = TraceEvent(action.action, elapsed(start), count, status, out.operations)
        return dict(update, trace=(*s["trace"], event))

    def generate(self, s: AgentState):
        start = perf_counter()
        update = {}
        try:
            selected = self.generator.select(s["question"], s["hits"])
            update.update(context=selected.hits, context_prompt_tokens=selected.prompt_tokens)
            if not selected.hits:
                update.update(status="UNANSWERABLE", stop_reason="empty_context")
            else:
                update["generator_calls"] = s["generator_calls"] + 1
                update["raw_answer"] = self.generator.generate(s["question"], selected.hits)
        except FormatError:
            update.update(failure("FORMAT_ERROR", "invalid_template"))
        except Exception:
            update.update(failure("TOOL_ERROR", "generation_failed"))
        event = TraceEvent("generate", elapsed(start), len(update.get("context", ())),
                           update.get("status", "OK"), prompt_tokens=update.get("context_prompt_tokens", 0))
        return dict(update, trace=(*s["trace"], event))

    def validate_answer(self, s: AgentState):
        start = perf_counter()
        try:
            answer = validate_answer(s["raw_answer"], s["context"])
            update = dict(answer=answer, status=answer.status,
                          stop_reason="answered" if answer.status == "ANSWERABLE" else "insufficient_evidence")
        except FormatError:
            update = failure("FORMAT_ERROR", "invalid_answer")
        event = TraceEvent("validate_answer", elapsed(start), 0, update["status"])
        return dict(update, trace=(*s["trace"], event))

    def retry(self, s: AgentState):
        if s["attempts"] >= self.settings.max_attempts or s["tool_calls"] >= self.settings.max_tool_calls:
            return dict(stop_reason="round_limit" if s["attempts"] >= self.settings.max_attempts else "operation_limit")
        feedback = (f'{s["stop_reason"]}. Evidence from previous searches is already retained. '
                    'For comparisons or multi-part questions, search ONLY the missing subject next. '
                    'Skip the first subquestion if it was already searched, even if the question says '
                    'to start there. Otherwise try a different English query or top_k. '
                    'Respect explicit constraints. Never repeat an action from history.')
        return dict(status=None, feedback=feedback, raw_answer=None, answer=None, raw_action=None,
                    context=(), context_prompt_tokens=0, action=None, result=None, stop_reason="")

    def finalize(self, s: AgentState):
        result = s["result"] if s["stop_reason"] == "structured" else None
        text, sources = "", ()
        if result is not None:
            text, sources = structured_answer(result)
        elif s["status"] == "ANSWERABLE":
            text = s["answer"].full_answer
            sources = resolve_sources(s["answer"], s["context"])
        elif s["status"] == "UNANSWERABLE":
            text = "Недостаточно данных для ответа."
        return dict(response=Response(
            request_id=s["request_id"], status=s["status"], answer=text, sources=sources,
            trace=s["trace"], attempts=s["attempts"], tool_calls=s["tool_calls"],
            structured=result, error=s["error"], latency_ms=elapsed(s["started"]),
            planner_calls=s["attempts"], generator_calls=s["generator_calls"], stop_reason=s["stop_reason"],
        ))
