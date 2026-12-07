"""Deterministic dispatch of validated tool envelopes, with no model calls."""

from dataclasses import asdict

from src.contracts import Action, HybridResult, HybridSearch, SearchMetadata, ToolFailure, ToolOutcome
from src.models.embedder import EmbeddingLimitError
from src.retrieval.hybrid import Index
from src.security.validation import InvalidAction, validate_action
from src.tools.hybrid_search import CorpusMismatch, IndexedHybridTool
from src.tools.sql_search import SqlSearch


class ToolDispatcher:
    def __init__(self, index: Index, sqlite: SqlSearch) -> None:
        self._sqlite = sqlite
        self._hybrid = IndexedHybridTool(index, sqlite)

    def dispatch(self, raw: str, *, history: tuple[Action, ...] = ()) -> ToolOutcome:
        action = None
        operations: list[str] = []
        try:
            action = validate_action(raw, history=history, themes=self._sqlite.themes)
            if action == "finish":
                return ToolOutcome("OK", action)
            if isinstance(action, HybridSearch):
                result = self._hybrid.hybrid_search(action, operations=operations)
            elif isinstance(action, SearchMetadata):
                operations.append("search_metadata")
                result = self._sqlite.search_metadata(action)
                if len(result.papers) > action.limit:
                    raise RuntimeError("Metadata result exceeds limit")
            else:
                operations.append("get_statistics")
                result = self._sqlite.get_statistics(action)
            if not isinstance(result, HybridResult) and result.corpus != self._sqlite.corpus:
                raise CorpusMismatch("Structured result refers to a different corpus")
            return ToolOutcome("OK", action, result, operations=tuple(operations))
        except InvalidAction as exc:
            failure = ToolFailure("INVALID_ACTION", exc.reason, str(exc))
        except EmbeddingLimitError:
            failure = ToolFailure("INVALID_ACTION", "query_token_limit", "Query exceeds the embedding token limit.")
        except CorpusMismatch:
            failure = ToolFailure("TOOL_ERROR", "corpus_mismatch", "The local corpus artifacts do not match.")
        except Exception:
            failure = ToolFailure("TOOL_ERROR", "execution_failed", "The tool could not complete its operation.")
        return ToolOutcome(failure.code, action, error=failure, operations=tuple(operations))


def tool_payload(outcome: ToolOutcome) -> dict:
    """Serialize a tool result without passing the internal SQL mask to the model."""
    action = outcome.action
    result = outcome.result
    if isinstance(result, HybridResult):
        data = {"request": asdict(result.request), "retrieval": asdict(result.retrieval)}
    else:
        data = None if result is None else asdict(result)
    return {
        "status": outcome.status,
        "action": action.action if action is not None and action != "finish" else action,
        "result": data,
        "error": None if outcome.error is None else asdict(outcome.error),
    }
