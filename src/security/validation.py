import json
from typing import Protocol

from pydantic import ValidationError

from src.contracts import Action, Decision, Filters, GetStatistics, Hit, HybridSearch, RagAnswer, SearchMetadata, Source
from src.tools.schemas import ACTION_SCHEMA, FinishAction, HybridAction, MetadataAction

MAX_ACTION_LENGTH = 16_384


class InvalidAction(ValueError):
    """Unknown, forbidden or malformed planner action."""

    def __init__(self, message: str, *, reason: str = "invalid_arguments") -> None:
        super().__init__(message)
        self.reason = reason


def _unique_pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
    fields = {}
    for key, value in pairs:
        if key in fields:
            raise ValueError("Duplicate JSON field")
        fields[key] = value
    return fields


def _reject_constant(_value: str) -> None:
    raise ValueError("Invalid JSON constant")


def strict_json(raw: str) -> object:
    return json.loads(raw, object_pairs_hook=_unique_pairs, parse_constant=_reject_constant)


def completion_text(raw: str) -> str:
    return raw.strip().removesuffix("<|im_end|>").rsplit("</think>", 1)[-1].strip()


def strip_json_fence(text: str) -> str:
    if text.startswith("```json\n") and text.endswith("\n```"):
        return text[len("```json\n"):-len("\n```")]
    return text


def validate_action(
    raw: str, *, history: tuple[Action, ...] = (), themes: frozenset[str] | None = None,
) -> Decision:
    """Convert exactly one JSON envelope to a normalized internal decision."""
    if not isinstance(raw, str) or len(raw) > MAX_ACTION_LENGTH:
        raise InvalidAction("Expected a JSON tool envelope within the size limit.", reason="invalid_json")
    try:
        value = strict_json(raw)
    except (ValueError, RecursionError):
        raise InvalidAction("Expected one strict JSON object.", reason="invalid_json") from None
    try:
        parsed = ACTION_SCHEMA.validate_python(value)
    except ValidationError as exc:
        if exc.errors(include_input=False, include_context=False)[0]["type"] == "union_tag_invalid":
            raise InvalidAction("Unsupported tool action.", reason="unsupported_action") from None
        raise InvalidAction("Arguments do not match the tool schema.") from None
    if isinstance(parsed, FinishAction):
        return "finish"
    args = parsed.arguments
    filters = Filters(**args.filters.model_dump())
    if themes is not None and filters.theme is not None and filters.theme not in themes:
        raise InvalidAction("Unknown corpus theme.", reason="unknown_theme")
    action: Action
    if isinstance(parsed, HybridAction):
        action = HybridSearch(parsed.arguments.query, parsed.arguments.top_k, filters)
    elif isinstance(parsed, MetadataAction):
        action = SearchMetadata(filters, parsed.arguments.limit)
    else:
        action = GetStatistics(parsed.arguments.group_by, filters)
    if action in history:
        raise InvalidAction("This normalized action has already been attempted.", reason="repeat_action")
    return action


class FormatError(ValueError):
    """Invalid generator JSON, status or local citation."""


def validate_answer(raw: str, context: tuple[Hit, ...]) -> RagAnswer:
    """Validate model citations against the actual 1-based document order."""
    text = strip_json_fence(completion_text(raw))
    try:
        value = strict_json(text)
    except (ValueError, RecursionError):
        raise FormatError("Expected one strict JSON answer.") from None
    if not isinstance(value, dict) or set(value) - {"status", "answer", "full_answer", "sources"}:
        raise FormatError("The answer has an invalid shape.")
    status, answer, ids = value.get("status"), value.get("answer"), value.get("sources")
    full_answer = value.get("full_answer", answer)
    if not isinstance(answer, str) or not isinstance(full_answer, str) or not isinstance(ids, list):
        raise FormatError("The answer fields have invalid types.")
    if status == "UNANSWERABLE" and not ids:
        return RagAnswer(status, answer, full_answer, ())
    if (status != "ANSWERABLE" or not ids or not full_answer.strip()
            or any(type(i) is not int or not 1 <= i <= len(context) for i in ids)):
        raise FormatError("The answer status or source identifiers are invalid.")
    return RagAnswer(status, answer, full_answer, tuple(dict.fromkeys(ids)))


def resolve_sources(answer: RagAnswer, context: tuple[Hit, ...]) -> tuple[Source, ...]:
    if answer.status == "UNANSWERABLE" and not answer.sources:
        return ()
    if (answer.status != "ANSWERABLE" or not answer.sources
            or any(type(i) is not int or not 1 <= i <= len(context) for i in answer.sources)):
        raise FormatError("The source identifiers are invalid for this context.")
    chunks = (context[i - 1].chunk for i in dict.fromkeys(answer.sources))
    return tuple(Source(c.doc_id, c.title, c.url, c.chunk_id) for c in chunks)


class Validator(Protocol):
    def validate_action(self, raw: str) -> Decision:
        """Raise InvalidAction before dispatch on any contract violation."""
        ...

    def validate_answer(self, raw: str, context: tuple[Hit, ...]) -> RagAnswer:
        """Raise FormatError on invalid output."""
        ...

    def resolve_sources(
        self, answer: RagAnswer, context: tuple[Hit, ...],
    ) -> tuple[Source, ...]: ...
