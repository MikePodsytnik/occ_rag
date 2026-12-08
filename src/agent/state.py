from typing import TypedDict

from src.contracts import (
    Action, AnswerStatus, CorpusIdentity, Decision, ErrorStatus, Hit, RagAnswer, Response, ToolResult, TraceEvent,
)


class AgentState(TypedDict):
    request_id: str
    started: float
    feedback: str | None
    stop_reason: str
    generator_calls: int
    corpus: CorpusIdentity
    index_version: str
    question: str
    search_query: str
    raw_action: str | None
    action: Decision | None
    tool_history: tuple[Action, ...]
    result: ToolResult | None
    hits: tuple[Hit, ...]
    context: tuple[Hit, ...]
    context_prompt_tokens: int
    raw_answer: str | None
    answer: RagAnswer | None
    attempts: int
    tool_calls: int
    trace: tuple[TraceEvent, ...]
    status: AnswerStatus | ErrorStatus | None
    error: str | None
    response: Response | None
