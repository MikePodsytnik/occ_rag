"""Internal types after validation. Type hints alone do not validate input."""

from dataclasses import dataclass
from typing import Literal, TypeAlias

RetrievalMode: TypeAlias = Literal["sparse", "dense", "hybrid"]
GroupBy: TypeAlias = Literal["year", "theme"]
AnswerStatus: TypeAlias = Literal["ANSWERABLE", "UNANSWERABLE"]
ErrorStatus: TypeAlias = Literal["FORMAT_ERROR", "TOOL_ERROR", "INVALID_ACTION"]


@dataclass(frozen=True)
class Paper:
    doc_id: str
    title: str
    abstract: str
    authors: tuple[str, ...]
    year: int
    themes: tuple[str, ...]
    url: str
    source: str
    doi: str | None = None
    arxiv_id: str | None = None


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    text: str
    title: str
    url: str


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    rank: int
    bm25_score: float | None = None
    sparse_rank: int | None = None
    dense_similarity: float | None = None
    dense_rank: int | None = None
    rrf_score: float | None = None

    @property
    def doc_id(self) -> str:
        return self.chunk.doc_id


@dataclass(frozen=True)
class Filters:
    theme: str | None = None
    year_from: int | None = None
    year_to: int | None = None
    author: str | None = None


@dataclass(frozen=True)
class HybridSearch:
    query: str
    top_k: int
    filters: Filters = Filters()
    action: Literal["hybrid_search"] = "hybrid_search"


@dataclass(frozen=True)
class SearchMetadata:
    filters: Filters
    limit: int
    action: Literal["search_metadata"] = "search_metadata"


@dataclass(frozen=True)
class GetStatistics:
    group_by: GroupBy
    filters: Filters = Filters()
    action: Literal["get_statistics"] = "get_statistics"


Action: TypeAlias = HybridSearch | SearchMetadata | GetStatistics
Decision: TypeAlias = Action | Literal["finish"]


@dataclass(frozen=True)
class CorpusIdentity:
    version: str
    sha256: str


@dataclass(frozen=True)
class RetrievalResult:
    query: str
    mode: RetrievalMode
    corpus: CorpusIdentity
    index_version: str
    hits: tuple[Hit, ...]


@dataclass(frozen=True)
class HybridResult:
    request: HybridSearch
    retrieval: RetrievalResult
    allowed_doc_ids: frozenset[str] | None = None  # Internal SQL mask for retry context.


@dataclass(frozen=True)
class MetadataResult:
    request: SearchMetadata
    corpus: CorpusIdentity
    papers: tuple[Paper, ...]


@dataclass(frozen=True)
class StatisticsResult:
    request: GetStatistics
    corpus: CorpusIdentity
    counts: dict[str, int]


StructuredResult: TypeAlias = MetadataResult | StatisticsResult
ToolResult: TypeAlias = HybridResult | StructuredResult


@dataclass(frozen=True)
class ToolFailure:
    code: ErrorStatus
    reason: str
    message: str


@dataclass(frozen=True)
class ToolOutcome:
    status: Literal["OK", "INVALID_ACTION", "TOOL_ERROR"]
    action: Decision | None = None
    result: ToolResult | None = None
    error: ToolFailure | None = None
    operations: tuple[str, ...] = ()


@dataclass(frozen=True)
class RagAnswer:
    status: AnswerStatus
    answer: str
    full_answer: str
    sources: tuple[int, ...]  # One-based positions in the exact generation context.


@dataclass(frozen=True)
class Source:
    doc_id: str
    title: str
    url: str
    chunk_id: str | None


@dataclass(frozen=True)
class TraceEvent:
    tool: str
    latency_ms: float
    result_count: int
    status: Literal["OK"] | ErrorStatus | AnswerStatus
    operations: tuple[str, ...] = ()
    prompt_tokens: int = 0


@dataclass(frozen=True)
class Response:
    request_id: str
    status: AnswerStatus | ErrorStatus
    answer: str
    sources: tuple[Source, ...]
    trace: tuple[TraceEvent, ...]
    attempts: int
    tool_calls: int
    structured: StructuredResult | None = None
    error: str | None = None
    latency_ms: float = 0
    planner_calls: int = 0
    generator_calls: int = 0
    stop_reason: str = ""
