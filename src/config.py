"""Proposed defaults. No environment reads or model loading on import."""

from dataclasses import dataclass
from pathlib import Path

DEFAULT_MAX_DOCUMENT_TOKENS = 32768
MAX_QUERY_CHARS = 2048


@dataclass(frozen=True)
class RetrievalSettings:
    sparse_candidates: int = 50
    dense_candidates: int = 50
    rrf_k: int = 60

    def __post_init__(self) -> None:
        for value in (self.sparse_candidates, self.dense_candidates, self.rrf_k):
            if type(value) is not int or value < 1:
                raise ValueError("Candidate depths and RRF k must be positive integers")


@dataclass(frozen=True)
class Settings:
    data_dir: Path = Path("data")
    models_dir: Path = Path("models")
    max_attempts: int = 3
    max_tool_calls: int = 6
    max_query_chars: int = MAX_QUERY_CHARS
    max_document_tokens: int = DEFAULT_MAX_DOCUMENT_TOKENS
    max_context_tokens: int = 4096
    max_new_tokens: int = 3072
    retrieval: RetrievalSettings = RetrievalSettings()
