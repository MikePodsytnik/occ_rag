from typing import Protocol


class QueryCleaner(Protocol):
    def clean(self, question: str) -> str:
        """Return a search string while preserving the original question in state."""
        ...


class WhitespaceQueryCleaner:
    """Normalize whitespace in the search copy of the user's question."""

    def clean(self, question: str) -> str:
        return " ".join(question.split())
