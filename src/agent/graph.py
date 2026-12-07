from typing import Protocol

from src.contracts import Response


class Assistant(Protocol):
    def run(self, question: str, *, request_id: str) -> Response: ...
