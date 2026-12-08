from dataclasses import dataclass
from typing import Protocol

from src.config import Settings
from src.contracts import Hit, RagAnswer, Source, ToolFailure
from src.models.occ_runtime import CompletionBackend, PromptBudgetError
from src.retrieval.context import ContextSelection, select_context
from src.security.validation import FormatError, resolve_sources, validate_answer


class Generator(Protocol):
    def select(self, question: str, hits: tuple[Hit, ...]) -> ContextSelection: ...

    def generate(self, question: str, context: tuple[Hit, ...]) -> str:
        """Return raw model output for the original question and ordered documents."""
        ...


_DELIMITERS = (
    "<|im_start|>", "<|im_end|>", "<|query_start|>", "<|query_end|>",
    "<|source_start|>", "<|source_end|>", "<|source_id|>", "<think>", "</think>",
)


def rag_input(question: str, context: tuple[Hit, ...]) -> tuple[list[dict], list[dict]]:
    texts = [hit.chunk.text for hit in context]
    if any(marker in text for text in (question, *texts) for marker in _DELIMITERS):
        raise FormatError("Input contains a reserved OCC-RAG template delimiter.")
    return [{"role": "user", "content": question}], [{"text": text} for text in texts]


@dataclass(frozen=True)
class GenerationOutcome:
    answer: RagAnswer | None = None
    sources: tuple[Source, ...] = ()
    error: ToolFailure | None = None


class OCCRag:
    def __init__(self, backend: CompletionBackend, *, settings: Settings = Settings()) -> None:
        self.backend = backend
        self.settings = settings

    def select(self, question: str, hits: tuple[Hit, ...]) -> ContextSelection:
        rag_input(question, hits)
        return select_context(
            question, hits, self.backend.tokenizer, max_prompt_tokens=self.settings.max_context_tokens,
            max_new_tokens=self.settings.max_new_tokens, model_max_tokens=self.backend.model_max_tokens,
        )

    def generate(self, question: str, context: tuple[Hit, ...]) -> str:
        messages, documents = rag_input(question, context)
        return self.backend.complete(
            messages, documents=documents, max_prompt_tokens=self.settings.max_context_tokens,
            max_new_tokens=self.settings.max_new_tokens,
        )

    def answer(self, question: str, context: tuple[Hit, ...]) -> GenerationOutcome:
        try:
            answer = validate_answer(self.generate(question, context), context)
            return GenerationOutcome(answer, resolve_sources(answer, context))
        except FormatError as exc:
            return GenerationOutcome(error=ToolFailure("FORMAT_ERROR", "rag_format", str(exc)))
        except PromptBudgetError:
            return GenerationOutcome(error=ToolFailure("TOOL_ERROR", "rag_budget", "The RAG prompt exceeds its budget."))
        except Exception:
            return GenerationOutcome(error=ToolFailure("TOOL_ERROR", "rag_failed", "The local generator failed."))
