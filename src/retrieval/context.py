"""Select complete evidence units under the generator's own prompt budget."""

from dataclasses import dataclass
from typing import Protocol

from src.contracts import Hit


class DocumentTokenizer(Protocol):
    def apply_chat_template(self, conversation, **kwargs) -> list[int]: ...


@dataclass(frozen=True)
class ContextSelection:
    hits: tuple[Hit, ...]
    prompt_tokens: int


def select_context(
    question: str, hits: tuple[Hit, ...], tokenizer: DocumentTokenizer, *,
    max_prompt_tokens: int, max_new_tokens: int, model_max_tokens: int,
) -> ContextSelection:
    if min(max_prompt_tokens, max_new_tokens, model_max_tokens) < 1:
        raise ValueError("Generator token limits must be positive")
    limit = min(max_prompt_tokens, model_max_tokens - max_new_tokens)
    messages = [{"role": "user", "content": question}]

    def tokens(selection: list[Hit]) -> int:
        return len(tokenizer.apply_chat_template(
            messages, documents=[{"text": hit.chunk.text} for hit in selection],
            add_generation_prompt=True, tokenize=True, return_dict=False, truncation=False,
        ))

    selected: list[Hit] = []
    seen: set[str] = set()
    prompt_tokens = tokens(selected)
    if prompt_tokens > limit:
        raise ValueError("Question and template exceed the generator prompt budget")
    for hit in hits:
        if hit.doc_id in seen:
            continue
        candidate = [*selected, hit]
        candidate_tokens = tokens(candidate)
        if candidate_tokens <= limit:
            selected = candidate
            seen.add(hit.doc_id)
            prompt_tokens = candidate_tokens
    return ContextSelection(tuple(selected), prompt_tokens)
