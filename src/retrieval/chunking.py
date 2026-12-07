from pathlib import Path
from typing import Protocol

from src.config import DEFAULT_MAX_DOCUMENT_TOKENS
from src.contracts import Chunk, Paper


class Chunker(Protocol):
    def split(self, paper: Paper) -> tuple[Chunk, ...]: ...


def document_text(paper: Paper) -> str:
    return f"{paper.title}\n\n{paper.abstract}"


class Tokenizer(Protocol):
    def encode(
        self, text: str, *, add_special_tokens: bool, truncation: bool,
    ) -> list[int]: ...

    def num_special_tokens_to_add(self, pair: bool = False) -> int: ...


class TokenChunker:
    """Keep short documents whole and split longer ones without losing text."""

    separators = ("\n\n", "\n", ". ", " ", "")

    def __init__(
        self, tokenizer: Tokenizer, max_tokens: int, *, model_max_tokens: int,
    ) -> None:
        if max_tokens < 1 or model_max_tokens < 1:
            raise ValueError("Token limits must be positive")
        self.tokenizer = tokenizer
        self.max_tokens = min(max_tokens, model_max_tokens)
        self._text_budget = self.max_tokens - tokenizer.num_special_tokens_to_add(pair=False)
        if self._text_budget < 1:
            raise ValueError("Document token limit leaves no room for text")

    @classmethod
    def from_snapshot(
        cls, path: Path, max_tokens: int = DEFAULT_MAX_DOCUMENT_TOKENS,
    ) -> "TokenChunker":
        from transformers import AutoConfig, AutoTokenizer

        model_config = AutoConfig.from_pretrained(path, local_files_only=True, trust_remote_code=False)
        tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
        model_limit = min(model_config.max_position_embeddings, tokenizer.model_max_length)
        return cls(tokenizer, max_tokens, model_max_tokens=model_limit)

    def _token_count(self, text: str, *, specials: bool) -> int:
        return len(self.tokenizer.encode(text, add_special_tokens=specials, truncation=False))

    def _split_long(self, text: str, budget: int) -> list[str]:
        from langchain_text_splitters import RecursiveCharacterTextSplitter

        parts = RecursiveCharacterTextSplitter(
            separators=list(self.separators),
            keep_separator="start",
            strip_whitespace=False,
            chunk_size=budget,
            chunk_overlap=0,
            length_function=lambda part: self._token_count(part, specials=False),
        ).split_text(text)
        if not parts or "".join(parts) != text:
            raise RuntimeError("Splitting did not preserve the document text")

        checked = []
        for part in parts:
            if self._token_count(part, specials=True) <= self.max_tokens:
                checked.append(part)
            elif budget > 1:
                # Token counts of adjacent pieces are not necessarily additive.
                checked.extend(self._split_long(part, max(1, budget // 2)))
            else:
                raise ValueError("Document token limit cannot fit the smallest text fragment")
        return checked

    def split(self, paper: Paper) -> tuple[Chunk, ...]:
        text = document_text(paper)
        if self._token_count(text, specials=True) <= self.max_tokens:
            parts = [text]
        else:
            parts = self._split_long(text, self._text_budget)
        return tuple(
            Chunk(chunk_id=f"{paper.doc_id}:{i}", doc_id=paper.doc_id,
                  text=part, title=paper.title, url=paper.url)
            for i, part in enumerate(parts)
        )
