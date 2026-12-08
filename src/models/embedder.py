from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from src.config import DEFAULT_MAX_DOCUMENT_TOKENS
from src.retrieval.chunking import TokenChunker

QUERY_PREFIX = "Instruct: Find scientific paper passages that answer the research question.\nQuery: "


@dataclass(frozen=True)
class EmbeddingSpec:
    model_revision: str
    tokenizer_revision: str
    dimension: int
    max_tokens: int
    query_prefix: str = QUERY_PREFIX
    pooling: str = "last_token"
    dtype: str = "float32"


class Embedder(Protocol):
    spec: EmbeddingSpec

    def encode_documents(self, texts: Sequence[str]) -> NDArray[np.float32]: ...

    def encode_query(self, query: str) -> NDArray[np.float32]: ...


class EmbeddingLimitError(ValueError):
    """The exact encoded input would exceed the configured model limit."""


class QwenEmbedder:
    """Qwen3 embedding with explicit untruncated tokenization and last-token pooling."""

    def __init__(
        self, snapshot: Path, *, device: str, max_tokens: int = DEFAULT_MAX_DOCUMENT_TOKENS,
    ) -> None:
        import torch
        from transformers import AutoModel

        if device not in {"cpu", "cuda"}:
            raise ValueError("Expected cpu or cuda")
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is required for dense indexing")
        self._torch = torch
        self.device = device
        self.chunker = TokenChunker.from_snapshot(snapshot, max_tokens)
        self.chunker.tokenizer.padding_side = "left"
        self._model = AutoModel.from_pretrained(
            snapshot, local_files_only=True, trust_remote_code=False, use_safetensors=True,
            dtype=torch.float32, attn_implementation="sdpa",
        ).to(device).eval()
        self.spec = EmbeddingSpec(
            snapshot.name, snapshot.name, self._model.config.hidden_size, self.chunker.max_tokens,
        )

    def _encode(self, texts: Sequence[str]) -> NDArray[np.float32]:
        if not texts:
            return np.empty((0, self.spec.dimension), dtype=np.float32)
        tokenizer = self.chunker.tokenizer
        features = tokenizer(list(texts), add_special_tokens=True, truncation=False, padding=False)
        for i, ids in enumerate(features["input_ids"]):
            if not 0 < len(ids) <= self.spec.max_tokens:
                raise EmbeddingLimitError(
                    f"Embedding input {i} has {len(ids)} tokens, limit is {self.spec.max_tokens}"
                )
        inputs = tokenizer.pad(features, padding=True, return_tensors="pt").to(self.device)
        with self._torch.inference_mode():
            hidden = self._model(**inputs, use_cache=False).last_hidden_state
            vectors = self._torch.nn.functional.normalize(hidden[:, -1, :], p=2, dim=1)
        return np.ascontiguousarray(vectors.cpu().numpy(), dtype=np.float32)

    def encode_documents(self, texts: Sequence[str]) -> NDArray[np.float32]:
        return self._encode(texts)

    def encode_query(self, query: str) -> NDArray[np.float32]:
        return self._encode([self.spec.query_prefix + query])[0]
