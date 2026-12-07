"""Local, sequential inference for the pinned OCC models."""

import gc
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from time import perf_counter
from typing import Protocol

MIB = 1024**2
_GPU_SESSION = Lock()


class PromptBudgetError(ValueError):
    """The full rendered prompt and output reserve do not fit."""


@dataclass(frozen=True)
class InferenceMetrics:
    seconds: float
    peak_allocated_mib: float
    peak_reserved_mib: float


class CompletionBackend(Protocol):
    tokenizer: object
    model_max_tokens: int

    def complete(
        self, messages: list[dict], *, max_prompt_tokens: int, max_new_tokens: int, **template,
    ) -> str: ...


class OccRuntime:
    def __init__(self, torch, model, tokenizer) -> None:
        self._torch = torch
        self._model = model
        self.tokenizer = tokenizer
        self.model_max_tokens = model.config.text_config.max_position_embeddings
        self.last_metrics: InferenceMetrics | None = None

    def close(self) -> None:
        self._model = None

    def complete(
        self, messages: list[dict], *, max_prompt_tokens: int, max_new_tokens: int, **template,
    ) -> str:
        model = self._model
        if model is None:
            raise RuntimeError("The OCC session is closed")
        self.last_metrics = None
        if min(max_prompt_tokens, max_new_tokens) < 1:
            raise PromptBudgetError("Token budgets must be positive")
        args = self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True, return_dict=True,
            return_tensors="pt", truncation=False, **template,
        )
        prompt = args["input_ids"].shape[-1]
        if prompt > min(max_prompt_tokens, self.model_max_tokens - max_new_tokens):
            raise PromptBudgetError("The full OCC prompt exceeds the token budget")

        torch = self._torch
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        args = args.to(model.device)
        with torch.inference_mode():
            output = model.generate(**args, max_new_tokens=max_new_tokens, do_sample=False, use_cache=True)
        torch.cuda.synchronize()
        self.last_metrics = _measure(torch, start)
        continuation = output[0, prompt:].tolist()
        eos = model.generation_config.eos_token_id
        eos = set(eos if isinstance(eos, (tuple, list)) else (eos,))
        eos.add(self.tokenizer.eos_token_id)
        stop = next((i for i, token in enumerate(continuation) if token in eos), len(continuation))
        if stop == len(continuation) and len(continuation) >= max_new_tokens:
            raise RuntimeError("The OCC completion reached the output token limit")
        return self.tokenizer.decode(continuation[:stop], skip_special_tokens=False).strip()


def _measure(torch, start: float) -> InferenceMetrics:
    return InferenceMetrics(
        perf_counter() - start, torch.cuda.max_memory_allocated() / MIB,
        torch.cuda.max_memory_reserved() / MIB,
    )


@contextmanager
def local_occ(snapshot: Path, *, quantized: bool):
    """Load one CUDA model and release its weights before opening the next."""
    import torch
    from transformers import AutoModelForImageTextToText, AutoTokenizer, BitsAndBytesConfig

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the local OCC runtime")
    if not _GPU_SESSION.acquire(blocking=False):
        raise RuntimeError("Close the current OCC model before loading another")
    runtime = None
    model = None
    try:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        started = perf_counter()
        tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True, trust_remote_code=False)
        options = {}
        if quantized:
            options["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16,
            )
        model = AutoModelForImageTextToText.from_pretrained(
            snapshot, dtype=torch.float16, device_map={"": 0}, use_kernels=False,
            local_files_only=True, trust_remote_code=False, use_safetensors=True, **options,
        ).eval()
        if model.dtype != torch.float16 or (quantized and not getattr(model, "is_loaded_in_4bit", False)):
            raise RuntimeError("Unexpected OCC precision")
        torch.cuda.synchronize()
        metrics = _measure(torch, started)
        runtime = OccRuntime(torch, model, tokenizer)
        model = None
        torch.cuda.empty_cache()
        yield runtime, metrics
    finally:
        try:
            if runtime is not None:
                runtime.close()
            model = None
            gc.collect()
            torch.cuda.empty_cache()
        finally:
            _GPU_SESSION.release()
