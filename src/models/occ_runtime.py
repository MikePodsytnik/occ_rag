"""Local, sequential inference for the pinned OCC models."""

import gc
import sys
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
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


def _load(torch, snapshot: Path, quantized: bool):
    from transformers import AutoModelForImageTextToText, AutoTokenizer, BitsAndBytesConfig

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    started = perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True, trust_remote_code=False)
    options = {}
    if quantized:
        options["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16,
        )
    # On Windows CUDA allocator warm-up and opening the single RAG shard
    # can reserve two full checkpoints at once (WinError 1455).
    stage_cpu = sys.platform == "win32" and not quantized
    model = AutoModelForImageTextToText.from_pretrained(
        snapshot, dtype=torch.float16, device_map={"": "cpu" if stage_cpu else 0}, use_kernels=False,
        local_files_only=True, trust_remote_code=False, use_safetensors=True, **options,
    ).eval()
    if stage_cpu:
        gc.collect()
        model.to("cuda:0")
    if model.dtype != torch.float16 or (quantized and not getattr(model, "is_loaded_in_4bit", False)):
        raise RuntimeError("Unexpected OCC precision")
    torch.cuda.synchronize()
    metrics = _measure(torch, started)
    runtime = OccRuntime(torch, model, tokenizer)
    model = None
    torch.cuda.empty_cache()
    return runtime, metrics


class _WeightCache:
    """File-backed host storage for immutable inference weights on Windows."""

    def __init__(self, torch, model, directory: Path):
        self.folder = TemporaryDirectory(prefix="occ-", dir=directory)
        params = [(name, p) for name, p in model.named_parameters() if p.nbytes >= MIB]
        # A shared mapping is charged to its own file, not the Windows page file.
        storage = torch.from_file(str(Path(self.folder.name) / "weights"), shared=True,
                                  size=sum(p.nbytes for _, p in params), dtype=torch.uint8)
        self.views = {}
        offset = 0
        for name, p in params:
            view = storage[offset:offset + p.nbytes].view(p.dtype).view(p.shape)
            view.copy_(p.detach())
            self.views[name] = view
            offset += p.nbytes

    def park(self, model):
        # Keep Parameter objects (including Params4bit and tied weights) intact.
        for name, p in model.named_parameters():
            if name in self.views:
                p.data = self.views[name]
        model.to("cpu")  # Small parameters, quantization state and buffers.

    def close(self):
        self.views.clear()
        self.folder.cleanup()


class OccSession:
    """One CUDA slot. Keep inactive, already converted weights in host RAM."""

    def __init__(self, torch):
        self.torch = torch
        self.cache = {}
        self.host = {}
        self.active = None
        self.events = []

    def activate(self, snapshot: Path, *, quantized: bool) -> OccRuntime:
        key = (snapshot, quantized)
        if key == self.active:
            return self.cache[key]
        cuda = self.torch.cuda
        cuda.synchronize()
        cuda.reset_peak_memory_stats()
        start = perf_counter()
        if self.active is not None:
            cuda.empty_cache()
            model = self.cache[self.active]._model
            if sys.platform == "win32":
                if self.active not in self.host:
                    self.host[self.active] = _WeightCache(self.torch, model, snapshot.parent.parent)
                self.host[self.active].park(model)
            else:
                model.to("cpu")
            self.active = None
            cuda.synchronize()
            gc.collect()
            cuda.empty_cache()
        offload = perf_counter() - start
        cold = key not in self.cache
        if cold:
            self.cache[key], metrics = _load(self.torch, snapshot, quantized)
        else:
            self.cache[key]._model.to("cuda:0")
            cuda.synchronize()
            metrics = _measure(self.torch, start + offload)
        self.active = key
        self.events.append(dict(model="agent" if quantized else "rag", cold=cold,
                                offload_s=offload, load_s=metrics.seconds,
                                allocated_mib=cuda.memory_allocated() / MIB,
                                peak_allocated_mib=metrics.peak_allocated_mib,
                                peak_reserved_mib=metrics.peak_reserved_mib))
        return self.cache[key]

    def close(self):
        for runtime in self.cache.values():
            runtime.close()
        self.cache.clear()
        self.active = None
        gc.collect()
        self.torch.cuda.empty_cache()
        for weights in self.host.values():
            weights.close()
        self.host.clear()


@contextmanager
def occ_session():
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the local OCC runtime")
    if not _GPU_SESSION.acquire(blocking=False):
        raise RuntimeError("Close the current OCC session before opening another")
    try:
        session = OccSession(torch)
        try:
            yield session
        finally:
            session.close()
    finally:
        _GPU_SESSION.release()


@contextmanager
def local_occ(snapshot: Path, *, quantized: bool):
    with occ_session() as session:
        runtime = session.activate(snapshot, quantized=quantized)
        event = session.events[-1]
        yield runtime, InferenceMetrics(event["load_s"], event["peak_allocated_mib"], event["peak_reserved_mib"])
