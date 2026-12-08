"""Локальный поиск по научным публикациям."""

import argparse
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
from uuid import uuid4


def run_questions(questions, assistant, versions, events, *, trace, metrics, startup_ms):
    failed = False
    for question in questions:
        offset = len(events)
        response = assistant.run(question, request_id=uuid4().hex)
        record = asdict(response)
        for key in ("answer", "sources", "structured"):
            record.pop(key)
        record.update(versions, startup_ms=startup_ms, model_events=events[offset:])
        startup_ms = 0
        if metrics:
            with metrics.open("a", encoding="utf-8") as file:
                file.write(json.dumps(record, ensure_ascii=False) + "\n")
        if not trace:
            record.pop("trace")
            record.pop("model_events")
        record.update(answer=response.answer, sources=[asdict(source) for source in response.sources])
        print(json.dumps(record, ensure_ascii=False), flush=True)
        failed |= response.error is not None
    return int(failed)


def main(argv=None, *, factory=None):
    started = perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--question", required=True, action="append", help="Повторите для нескольких вопросов.")
    parser.add_argument("--trace", action="store_true", help="Показать шаги и замеры CUDA.")
    parser.add_argument("--metrics", type=Path, help="Дописывать метрики без текстов в JSONL.")
    parser.add_argument("--offline", action="store_true", help="Локальный режим включён всегда.")
    args = parser.parse_args(argv)
    try:
        if factory is None:
            os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_PROGRESS_BARS="1",
                              LANGSMITH_TRACING="false", LANGCHAIN_TRACING_V2="false")
            if sys.platform == "win32":
                os.environ["HF_DEACTIVATE_ASYNC_LOAD"] = "1"
            import faiss  # Load its DLLs before torch on Windows.
            from src.agent.local import local_assistant
            factory = local_assistant
        with factory() as (assistant, versions, events):
            return run_questions(args.question, assistant, versions, events, trace=args.trace,
                                 metrics=args.metrics, startup_ms=(perf_counter() - started) * 1000)
    except Exception:
        print(json.dumps({"status": "TOOL_ERROR", "error": "local_execution_failed"}), file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
