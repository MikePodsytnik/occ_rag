"""Download pinned Hugging Face model snapshots for local inference."""

import argparse
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

MODELS = {
    "embedder": "Qwen/Qwen3-Embedding-0.6B",
    "agent": "occ-ai/OCC-4B",
    "rag": "occ-ai/OCC-RAG-2B",
}
PINS = Path(__file__).with_name("model_revisions.json")


def snapshot_path(root: Path, key: str) -> Path:
    pins = json.loads(PINS.read_text(encoding="utf-8"))
    revision = pins[MODELS[key]]
    if not re.fullmatch(r"[a-f0-9]{40}", revision):
        raise ValueError(f"Invalid revision for {MODELS[key]}")
    return root / key / revision


def prepare(root: Path, keys: list[str]) -> None:
    from huggingface_hub import snapshot_download

    def download(key: str) -> None:
        repo = MODELS[key]
        target = snapshot_path(root, key)
        revision = target.name
        snapshot_download(
            repo, revision=revision, local_dir=target, token=False, max_workers=4,
            allow_patterns=[
                "*.json", "*.jinja", "*.txt", "*.safetensors", "README.md", "LICENSE*",
            ],
            ignore_patterns=["onnx/*", "openvino/*"],
        )
        print(f"{key}: {repo}@{revision} -> {target}", flush=True)

    with ThreadPoolExecutor(max_workers=len(keys)) as executor:
        list(executor.map(download, keys))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("models"))
    parser.add_argument("--model", choices=MODELS, action="append")
    args = parser.parse_args()
    prepare(args.root, list(dict.fromkeys(args.model or MODELS)))

if __name__ == "__main__":
    main()
