"""Build the versioned BM25 and FAISS indexes from a local corpus and snapshot."""
import argparse
import json
from dataclasses import asdict
from pathlib import Path

from scripts.prepare_models import snapshot_path
from src.config import RetrievalSettings, Settings
from src.models.embedder import QwenEmbedder
from src.retrieval.artifacts import build_index, load_index, read_corpus


def main() -> None:
    defaults = Settings()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=defaults.data_dir / "papers.jsonl")
    parser.add_argument("--corpus-manifest", type=Path)
    parser.add_argument("--output-dir", type=Path, default=defaults.data_dir / "indices")
    parser.add_argument("--models-dir", type=Path, default=defaults.models_dir)
    parser.add_argument("--max-document-tokens", type=int, default=defaults.max_document_tokens)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--check-query", help="Load existing indexes and run a CPU query")
    parser.add_argument("--mode", choices=("sparse", "dense", "hybrid"), default="hybrid")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--sparse-candidates", type=int, default=defaults.retrieval.sparse_candidates)
    parser.add_argument("--dense-candidates", type=int, default=defaults.retrieval.dense_candidates)
    parser.add_argument("--rrf-k", type=int, default=defaults.retrieval.rrf_k)
    args = parser.parse_args()
    corpus = read_corpus(args.corpus, args.corpus_manifest or args.corpus.with_name("corpus.json"))
    snapshot = snapshot_path(args.models_dir, "embedder")
    if args.check_query is not None:
        embedder = QwenEmbedder(snapshot, device="cpu", max_tokens=args.max_document_tokens)
        settings = RetrievalSettings(args.sparse_candidates, args.dense_candidates, args.rrf_k)
        result = load_index(args.output_dir, corpus, embedder, settings).search(
            args.check_query, args.top_k, mode=args.mode,
        )
        print(json.dumps(asdict(result), ensure_ascii=True))
        return
    import torch

    torch.set_float32_matmul_precision("highest")
    embedder = QwenEmbedder(snapshot, device="cuda", max_tokens=args.max_document_tokens)
    manifest = build_index(args.output_dir, corpus, embedder.chunker, embedder, batch_size=args.batch_size)
    print(json.dumps({key: manifest[key] for key in ("index_version", "document_count", "dense_rows")}))


if __name__ == "__main__":
    main()
