"""Build a read-only runtime SQLite snapshot from the verified corpus."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from src.config import Settings
from src.retrieval.artifacts import read_corpus
from src.tools.sql_search import build_sqlite


def main() -> None:
    data = Settings().data_dir
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=data / "papers.jsonl")
    parser.add_argument("--corpus-manifest", type=Path)
    parser.add_argument("--output", type=Path, default=data / "papers.sqlite")
    args = parser.parse_args()
    manifest_path = args.corpus_manifest or args.corpus.with_name("corpus.json")
    if args.output.resolve() in {args.corpus.resolve(), manifest_path.resolve()}:
        parser.error("SQLite output must be separate from the corpus and manifest")
    corpus = read_corpus(args.corpus, manifest_path)
    build_sqlite(args.output, corpus.identity, corpus.papers)
    print(json.dumps({"corpus": asdict(corpus.identity), "documents": len(corpus.papers)}))


if __name__ == "__main__":
    main()
