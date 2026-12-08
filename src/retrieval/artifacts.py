"""Versioned local artifacts shared by sparse and dense retrieval."""
import hashlib
import json
from collections.abc import Callable
from dataclasses import asdict, dataclass
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import bm25s
import faiss
import numpy as np

from src.config import RetrievalSettings
from src.contracts import Chunk, CorpusIdentity, Paper
from src.models.embedder import Embedder
from src.retrieval.bm25_index import BM25_PARAMETERS, TOKENIZER_VERSION, SparseIndex, build_bm25
from src.retrieval.chunking import Chunker, TokenChunker, document_text
from src.retrieval.faiss_index import DenseIndex, build_faiss
from src.retrieval.hybrid import HybridIndex

FORMAT_VERSION = 1
PREPARATION = {
    "join": "title_blank_line_abstract", "overflow": "recursive_token_split",
    "separators": list(TokenChunker.separators), "overlap": 0,
    "keep_separator": "start", "strip_whitespace": False,
}


@dataclass(frozen=True)
class Corpus:
    identity: CorpusIdentity
    papers: tuple[Paper, ...]


def digest(contents: bytes) -> str:
    return hashlib.sha256(contents).hexdigest()


def json_bytes(value: object) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode()


def read_corpus(path: Path, manifest_path: Path) -> Corpus:
    payload = path.read_bytes()
    manifest = json.loads(manifest_path.read_bytes())
    actual = digest(payload)
    if actual != manifest["sha256"] or not manifest["version"]:
        raise ValueError("Corpus manifest does not match the JSONL")
    papers = []
    for line in payload.split(b"\n"):
        if line.strip():
            row = json.loads(line)
            row["authors"] = tuple(row["authors"])
            row["themes"] = tuple(row["themes"])
            papers.append(Paper(**row))
    ids = {paper.doc_id for paper in papers}
    if not papers or "" in ids or len(ids) != len(papers) or len(papers) != manifest["document_count"]:
        raise ValueError("Invalid corpus document count or identifiers")
    return Corpus(CorpusIdentity(manifest["version"], actual),
                  tuple(sorted(papers, key=lambda paper: paper.doc_id)))


def _file_hashes(directory: Path) -> dict[str, str]:
    files = sorted(path for path in directory.rglob("*") if path.is_file() and path.name != "manifest.json")
    hashes = {}
    for path in files:
        if path.is_symlink():
            raise ValueError("Unexpected symlink in index artifacts")
        with path.open("rb") as stream:
            hashes[path.relative_to(directory).as_posix()] = hashlib.file_digest(stream, "sha256").hexdigest()
    return hashes


def _compatibility(corpus: Corpus, embedder: Embedder) -> dict:
    return {
        "format": FORMAT_VERSION, "corpus": asdict(corpus.identity),
        "embedding": asdict(embedder.spec), "preparation": PREPARATION,
        "bm25": BM25_PARAMETERS | {"tokenizer": TOKENIZER_VERSION, "version": version("bm25s")},
        "faiss": {"type": "IndexFlatIP", "version": version("faiss-cpu")},
        "splitter_version": version("langchain-text-splitters"),
    }


def _check_mapping(corpus: Corpus, chunks: tuple[Chunk, ...]) -> None:
    position = 0
    for paper in corpus.papers:
        pieces = []
        while position < len(chunks) and chunks[position].doc_id == paper.doc_id:
            chunk = chunks[position]
            if ((chunk.chunk_id, chunk.title, chunk.url) !=
                    (f"{paper.doc_id}:{len(pieces)}", paper.title, paper.url) or not chunk.text):
                raise ValueError("Invalid fragment identity or metadata")
            pieces.append(chunk.text)
            position += 1
        if "".join(pieces) != document_text(paper):
            raise ValueError(f"Missing, reordered or incomplete fragments for {paper.doc_id}")
    if position != len(chunks):
        raise ValueError("Index contains fragments outside the corpus")


def build_index(
    root: Path, corpus: Corpus, chunker: Chunker, embedder: Embedder, *,
    batch_size: int = 8, progress: Callable[[str], None] = print,
) -> dict:
    if batch_size < 1:
        raise ValueError("Batch size must be positive")
    root.mkdir(parents=True, exist_ok=True)
    chunks = tuple(chunk for paper in corpus.papers for chunk in chunker.split(paper))
    _check_mapping(corpus, chunks)
    doc_ids = tuple(paper.doc_id for paper in corpus.papers)
    progress(f"Prepared {len(doc_ids)} documents and {len(chunks)} dense rows")
    with TemporaryDirectory(dir=root) as staging:
        directory = Path(staging) / "index"
        directory.mkdir()
        (directory / "doc_ids.json").write_bytes(json_bytes(doc_ids))
        (directory / "chunks.jsonl").write_bytes(b"".join(json_bytes(asdict(c)) for c in chunks))
        build_bm25([document_text(paper) for paper in corpus.papers]).save(
            directory / "sparse", show_progress=False,
        )
        progress("BM25 built")
        # Batch by similar lengths and scatter vectors back to canonical row order.
        order = sorted(range(len(chunks)), key=lambda row: len(chunks[row].text))
        matrix = np.empty((len(chunks), embedder.spec.dimension), dtype=np.float32)
        for start in range(0, len(order), batch_size):
            rows = order[start:start + batch_size]
            vectors = embedder.encode_documents([chunks[row].text for row in rows])
            if vectors.dtype != np.float32 or vectors.shape != (len(rows), embedder.spec.dimension):
                raise ValueError("Embedding batch has an unexpected shape or dtype")
            matrix[rows] = vectors
            if (start // batch_size) % 25 == 0 or start + len(rows) == len(order):
                progress(f"Dense rows: {start + len(rows)}/{len(order)}")
        faiss.write_index(build_faiss(matrix), str(directory / "dense.faiss"))
        manifest = _compatibility(corpus, embedder) | {
            "document_count": len(doc_ids), "dense_rows": len(chunks), "files": _file_hashes(directory),
        }
        index_version = "hybrid-v1-" + digest(json_bytes(manifest))
        manifest["index_version"] = index_version
        (directory / "manifest.json").write_bytes(json_bytes(manifest))
        _load(directory, corpus, embedder, RetrievalSettings(), expected_version=index_version)
        destination = root / index_version
        if destination.exists():
            _load(destination, corpus, embedder, RetrievalSettings(), expected_version=index_version)
        else:
            directory.rename(destination)
        pointer = Path(staging) / "current.json"
        pointer.write_bytes(json_bytes({"index_version": index_version}))
        pointer.replace(root / "current.json")
    return manifest


def _load(
    directory: Path, corpus: Corpus, embedder: Embedder, settings: RetrievalSettings, *,
    expected_version: str,
) -> HybridIndex:
    manifest = json.loads((directory / "manifest.json").read_bytes())
    index_version = manifest.pop("index_version")
    if index_version != expected_version or index_version != "hybrid-v1-" + digest(json_bytes(manifest)):
        raise ValueError("Index version does not match the manifest")
    for key, expected in _compatibility(corpus, embedder).items():
        if manifest.get(key) != expected:
            raise ValueError(f"Incompatible index manifest field: {key}")
    if manifest["files"] != _file_hashes(directory):
        raise ValueError("Index file hashes do not match the manifest")
    doc_ids = tuple(json.loads((directory / "doc_ids.json").read_bytes()))
    if doc_ids != tuple(paper.doc_id for paper in corpus.papers) or len(doc_ids) != manifest["document_count"]:
        raise ValueError("Sparse row identifiers do not match the corpus")
    chunks = tuple(Chunk(**json.loads(line)) for line in (directory / "chunks.jsonl").read_bytes().split(b"\n") if line)
    _check_mapping(corpus, chunks)
    dense = faiss.read_index(str(directory / "dense.faiss"))
    if (not isinstance(dense, faiss.IndexFlatIP) or dense.ntotal != len(chunks)
            or dense.ntotal != manifest["dense_rows"] or dense.d != embedder.spec.dimension):
        raise ValueError("Incompatible FAISS dimensions or row count")
    sparse = bm25s.BM25.load(directory / "sparse", load_corpus=False)
    if sparse.scores["num_docs"] != len(doc_ids):
        raise ValueError("Incompatible BM25 row count")
    return HybridIndex(
        corpus=corpus.identity, index_version=index_version, dense=DenseIndex(dense, chunks),
        sparse=SparseIndex(sparse, doc_ids), embedder=embedder, settings=settings,
    )


def load_index(
    root: Path, corpus: Corpus, embedder: Embedder, settings: RetrievalSettings = RetrievalSettings(),
) -> HybridIndex:
    index_version = json.loads((root / "current.json").read_bytes())["index_version"]
    suffix = index_version.removeprefix("hybrid-v1-")
    if len(suffix) != 64 or index_version == suffix or any(c not in "0123456789abcdef" for c in suffix):
        raise ValueError("Invalid current index version")
    return _load(root / index_version, corpus, embedder, settings, expected_version=index_version)
