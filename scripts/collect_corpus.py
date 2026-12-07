"""Import the OCC seed corpus from a local JSONL file."""

import argparse
import hashlib
import json
import re
import unicodedata
from collections.abc import Iterable
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import unquote, urlsplit

from src.contracts import Paper

SEED_SOURCE = "occ_rag_seed"
DOI_PATTERN = re.compile(r"10\.\d{4,9}/[^\s]+")
ARXIV_PATTERN = re.compile(r"(\d{4}\.\d{4,5}|[a-z][a-z.-]*/\d{7})(?:v\d+)?")


def clean_text(value: object, field: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{field} must be a string")
    return " ".join(unicodedata.normalize("NFC", value).split())


def match_key(text: str) -> str:
    return unicodedata.normalize("NFKC", text).casefold()


def title_key(title: str) -> str:
    return " ".join(re.sub(r"[^\w]+|_", " ", match_key(title)).split())


def string_list(value: object, field: str) -> Iterable[str]:
    if not isinstance(value, list):
        raise ValueError(f"{field} must be an array")
    return (clean_text(item, field) for item in value)


def normalize_doi(value: str) -> str | None:
    value = unquote(value).strip().lower()
    value = re.sub(r"^(?:doi:\s*|https?://(?:dx\.)?doi\.org/)", "", value)
    if not value:
        return None
    if not DOI_PATTERN.fullmatch(value):
        raise ValueError("invalid DOI")
    return value


def normalize_arxiv(value: str) -> str | None:
    value = unquote(value).strip().lower()
    value = re.sub(r"^(?:arxiv:\s*|https?://(?:www\.)?arxiv\.org/(?:abs|pdf)/)", "", value)
    value = value.removesuffix(".pdf")
    if not value:
        return None
    match = ARXIV_PATTERN.fullmatch(value)
    if match is None:
        raise ValueError("invalid arXiv identifier")
    return match[1]


def normalize_paper(row: dict) -> Paper | None:
    raw_abstract = row.get("abstract")
    abstract = clean_text(raw_abstract if raw_abstract is not None else "", "abstract")
    if not abstract:
        return None
    title = clean_text(row.get("title"), "title")
    if not title_key(title):
        raise ValueError("empty title")
    year = row.get("year")
    if type(year) is not int or not 1 <= year <= 9999:
        raise ValueError("invalid year")

    url = clean_text(row.get("url"), "url")
    link = urlsplit(url)
    if (
        link.scheme not in {"http", "https"} or not link.hostname
        or link.username is not None or any(char.isspace() for char in url)
    ):
        raise ValueError("invalid publication URL")
    link.port  # Validate the port, if specified.
    doi = row.get("doi")
    if doi is None and link.hostname in {"doi.org", "dx.doi.org"}:
        doi = link.path.lstrip("/")
    arxiv = row.get("arxiv_id")
    if arxiv is None and link.hostname in {"arxiv.org", "www.arxiv.org"}:
        path = link.path.split("/", 2)
        if len(path) == 3 and path[1] in {"abs", "pdf"}:
            arxiv = path[2]
    authors = {}
    for author in string_list(row.get("authors"), "authors"):
        if author:
            authors.setdefault(match_key(author), author)
    themes = list(string_list(row.get("themes", []), "themes"))
    if row.get("theme") is not None:
        themes.append(clean_text(row["theme"], "theme"))
    source = clean_text(row.get("source", SEED_SOURCE), "source")
    if not source:
        raise ValueError("empty source")
    raw_doc_id = row.get("doc_id")
    return Paper(
        doc_id=clean_text(raw_doc_id if raw_doc_id is not None else "", "doc_id"),
        title=title,
        abstract=abstract,
        authors=tuple(authors.values()),
        year=year,
        themes=tuple(sorted({match_key(theme) for theme in themes if theme})),
        url=url,
        source=source,
        doi=normalize_doi(clean_text(doi, "doi")) if doi is not None else None,
        arxiv_id=normalize_arxiv(clean_text(arxiv, "arxiv_id")) if arxiv is not None else None,
    )


def identity_keys(paper: Paper) -> list[tuple[str, str]]:
    return [(kind, value) for kind, value in (
        ("doi", paper.doi), ("arxiv", paper.arxiv_id),
        ("title", title_key(paper.title)), ("doc_id", paper.doc_id),
    ) if value]


def encode(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def merge_papers(papers: list[Paper]) -> Paper:
    ranked = sorted(papers, key=lambda paper: (-len(paper.abstract), encode(asdict(paper))))
    best = ranked[0]
    doi = min((paper.doi for paper in papers if paper.doi), default=None)
    arxiv_id = min((paper.arxiv_id for paper in papers if paper.arxiv_id), default=None)
    doc_id = min((paper.doc_id for paper in papers if paper.doc_id), default="")
    if not doc_id:
        key = ("doi", doi) if doi else ("arxiv", arxiv_id) if arxiv_id else ("title", title_key(best.title))
        doc_id = "occ:" + hashlib.sha256(encode(key).encode("utf-8")).hexdigest()
    return replace(
        best, doc_id=doc_id, doi=doi, arxiv_id=arxiv_id,
        authors=next((paper.authors for paper in ranked if paper.authors), ()),
        themes=tuple(sorted({theme for paper in papers for theme in paper.themes})),
    )


def deduplicate(papers: list[Paper]) -> list[Paper]:
    parents = list(range(len(papers)))
    seen = {}

    def root(index: int) -> int:
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    for index, paper in enumerate(papers):
        for key in identity_keys(paper):
            previous = seen.setdefault(key, index)
            parents[root(index)] = root(previous)
    groups: dict[int, list[Paper]] = {}
    for index, paper in enumerate(papers):
        groups.setdefault(root(index), []).append(paper)
    merged = sorted((merge_papers(group) for group in groups.values()), key=lambda paper: paper.doc_id)
    if len({paper.doc_id for paper in merged}) != len(merged):
        raise ValueError("generated doc_id conflicts with a source identifier")
    return merged


def import_corpus(input_path: Path, output_dir: Path) -> dict:
    output_paths = [output_dir / name for name in ("papers.jsonl", "corpus.json")]
    if input_path.resolve() in {path.resolve() for path in output_paths}:
        raise ValueError("input must be separate from the output files")
    source = input_path.read_bytes()
    papers = []
    skipped = 0
    for number, line in enumerate(source.decode("utf-8-sig").split("\n"), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError("expected a paper object")
            paper = normalize_paper(row)
        except ValueError as exc:
            raise ValueError(f"line {number}: {exc}") from exc
        if paper is None:
            skipped += 1
        else:
            papers.append(paper)

    merged = deduplicate(papers)
    payload = "".join(encode(asdict(paper)) + "\n" for paper in merged).encode("utf-8")
    digest = hashlib.sha256(payload).hexdigest()
    manifest = {
        "version": f"seed-v1-{digest}",
        "collected_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "parameters": {
            "adapter": "occ_rag_seed_v1",
            "input_sha256": hashlib.sha256(source).hexdigest(),
        },
        "document_count": len(merged),
        "themes": sorted({theme for paper in merged for theme in paper.themes}),
        "sha256": digest,
        "counts": {
            "input": len(papers) + skipped,
            "empty_abstract": skipped,
            "duplicates": len(papers) - len(merged),
        },
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir) as temporary:
        staging = Path(temporary)
        (staging / "papers.jsonl").write_bytes(payload)
        (staging / "corpus.json").write_bytes((encode(manifest) + "\n").encode("utf-8"))
        for path in output_paths:
            (staging / path.name).replace(path)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Local seed JSONL")
    parser.add_argument("--output-dir", type=Path, default=Path("data"))
    args = parser.parse_args()
    try:
        manifest = import_corpus(args.input, args.output_dir)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    print(encode(manifest))


if __name__ == "__main__":
    main()
