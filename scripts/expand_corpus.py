"""Build a versioned IR corpus from cached OpenAlex and arXiv responses."""

import argparse
import hashlib
import json
import os
import re
import sys
import time
import xml.etree.ElementTree as ET
from collections import Counter
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from scripts.collect_corpus import (
    deduplicate, encode, identity_keys, match_key, normalize_paper,
)
from scripts.corpus_topics import BASE_PERIODS, OPENALEX, SUPPLEMENT, TOPICS

AS_OF = "2026-12-06"
ARXIV = "https://export.arxiv.org/api/query"
ALEX = "https://api.openalex.org/works"
NS = {"a": "http://www.w3.org/2005/Atom", "x": "http://arxiv.org/schemas/atom"}
PATTERNS = {
    topic: re.compile(r"(?<!\w)(?:" + "|".join(re.escape(term) for term in terms) + r")(?!\w)")
    for topic, (_, terms) in TOPICS.items()
}
GENERAL_IR = re.compile(r"\b(?:information retrieval|information seeking|document retrieval|search system|retrieval model)s?\b")
IR_PRIMARY_SIGNAL = re.compile(r"\b(?:retrieval|ranking|ranker|search|recommender|recommendation)\b")
WITHDRAWN = re.compile(r"^(?:\[?withdrawn\]?\b|this (?:paper|article|submission) (?:has been|is) withdrawn\b)")


def themes_for(title: str, abstract: str) -> set[str]:
    text = match_key(f"{title} {abstract}").replace("–", "-").replace("—", "-")
    matched = {theme for theme, pattern in PATTERNS.items() if pattern.search(text)}
    web_text = re.sub(r"\bweb search quer(?:y|ies)\b", "", text)
    if "web" in matched and not PATTERNS["web"].search(web_text):
        matched.remove("web")
    return matched


def reconstruct_abstract(index: dict | None) -> str:
    words = sorted((position, word) for word, positions in (index or {}).items() for position in positions)
    if any(position != i for i, (position, _) in enumerate(words)):
        return ""
    return " ".join(word for _, word in words)


def arxiv_records(payload: bytes) -> list[dict]:
    rows = []
    for entry in ET.fromstring(payload).findall("a:entry", NS):
        def field(name: str) -> str:
            return entry.findtext(name, default="", namespaces=NS).strip()

        url = field("a:id")
        if not url.startswith(("http://arxiv.org/abs/", "https://arxiv.org/abs/")):
            raise ValueError("arXiv API returned a non-publication entry")
        identifier = re.sub(r"v\d+$", "", url.split("/abs/", 1)[1])
        primary = entry.find("x:primary_category", NS)
        rows.append({
            "doc_id": f"arxiv:{identifier}",
            "arxiv_id": identifier,
            "doi": field("x:doi") or None,
            "url": f"https://arxiv.org/abs/{identifier}",
            "title": field("a:title"),
            "abstract": field("a:summary"),
            "year": int(field("a:published")[:4]),
            "published": field("a:published")[:10],
            "primary_category": primary.get("term") if primary is not None else None,
            "authors": [node.text for node in entry.findall("a:author/a:name", NS) if node.text],
            "source": "arxiv",
        })
    return rows


def alex_records(payload: bytes) -> list[dict]:
    rows = []
    for work in json.loads(payload)["results"]:
        authors = [author["author"].get("display_name") for author in work.get("authorships", [])]
        locations = work.get("locations") or []
        arxiv_url = next(
            (loc["landing_page_url"] for loc in locations
             if (loc.get("landing_page_url") or "").startswith(("https://arxiv.org/abs/", "http://arxiv.org/abs/"))),
            None,
        )
        rows.append({
            "doc_id": work["id"].rsplit("/", 1)[-1],
            "title": work.get("display_name") or "",
            "abstract": reconstruct_abstract(work.get("abstract_inverted_index")),
            "year": work.get("publication_year"),
            "doi": work.get("doi"),
            "url": arxiv_url or work.get("doi") or work["id"],
            "authors": [name for name in authors if name],
            "source": "openalex",
        })
    return rows


class CachedAPI:
    def __init__(self, path: Path, cache_only: bool):
        self.path = path
        self.cache_only = cache_only
        self.last_arxiv = 0.0
        self.pages = []
        self.path.mkdir(parents=True, exist_ok=True)

    def fetch(self, endpoint: str, params: dict, parse, label: str) -> list[dict]:
        url = endpoint + "?" + urlencode(params)
        key = hashlib.sha256(url.encode()).hexdigest()
        destination = self.path / key
        if destination.exists():
            payload = destination.read_bytes()
            rows = parse(payload)
        else:
            if self.cache_only:
                raise OSError("response missing from cache")
            headers = {"User-Agent": "OCC-Research-Assistant/1.0 (github.com/MikePodsytnik/occ_rag)"}
            if endpoint == ALEX and (token := os.getenv("OPENALEX_API_KEY")):
                headers["Authorization"] = "Bearer " + token
            for attempt in range(3):
                if endpoint == ARXIV:
                    time.sleep(max(0, self.last_arxiv + 3.1 - time.monotonic()))
                    self.last_arxiv = time.monotonic()
                try:
                    with urlopen(Request(url, headers=headers), timeout=42) as response:
                        payload = response.read()
                    rows = parse(payload)
                    break
                except HTTPError as exc:
                    if attempt == 2 or exc.code in {400, 401, 403, 404}:
                        raise OSError(f"HTTP {exc.code}") from None
                    retry = exc.headers.get("Retry-After", "")
                    # Daily-budget limits need a later run, not repeated traffic.
                    if exc.code == 429 and (not retry.isdecimal() or int(retry) > 60):
                        raise OSError("HTTP 429 quota or rate limit") from None
                    time.sleep(int(retry) if retry.isdecimal() else 3 * (attempt + 1))
                except (URLError, TimeoutError, ValueError, ET.ParseError) as exc:
                    if attempt == 2:
                        raise OSError(f"{type(exc).__name__} reading {label}") from None
                    time.sleep(3 * (attempt + 1))
            destination.write_bytes(payload)
        self.pages.append({
            "label": label, "endpoint": endpoint, "params": params, "cache_key": key,
            "sha256": hashlib.sha256(payload).hexdigest(), "records": len(rows),
        })
        return rows


def arxiv_params(query: str, start: int, size: int, order: str = "descending") -> dict:
    return {"search_query": query, "start": start, "max_results": size,
            "sortBy": "submittedDate", "sortOrder": order}


def query_plan(pilot: bool, page_size: int, supplement: bool):
    for label, (search, first, last) in OPENALEX.items():
        yield label, ALEX, [{
            "search.title_and_abstract": search, "per_page": 12 if pilot else 100,
            "filter": f"has_abstract:true,from_publication_date:{first}-01-01,to_publication_date:{last}-12-31",
            "sort": "cited_by_count:desc",
            "select": "id,doi,display_name,publication_year,authorships,abstract_inverted_index,locations",
        }], alex_records

    periods = ((2024, 2024, 20),) if pilot else BASE_PERIODS
    for first, last, limit in periods:
        end = AS_OF.replace("-", "") if last == int(AS_OF[:4]) else f"{last}1231"
        expression = f"cat:cs.IR AND submittedDate:[{first}01010000 TO {end}2359]"
        yield f"cs_ir_{first}_{last}", ARXIV, [
            arxiv_params(expression, start, min(page_size, limit - start))
            for start in range(0, limit, page_size)
        ], arxiv_records

    for theme, (phrase, _) in TOPICS.items():
        # Restrict the broadest topic searches to categories connected to retrieval.
        expression = f'(ti:"{phrase}" OR abs:"{phrase}") AND (cat:cs.IR OR cat:cs.CL OR cat:cs.AI OR cat:cs.CV)'
        order = "ascending" if theme in {"classic", "evaluation", "web"} else "descending"
        yield theme, ARXIV, [arxiv_params(expression, 0, 10 if pilot else page_size, order)], arxiv_records

    if supplement and not pilot:
        yield "anchor_hnsw", ARXIV, [{"id_list": "1603.09320", "max_results": 1}], arxiv_records
        for theme, phrases in SUPPLEMENT.items():
            for phrase in phrases:
                expression = f'(ti:"{phrase}" OR abs:"{phrase}") AND (cat:cs.IR OR cat:cs.CL OR cat:cs.AI)'
                yield f"supplement_{theme}_{phrase}", ARXIV, [
                    arxiv_params(expression, 0, min(page_size, 160), "ascending"),
                ], arxiv_records


def prepare_records(rows: list[dict], stats: Counter) -> list:
    accepted = []
    for row in rows:
        source = row["source"]
        stats[f"{source}:received"] += 1
        try:
            paper = normalize_paper(row)
        except ValueError:
            stats[f"{source}:invalid"] += 1
            continue
        if paper is None:
            stats[f"{source}:empty_abstract"] += 1
            continue
        if WITHDRAWN.search(match_key(paper.title)) or WITHDRAWN.search(match_key(paper.abstract)):
            stats[f"{source}:withdrawn"] += 1
            continue
        themes = set(paper.themes) | themes_for(paper.title, paper.abstract)
        text = match_key(f"{paper.title} {paper.abstract}")
        if not themes and (
            GENERAL_IR.search(text) or
            (row.get("primary_category") == "cs.IR" and IR_PRIMARY_SIGNAL.search(text))
        ):
            themes.add("general_ir")
        if not themes:
            stats[f"{source}:outside_vocabulary"] += 1
            continue
        if paper.year > int(AS_OF[:4]) or row.get("published", "") > AS_OF:
            stats[f"{source}:future_year"] += 1
            continue
        accepted.append(replace(paper, themes=tuple(sorted(themes))))
        stats[f"{source}:accepted"] += 1
    return accepted


def duplicate_counts(papers: list) -> dict:
    counts = dict.fromkeys(("doc_id", "title", "doi", "arxiv"), 0)
    for (kind, _), n in Counter(key for paper in papers for key in identity_keys(paper)).items():
        counts[kind] += n - 1
    return counts


def counts_and_audit(papers: list) -> dict:
    words = sorted(len(paper.abstract.split()) for paper in papers)
    return {
        "by_year": dict(sorted(Counter(paper.year for paper in papers).items())),
        "by_theme": dict(sorted(Counter(theme for paper in papers for theme in paper.themes).items())),
        "by_source": dict(sorted(Counter(paper.source for paper in papers).items())),
        "abstract_words": {
            label: words[round((len(words) - 1) * fraction)]
            for label, fraction in {"min": 0, "p25": .25, "median": .5, "p75": .75, "p95": .95, "max": 1}.items()
        } if words else {},
        "missing": {
            field: sum(not getattr(paper, field) for paper in papers)
            for field in ("abstract", "authors", "title", "year", "themes", "url", "doi", "arxiv_id")
        },
        "duplicate_keys": duplicate_counts(papers),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=Path("data/t03/cache"))
    parser.add_argument("--page-size", type=int, default=300)
    parser.add_argument("--min-documents", type=int, help="Defaults to 5000 for a full build")
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--cache-only", action="store_true")
    parser.add_argument("--supplement", action="store_true")
    args = parser.parse_args()
    if not 20 <= args.page_size <= 500:
        parser.error("--page-size must be in 20..500")
    minimum = args.min_documents if args.min_documents is not None else (1 if args.pilot else 5000)
    if minimum < 1:
        parser.error("--min-documents must be positive")
    files = ("papers.jsonl", "corpus.json", "audit.json")
    if args.seed.resolve() in {(args.output_dir / file).resolve() for file in files}:
        parser.error("keep the seed separate from the expanded corpus")
    seed = args.seed.read_bytes()
    rows = [json.loads(line) for line in seed.decode("utf-8-sig").split("\n") if line.strip()]
    for row in rows:
        row.setdefault("source", "occ_rag_seed")
    stats = Counter()
    papers = prepare_records(rows, stats)
    api = CachedAPI(args.cache, args.cache_only)
    errors = []
    for label, endpoint, requests, parse in query_plan(args.pilot, args.page_size, args.supplement):
        before = len(papers)
        for params in requests:
            try:
                batch = api.fetch(endpoint, params, parse, label)
            except OSError as exc:
                errors.append({"label": label, "params": params, "error": str(exc)})
                print(f"{label}: {exc}", file=sys.stderr, flush=True)
                continue
            papers.extend(prepare_records(batch, stats))
            size = params.get("max_results")
            if size is not None and len(batch) < size:
                break
        print(f"{label}: accepted {len(papers) - before}", flush=True)
    merged = deduplicate(papers)
    if len(merged) < minimum:
        parser.exit(1, f"Only {len(merged)} unique records; need {minimum}. Output was not replaced.\n")
    payload = "".join(encode(asdict(paper)) + "\n" for paper in merged).encode("utf-8")
    digest = hashlib.sha256(payload).hexdigest()
    audit = counts_and_audit(merged)
    audit["sha256"] = digest
    audit["candidate_duplicate_keys"] = duplicate_counts(papers)
    manifest = {
        "version": f"ir-v1-{digest}",
        "collected_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sha256": digest, "document_count": len(merged), "themes": list(audit["by_theme"]),
        "counts": dict(sorted(stats.items())) | {"duplicates_merged": len(papers) - len(merged)},
        "parameters": {
            "seed_sha256": hashlib.sha256(seed).hexdigest(), "as_of": AS_OF,
            "pilot": args.pilot, "page_size": args.page_size, "supplement": args.supplement,
            "pages": api.pages, "errors": errors,
        },
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output_dir) as temporary:
        staging = Path(temporary)
        (staging / files[0]).write_bytes(payload)
        for file, value in ((files[1], manifest), (files[2], audit)):
            (staging / file).write_bytes((encode(value) + "\n").encode("utf-8"))
        for file in files:
            (staging / file).replace(args.output_dir / file)
    print(encode({"document_count": len(merged), "sha256": digest, "themes": audit["by_theme"],
                  "duplicates_merged": len(papers) - len(merged), "failed_requests": len(errors)}))


if __name__ == "__main__":
    main()
