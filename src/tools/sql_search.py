import json
import sqlite3
from collections.abc import Iterator, Sequence
from contextlib import closing, contextmanager
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Protocol

from src.contracts import (
    CorpusIdentity, Filters, GetStatistics, MetadataResult, Paper, SearchMetadata, StatisticsResult,
)
from src.tools.schemas import FiltersSchema, MetadataArguments, StatisticsArguments, author_key


class SqlSearch(Protocol):
    @property
    def corpus(self) -> CorpusIdentity: ...

    @property
    def themes(self) -> frozenset[str]: ...

    def search_metadata(self, request: SearchMetadata) -> MetadataResult: ...

    def get_statistics(self, request: GetStatistics) -> StatisticsResult: ...

    def matching_doc_ids(self, filters: Filters) -> frozenset[str]:
        """Internal operation without the public metadata limit."""
        ...


_SCHEMA_VERSION = 1
_SCHEMA = """
CREATE TABLE corpus_meta (
    singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
    version TEXT NOT NULL, sha256 TEXT NOT NULL, document_count INTEGER NOT NULL
);
CREATE TABLE papers (
    doc_id TEXT PRIMARY KEY NOT NULL, title TEXT NOT NULL, abstract TEXT NOT NULL,
    year INTEGER NOT NULL CHECK (year BETWEEN 1 AND 9999),
    url TEXT NOT NULL, source TEXT NOT NULL, doi TEXT, arxiv_id TEXT
);
CREATE TABLE authors (
    doc_id TEXT NOT NULL REFERENCES papers(doc_id), ordinal INTEGER NOT NULL,
    name TEXT NOT NULL, name_key TEXT NOT NULL,
    PRIMARY KEY (doc_id, ordinal)
);
CREATE TABLE themes (
    doc_id TEXT NOT NULL REFERENCES papers(doc_id), ordinal INTEGER NOT NULL,
    theme TEXT NOT NULL,
    PRIMARY KEY (doc_id, ordinal), UNIQUE (doc_id, theme)
);
CREATE INDEX papers_year ON papers (year DESC, doc_id);
CREATE INDEX authors_key ON authors (name_key, doc_id);
CREATE INDEX themes_key ON themes (theme, doc_id);
"""

_FILTER = """
WHERE (:year_from IS NULL OR p.year >= :year_from)
  AND (:year_to IS NULL OR p.year <= :year_to)
  AND (:author IS NULL OR EXISTS (
      SELECT 1 FROM authors a WHERE a.doc_id = p.doc_id AND a.name_key = :author
  ))
  AND (:theme IS NULL OR EXISTS (
      SELECT 1 FROM themes t WHERE t.doc_id = p.doc_id AND t.theme = :theme
  ))
"""
_IDS_QUERY = "SELECT p.doc_id FROM papers p " + _FILTER
_METADATA_QUERY = """
SELECT p.*,
  (SELECT json_group_array(name) FROM
    (SELECT name FROM authors WHERE doc_id = p.doc_id ORDER BY ordinal)) AS authors,
  (SELECT json_group_array(theme) FROM
    (SELECT theme FROM themes WHERE doc_id = p.doc_id ORDER BY ordinal)) AS themes
FROM papers p
""" + _FILTER + " ORDER BY p.year DESC, p.doc_id ASC LIMIT :limit"
_STATISTICS_QUERIES = {
    "year": """
        SELECT p.year AS label, count(*) AS total FROM papers p
    """ + _FILTER + " GROUP BY p.year ORDER BY p.year",
    "theme": """
        SELECT t.theme AS label, count(DISTINCT p.doc_id) AS total
        FROM papers p JOIN themes t ON t.doc_id = p.doc_id
    """ + _FILTER + " GROUP BY t.theme ORDER BY t.theme",
}


def build_sqlite(path: Path, corpus: CorpusIdentity, papers: Sequence[Paper]) -> None:
    """Build and check a standalone snapshot before replacing the active file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as staging:
        candidate = Path(staging) / path.name
        with closing(sqlite3.connect(candidate)) as db:
            db.execute("PRAGMA foreign_keys = ON")
            db.executescript(_SCHEMA)
            db.execute(f"PRAGMA user_version = {_SCHEMA_VERSION}")
            with db:
                db.execute("INSERT INTO corpus_meta VALUES (1, ?, ?, ?)",
                           (corpus.version, corpus.sha256, len(papers)))
                db.executemany("INSERT INTO papers VALUES (?, ?, ?, ?, ?, ?, ?, ?)", (
                    (p.doc_id, p.title, p.abstract, p.year, p.url, p.source, p.doi, p.arxiv_id)
                    for p in papers
                ))
                db.executemany("INSERT INTO authors VALUES (?, ?, ?, ?)", (
                    (p.doc_id, i, name, author_key(name))
                    for p in papers for i, name in enumerate(p.authors)
                ))
                db.executemany("INSERT INTO themes VALUES (?, ?, ?)", (
                    (p.doc_id, i, theme)
                    for p in papers for i, theme in enumerate(dict.fromkeys(p.themes))
                ))
            if db.execute("PRAGMA quick_check").fetchall() != [("ok",)]:
                raise ValueError("SQLite integrity check failed")
        candidate.replace(path)


class SQLiteSearch:
    """Read-only implementation of the metadata tool contract."""

    def __init__(self, path: Path, *, expected_corpus: CorpusIdentity | None = None) -> None:
        self._uri = path.resolve().as_uri() + "?mode=ro"
        with self._connect() as db:
            identity, count = self._metadata(db)
            if db.execute("SELECT count(*) FROM papers").fetchone()[0] != count:
                raise ValueError("SQLite document count does not match its manifest")
            self._themes = frozenset(row[0] for row in db.execute("SELECT DISTINCT theme FROM themes"))
        if expected_corpus is not None and identity != expected_corpus:
            raise ValueError("SQLite corpus identity does not match the expected corpus")
        self._corpus = identity

    @property
    def corpus(self) -> CorpusIdentity:
        return self._corpus

    @property
    def themes(self) -> frozenset[str]:
        return self._themes

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        with closing(sqlite3.connect(self._uri, uri=True)) as db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA query_only = ON")
            db.execute("PRAGMA trusted_schema = OFF")
            db.execute("BEGIN")
            yield db

    @staticmethod
    def _metadata(db: sqlite3.Connection) -> tuple[CorpusIdentity, int]:
        if db.execute("PRAGMA user_version").fetchone()[0] != _SCHEMA_VERSION:
            raise ValueError("Unsupported SQLite schema version")
        row = db.execute("SELECT version, sha256, document_count FROM corpus_meta WHERE singleton = 1").fetchone()
        if row is None:
            raise ValueError("SQLite corpus identity is missing")
        return CorpusIdentity(row["version"], row["sha256"]), row["document_count"]

    @contextmanager
    def _read(self) -> Iterator[sqlite3.Connection]:
        with self._connect() as db:
            identity, _ = self._metadata(db)
            if identity != self.corpus:
                raise ValueError("SQLite corpus identity changed; reopen the store")
            yield db

    @staticmethod
    def _bindings(db: sqlite3.Connection, filters: FiltersSchema) -> dict:
        params = filters.model_dump()
        if filters.theme is not None and db.execute(
            "SELECT 1 FROM themes WHERE theme = ? LIMIT 1", (filters.theme,),
        ).fetchone() is None:
            raise ValueError("Unknown corpus theme")
        return params

    def search_metadata(self, request: SearchMetadata) -> MetadataResult:
        args = MetadataArguments.model_validate({"filters": asdict(request.filters), "limit": request.limit})
        with self._read() as db:
            params = self._bindings(db, args.filters) | {"limit": args.limit}
            papers = []
            for record in db.execute(_METADATA_QUERY, params):
                row = dict(record)
                row["authors"] = tuple(json.loads(row["authors"]))
                row["themes"] = tuple(json.loads(row["themes"]))
                papers.append(Paper(**row))
        return MetadataResult(request, self.corpus, tuple(papers))

    def get_statistics(self, request: GetStatistics) -> StatisticsResult:
        args = StatisticsArguments.model_validate({"filters": asdict(request.filters), "group_by": request.group_by})
        with self._read() as db:
            counts = {str(row["label"]): row["total"] for row in
                      db.execute(_STATISTICS_QUERIES[args.group_by], self._bindings(db, args.filters))}
        return StatisticsResult(request, self.corpus, counts)

    def matching_doc_ids(self, filters: Filters) -> frozenset[str]:
        args = FiltersSchema.model_validate(asdict(filters))
        with self._read() as db:
            return frozenset(row[0] for row in db.execute(_IDS_QUERY, self._bindings(db, args)))
