import sqlite3
import tempfile
import unittest
from pathlib import Path

from pydantic import ValidationError

from src.contracts import CorpusIdentity, Filters, GetStatistics, Paper, SearchMetadata
from src.tools.sql_search import SQLiteSearch, build_sqlite


class SQLiteSearchTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "papers # metadata.sqlite"
        self.identity = CorpusIdentity("fixture", "a" * 64)
        self.papers = (
            self.paper("a", 2024, ("Café   Author", "O'Neil_%"), ("dense", "ranking")),
            self.paper("b", 2024, ("Other",), ("dense",)),
            self.paper("c", 2022, ("Café Author",), ("dense",)),
            self.paper("d", 2024, ("Café Author",), ("sparse",)),
            self.paper("e", 2020, (), ()),
        )
        build_sqlite(self.path, self.identity, self.papers)
        self.store = SQLiteSearch(self.path, expected_corpus=self.identity)

    @staticmethod
    def paper(doc_id, year, authors, themes):
        return Paper(doc_id, "Title", "Abstract", authors, year, themes,
                     "https://example.org", "fixture", "10.1234/fixture", "2401.00001")

    def test_intersecting_filters_inclusive_years_and_stable_order(self):
        filters = Filters(theme="dense", year_from=2022, year_to=2024, author=" CAFE\u0301\tAUTHOR ")
        result = self.store.search_metadata(SearchMetadata(filters, 1))
        self.assertEqual(result.corpus, self.identity)
        self.assertEqual(result.papers, self.papers[:1])
        self.assertEqual(self.store.matching_doc_ids(filters), frozenset({"a", "c"}))
        ordered = self.store.search_metadata(SearchMetadata(Filters(), 100)).papers
        self.assertEqual([p.doc_id for p in ordered], ["a", "b", "d", "c", "e"])
        self.assertEqual(ordered[-1], self.papers[-1])

    def test_aggregation_uses_all_matches_and_counts_each_theme(self):
        filters = Filters(theme="dense")
        self.assertEqual(len(self.store.search_metadata(SearchMetadata(filters, 1)).papers), 1)
        self.assertEqual(self.store.get_statistics(GetStatistics("year", filters)).counts,
                         {"2022": 1, "2024": 2})
        self.assertEqual(self.store.get_statistics(GetStatistics("theme", filters)).counts,
                         {"dense": 3, "ranking": 1})
        self.assertEqual(self.store.get_statistics(GetStatistics("year")).counts,
                         {"2020": 1, "2022": 1, "2024": 3})

    def test_empty_valid_filters_and_literal_author_matching(self):
        filters = Filters(theme="dense", year_from=2099)
        self.assertEqual(self.store.matching_doc_ids(filters), frozenset())
        self.assertEqual(self.store.search_metadata(SearchMetadata(filters, 5)).papers, ())
        self.assertEqual(self.store.get_statistics(GetStatistics("theme", filters)).counts, {})
        self.assertEqual(self.store.matching_doc_ids(Filters(author="o'neil_%")), frozenset({"a"}))
        self.assertEqual(self.store.matching_doc_ids(Filters(author="%")), frozenset())

    def test_invalid_params_and_corpus_mismatch(self):
        for invalid in (Filters(year_from=2025, year_to=2024), Filters(year_from=True),
                        Filters(year_to=10000), Filters(author="  ")):
            with self.subTest(invalid=invalid), self.assertRaises(ValidationError):
                self.store.matching_doc_ids(invalid)
        with self.assertRaisesRegex(ValueError, "Unknown corpus theme"):
            self.store.matching_doc_ids(Filters(theme="absent"))
        with self.assertRaises(ValidationError):
            self.store.search_metadata(SearchMetadata(Filters(), 101))
        with self.assertRaises(ValidationError):
            self.store.get_statistics(GetStatistics("author"))
        with self.assertRaisesRegex(ValueError, "identity"):
            SQLiteSearch(self.path, expected_corpus=CorpusIdentity("other", self.identity.sha256))

    def test_read_only_and_failed_rebuild_preserves_existing_database(self):
        with self.store._read() as db:
            db.execute("PRAGMA query_only = OFF")
            with self.assertRaisesRegex(sqlite3.OperationalError, "readonly"):
                db.execute("UPDATE papers SET year = 2026")
        with self.assertRaises(sqlite3.IntegrityError):
            build_sqlite(self.path, self.identity, self.papers + self.papers[:1])
        self.assertEqual(self.store.matching_doc_ids(Filters()), frozenset("abcde"))
