import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from scripts.collect_corpus import import_corpus


class SeedCorpusTests(unittest.TestCase):
    def test_import_merges_themes_and_preserves_ids_when_shuffled(self):
        base = {
            "title": " Neural\u00a0 Ranking! ",
            "abstract": "A test publication.",
            "authors": [" Alice\u00a0Smith ", "ALICE SMITH", "B. Jones"],
            "year": 2024,
            "url": "https://arxiv.org/abs/2401.00001v2",
        }
        rows = [
            dict(base, doc_id="W200", title="Early version", theme="Ranking",
                 url="https://doi.org/10.1234/EXAMPLE"),
            dict(base, doc_id="W100", title="Neural ranking", theme="dense"),
            dict(base, title="Another title", doi="doi:10.1234/example",
                 arxiv_id="arXiv:2401.00001v3", themes=[" Dense ", "RERANKING"]),
            dict(base, title="Neural ranking.", url="https://example.org/title", theme="title match"),
            dict(base, title="Other work", url="https://example.org/other", theme="sparse"),
            dict(base, abstract="  ", theme="discarded"),
        ]
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "input.jsonl"

            def run(records):
                source.write_text("".join(json.dumps(row) + "\n" for row in records), encoding="utf-8")
                output = root / "output"
                manifest = import_corpus(source, output)
                self.assertEqual(json.loads((output / "corpus.json").read_bytes()), manifest)
                return manifest, (output / "papers.jsonl").read_bytes()

            manifest, payload = run(rows)
            reordered, reordered_payload = run(reversed(rows))
            self.assertEqual(payload, reordered_payload)
            self.assertEqual(manifest["version"], reordered["version"])
            self.assertNotEqual(manifest["parameters"]["input_sha256"], reordered["parameters"]["input_sha256"])
            self.assertEqual(manifest["sha256"], hashlib.sha256(payload).hexdigest())
            self.assertEqual(manifest["counts"], {"input": 6, "empty_abstract": 1, "duplicates": 3})
            self.assertEqual(manifest["document_count"], 2)

            seed, fallback = map(json.loads, payload.splitlines())
            self.assertEqual(seed["doc_id"], "W100")
            self.assertEqual(seed["themes"], ["dense", "ranking", "reranking", "title match"])
            self.assertEqual(seed["authors"], ["Alice Smith", "B. Jones"])
            self.assertEqual(seed["doi"], "10.1234/example")
            self.assertEqual(seed["arxiv_id"], "2401.00001")
            self.assertTrue(fallback["doc_id"].startswith("occ:"))

    def test_invalid_record_does_not_replace_existing_output(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "input.jsonl"
            source.write_text('{"abstract":"text","title":"Example","year":2024,"url":"file:///x"}\n',
                              encoding="utf-8")
            saved = root / "papers.jsonl"
            saved.write_bytes(b"existing")
            with self.assertRaisesRegex(ValueError, "line 1: invalid publication URL"):
                import_corpus(source, root)
            self.assertEqual(saved.read_bytes(), b"existing")
            self.assertFalse((root / "corpus.json").exists())
