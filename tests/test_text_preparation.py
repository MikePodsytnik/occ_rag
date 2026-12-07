import unittest
from unittest.mock import patch

from src.contracts import Paper
from src.retrieval.chunking import TokenChunker
from src.retrieval.query_cleaning import WhitespaceQueryCleaner


class CharacterTokenizer:
    def encode(self, text, *, add_special_tokens, truncation):
        if truncation:
            raise AssertionError("Token counts must use the full text")
        return [0] * (len(text) + (2 if add_special_tokens else 0))

    def num_special_tokens_to_add(self, pair=False):
        return 2


class ContextSensitiveTokenizer(CharacterTokenizer):
    def encode(self, text, *, add_special_tokens, truncation):
        tokens = super().encode(text, add_special_tokens=add_special_tokens, truncation=truncation)
        return tokens + ([0, 0] if "a b" in text else [])


def paper(title, abstract):
    return Paper("W123", title, abstract, ("Author",), 2024, (), "https://example.org", "fixture")


class DocumentPreparationTests(unittest.TestCase):
    def test_short_document_and_exact_limit_do_not_call_splitter(self):
        chunker = TokenChunker(CharacterTokenizer(), 12, model_max_tokens=7)
        self.assertEqual(chunker.max_tokens, 7)
        with patch.object(chunker, "_split_long") as split:
            for abstract in ("B", "BC"):
                with self.subTest(abstract=abstract):
                    (chunk,) = chunker.split(paper("A", abstract))
                    self.assertEqual(chunk.text, f"A\n\n{abstract}")
                    self.assertEqual(chunk.chunk_id, "W123:0")
            split.assert_not_called()

    def test_long_multilingual_document_is_lossless_and_ids_are_stable(self):
        tokenizer = CharacterTokenizer()
        chunker = TokenChunker(tokenizer, 7, model_max_tokens=10)
        doc = paper("IR", "αβγδε. 文本🙂\nTail  ")
        chunks = chunker.split(doc)
        self.assertGreater(len(chunks), 1)
        self.assertEqual("".join(chunk.text for chunk in chunks), f"{doc.title}\n\n{doc.abstract}")
        self.assertEqual(chunks, chunker.split(doc))
        for i, chunk in enumerate(chunks):
            self.assertEqual((chunk.chunk_id, chunk.doc_id), (f"{doc.doc_id}:{i}", doc.doc_id))
            self.assertEqual((chunk.title, chunk.url), (doc.title, doc.url))
            self.assertLessEqual(len(tokenizer.encode(
                chunk.text, add_special_tokens=True, truncation=False,
            )), chunker.max_tokens)

    def test_rechecks_actual_token_count_after_merging(self):
        tokenizer = ContextSensitiveTokenizer()
        chunker = TokenChunker(tokenizer, 6, model_max_tokens=10)
        chunks = chunker.split(paper("P", "a b"))
        self.assertEqual("".join(chunk.text for chunk in chunks), "P\n\na b")
        for chunk in chunks:
            self.assertLessEqual(len(tokenizer.encode(
                chunk.text, add_special_tokens=True, truncation=False,
            )), chunker.max_tokens)

    def test_special_tokens_can_exhaust_the_entire_budget(self):
        with self.assertRaisesRegex(ValueError, "no room for text"):
            TokenChunker(CharacterTokenizer(), 2, model_max_tokens=10)


class SearchNormalizationTests(unittest.TestCase):
    def test_collapses_unicode_whitespace_without_rewriting(self):
        cleaner = WhitespaceQueryCleaner()
        question = ' \tretrvial： BM25+\u00a0ColBERT-v2\n„поиск?“  e\u0301\u3000検索 '
        cleaned = cleaner.clean(question)
        self.assertEqual(cleaned, 'retrvial： BM25+ ColBERT-v2 „поиск?“ e\u0301 検索')
        self.assertEqual(cleaner.clean(cleaned), cleaned)
        self.assertEqual(cleaner.clean("\n\u00a0\t"), "")
        self.assertTrue(question.startswith(" \t"))
