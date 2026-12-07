import unittest
from collections import Counter

from scripts.collect_corpus import deduplicate
from scripts.expand_corpus import (
    alex_records, arxiv_records, counts_and_audit, prepare_records, themes_for,
)


class ExpandedCorpusTests(unittest.TestCase):
    def test_api_adapters_merge_publication_and_themes(self):
        atom = b'''<feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom">
          <entry><id>http://arxiv.org/abs/2401.00001v2</id><published>2024-01-01</published>
          <title>ColBERT for retrieval</title><summary>Late interaction with MaxSim.</summary>
          <author><name>A. Author</name></author><arxiv:doi>10.1234/TEST</arxiv:doi></entry></feed>'''
        alex = b'''{"results":[{"id":"https://openalex.org/W123","doi":"https://doi.org/10.1234/test",
          "display_name":"Hybrid search with dense retrieval","publication_year":2024,
          "abstract_inverted_index":{"retrieval":[1],"Hybrid":[0]},"authorships":[]}]}'''
        stats = Counter()
        rows = prepare_records(arxiv_records(atom) + alex_records(alex), stats)
        self.assertEqual(len(rows), 2)
        merged = deduplicate(rows)
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0].themes, ("dense", "hybrid", "late_interaction"))
        self.assertEqual(merged[0].arxiv_id, "2401.00001")
        self.assertEqual(merged[0].doi, "10.1234/test")
        self.assertEqual(counts_and_audit(merged)["duplicate_keys"], dict.fromkeys(
            ("doc_id", "title", "doi", "arxiv"), 0,
        ))

    def test_topic_words_have_boundaries_and_empty_abstract_is_counted(self):
        self.assertEqual(themes_for("Ragged arrays", "A DPR-based bi-encoder."), {"dense"})
        stats = Counter()
        self.assertEqual(prepare_records([{"abstract": "", "source": "arxiv"}], stats), [])
        self.assertEqual(stats["arxiv:empty_abstract"], 1)

    def test_incidental_web_queries_and_single_modality_do_not_assign_tags(self):
        self.assertEqual(themes_for("Chat classification", "We use web search queries as training data."), set())
        self.assertEqual(themes_for("Image retrieval", "We retrieve images from other images."), set())
        self.assertEqual(themes_for("Image-text retrieval", "We retrieve images from text."), {"multimodal"})
