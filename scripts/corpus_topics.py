"""Vocabulary and search plan for the Information Retrieval corpus."""

# Each block has a title/abstract vocabulary and one focused arXiv query phrase.
TOPICS = {
    "classic": ("BM25", ["inverted index", "inverted file", "tf-idf", "bm25", "query likelihood", "probabilistic retrieval", "vector space model", "term weighting"]),
    "sparse": ("sparse retrieval", ["sparse retrieval", "sparse indexing", "splade", "neural sparse", "lexical expansion"]),
    "dense": ("dense retrieval", ["dense retrieval", "dense passage retrieval", "dpr", "bi-encoder", "dual encoder", "contrastive retrieval", "neural retrieval", "embedding retrieval"]),
    "late_interaction": ("late interaction", ["late interaction", "late-interaction", "colbert", "maxsim", "multi-vector retrieval"]),
    "hybrid": ("hybrid retrieval", ["hybrid retrieval", "hybrid search", "reciprocal rank fusion", "score fusion", "lexical and dense", "sparse and dense"]),
    "ranking": ("reranking", ["learning to rank", "learning-to-rank", "reranking", "re-ranking", "cross-encoder", "ranking model", "passage ranking", "document ranking"]),
    "query_processing": ("query expansion", ["query expansion", "query rewriting", "query reformulation", "relevance feedback", "pseudo-relevance feedback", "query suggestion"]),
    "efficient": ("nearest neighbor search", ["approximate nearest neighbor", "nearest neighbor search", "hnsw", "hierarchical navigable small world", "product quantization", "index pruning", "index compression", "vector index", "retrieval efficiency"]),
    "evaluation": ("retrieval evaluation", ["retrieval evaluation", "evaluation of information retrieval", "retrieval benchmark", "ndcg", "trec", "test collection", "mean reciprocal rank", "recall@"]),
    "multilingual": ("cross-lingual retrieval", ["multilingual retrieval", "cross-lingual retrieval", "cross-language information retrieval", "multilingual information retrieval", "cross-domain retrieval", "domain adaptation for retrieval"]),
    "rag": ("retrieval augmented generation", ["retrieval augmented generation", "retrieval-augmented generation", "grounded question answering", "agentic retrieval", "retrieval augmentation", "rag"]),
    "interactive": ("interactive information retrieval", ["interactive information retrieval", "interactive search", "conversational search", "conversational information retrieval", "search session"]),
    "multimodal": ("multimodal retrieval", ["multimodal retrieval", "multi-modal retrieval", "cross-modal retrieval", "image-text retrieval", "text and image retrieval", "image and text retrieval", "text-to-image retrieval", "text-video retrieval", "multimodal retrieval-augmented generation"]),
    "web": ("web search", ["web search", "web retrieval", "web information retrieval", "web-scale retrieval", "web search engine", "web ranking"]),
    "entity": ("entity retrieval", ["entity retrieval", "entity search", "entity ranking", "entity-oriented search", "entity linking for retrieval"]),
}

BASE_PERIODS = (
    (1991, 2014, 750), (2015, 2019, 900), (2020, 2022, 1500), (2023, 2023, 1100),
    (2024, 2024, 1300), (2025, 2025, 1500), (2026, 2026, 1500),
)

# Citation-ranked historical collections complement the more recent arXiv results.
OPENALEX = {
    "classic_old": ('"probabilistic retrieval" OR "term weighting" OR "inverted index" OR "vector space model"', 1970, 2004),
    "classic_bm25": ('"BM25" OR "query likelihood"', 1990, 2019),
    "evaluation_old": ('"information retrieval" AND ("test collection" OR "TREC")', 1970, 2019),
    "web_old": ('"web search" OR "interactive information retrieval"', 1990, 2015),
    "multilingual_old": ('"cross-language information retrieval" OR "cross-lingual retrieval"', 1990, 2019),
}

SUPPLEMENT = {
    "entity": ("entity search", "entity ranking", "entity-oriented search", "entity retrieval"),
    "interactive": ("conversational search", "interactive search", "search session", "conversational information retrieval"),
    "multilingual": ("multilingual information retrieval", "cross-domain retrieval", "multilingual retrieval"),
}
