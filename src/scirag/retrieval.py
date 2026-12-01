"""Hybrid biomedical retrieval: Okapi Bio-BM25, dense LSA vector index, and Reciprocal Rank Fusion."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Any, Protocol, Sequence

import numpy as np
from scipy.sparse import hstack
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from scirag.schemas import DocumentChunk, RetrievedPassage
from scirag.tokenizer import tokenize_biomedical


class TextEmbedder(Protocol):
    """Protocol for optional external dense embedding backends (e.g., SentenceTransformer)."""

    def encode(self, texts: list[str]) -> np.ndarray:
        """Return an L2-normalized 2D float32 array of shape (len(texts), dim)."""
        ...


class SentenceTransformerEmbedder:
    """Optional wrapper around ``sentence_transformers.SentenceTransformer`` when installed."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5") -> None:
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "sentence_transformers is not installed. Use the default offline LSA backend "
                "or install scirag[embeddings]."
            ) from exc
        self._model = SentenceTransformer(model_name)

    def encode(self, texts: list[str]) -> np.ndarray:
        vecs = self._model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)
        return np.asarray(vecs, dtype=np.float32)


class BM25Index:
    """First-principles Okapi BM25 index using biomedical identifier-preserving tokenization."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.chunks: list[DocumentChunk] = []
        self.doc_len: np.ndarray = np.array([], dtype=np.float64)
        self.avgdl: float = 0.0
        self.idf: dict[str, float] = {}
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)

    def build(self, chunks: Sequence[DocumentChunk]) -> "BM25Index":
        """Build inverted index and Okapi IDF weights over ``chunks``."""
        self.chunks = list(chunks)
        self.postings = defaultdict(list)
        self.idf = {}
        n_docs = len(self.chunks)
        if n_docs == 0:
            self.doc_len = np.array([], dtype=np.float64)
            self.avgdl = 0.0
            return self

        lengths = np.zeros(n_docs, dtype=np.float64)
        df_counts: Counter[str] = Counter()

        for doc_idx, chunk in enumerate(self.chunks):
            composite = f"{chunk.title} {chunk.text}".strip()
            tokens = tokenize_biomedical(composite, include_subtokens=True, remove_stopwords=True)
            lengths[doc_idx] = float(len(tokens))
            tf_map = Counter(tokens)
            for term, tf in tf_map.items():
                self.postings[term].append((doc_idx, tf))
                df_counts[term] += 1

        self.doc_len = lengths
        self.avgdl = float(lengths.mean()) if lengths.mean() > 0 else 1.0
        for term, df in df_counts.items():
            self.idf[term] = math.log(((n_docs - df + 0.5) / (df + 0.5)) + 1.0)
        return self

    def search(self, query: str, top_k: int = 10) -> list[RetrievedPassage]:
        """Score all indexed chunks for ``query`` and return top-k RetrievedPassages."""
        if not self.chunks or top_k <= 0:
            return []

        q_tokens = tokenize_biomedical(query, include_subtokens=True, remove_stopwords=True)
        if not q_tokens:
            return []

        scores = np.zeros(len(self.chunks), dtype=np.float64)
        for term in q_tokens:
            idf = self.idf.get(term)
            if idf is None:
                continue
            for doc_idx, tf in self.postings[term]:
                dl = self.doc_len[doc_idx]
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / self.avgdl))
                scores[doc_idx] += idf * ((tf * (self.k1 + 1.0)) / denom)

        ranked_indices = np.argsort(-scores, kind="mergesort")[:top_k]
        results: list[RetrievedPassage] = []
        for rank_idx, doc_idx in enumerate(ranked_indices, start=1):
            sc = float(scores[doc_idx])
            results.append(
                RetrievedPassage(
                    chunk=self.chunks[int(doc_idx)],
                    score=sc,
                    rank=rank_idx,
                    channel_scores={"bm25": sc},
                )
            )
        return results


class DenseVectorIndex:
    """Offline word+char TF-IDF + TruncatedSVD LSA dense index with optional SentenceTransformer hook."""

    def __init__(
        self,
        n_components: int = 128,
        embedder: TextEmbedder | None = None,
        random_state: int = 42,
    ) -> None:
        self.n_components = n_components
        self.embedder = embedder
        self.random_state = random_state
        self.chunks: list[DocumentChunk] = []
        self._word_vec: TfidfVectorizer | None = None
        self._char_vec: TfidfVectorizer | None = None
        self._svd: TruncatedSVD | None = None
        self._doc_matrix: np.ndarray = np.empty((0, 0), dtype=np.float32)

    @staticmethod
    def _bio_analyzer(text: str) -> list[str]:
        tokens = tokenize_biomedical(text, include_subtokens=True, remove_stopwords=True)
        bigrams = [f"{tokens[i]}_{tokens[i + 1]}" for i in range(len(tokens) - 1)]
        return tokens + bigrams

    def build(self, chunks: Sequence[DocumentChunk]) -> "DenseVectorIndex":
        """Fit TF-IDF + TruncatedSVD (or external embedder) and store L2-normalized chunk vectors."""
        self.chunks = list(chunks)
        if not self.chunks:
            self._doc_matrix = np.empty((0, 0), dtype=np.float32)
            return self

        texts = [f"{c.title}. {c.text}".strip() for c in self.chunks]

        if self.embedder is not None:
            vecs = np.asarray(self.embedder.encode(texts), dtype=np.float32)
            self._doc_matrix = normalize(vecs, norm="l2", axis=1).astype(np.float32)
            return self

        self._word_vec = TfidfVectorizer(
            analyzer=self._bio_analyzer,
            lowercase=False,
            sublinear_tf=True,
            min_df=1,
        )
        self._char_vec = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            lowercase=True,
            sublinear_tf=True,
            min_df=1,
        )

        w_mat = self._word_vec.fit_transform(texts)
        c_mat = self._char_vec.fit_transform(texts)
        combined = hstack([w_mat * 1.15, c_mat * 0.85]).tocsr()

        max_dim = min(combined.shape[0], combined.shape[1]) - 1
        if max_dim >= 2:
            target_dim = min(self.n_components, max_dim)
            self._svd = TruncatedSVD(n_components=target_dim, random_state=self.random_state)
            dense = self._svd.fit_transform(combined)
        else:
            self._svd = None
            dense = combined.toarray()

        self._doc_matrix = normalize(dense, norm="l2", axis=1).astype(np.float32)
        return self

    def encode_query(self, query: str) -> np.ndarray:
        """Encode a single query string into the L2-normalized dense vector space."""
        if self.embedder is not None:
            q_vec = np.asarray(self.embedder.encode([query]), dtype=np.float32)
            return normalize(q_vec, norm="l2", axis=1)[0]

        if self._word_vec is None or self._char_vec is None:
            raise RuntimeError("DenseVectorIndex must be built before querying.")

        w_q = self._word_vec.transform([query])
        c_q = self._char_vec.transform([query])
        combined = hstack([w_q * 1.15, c_q * 0.85]).tocsr()
        dense_q = self._svd.transform(combined) if self._svd is not None else combined.toarray()
        return normalize(dense_q, norm="l2", axis=1)[0].astype(np.float32)

    def score_all(self, query: str) -> np.ndarray:
        """Return cosine similarity scores against all indexed chunks."""
        if not self.chunks:
            return np.array([], dtype=np.float32)
        q_vec = self.encode_query(query)
        return (self._doc_matrix @ q_vec).astype(np.float32)

    def search(self, query: str, top_k: int = 10) -> list[RetrievedPassage]:
        """Return top-k RetrievedPassages ranked by cosine similarity."""
        if not self.chunks or top_k <= 0:
            return []
        sims = self.score_all(query)
        ranked_indices = np.argsort(-sims, kind="mergesort")[:top_k]
        results: list[RetrievedPassage] = []
        for rank_idx, doc_idx in enumerate(ranked_indices, start=1):
            sc = float(sims[doc_idx])
            results.append(
                RetrievedPassage(
                    chunk=self.chunks[int(doc_idx)],
                    score=sc,
                    rank=rank_idx,
                    channel_scores={"dense": sc},
                )
            )
        return results


def reciprocal_rank_fusion(
    ranked_lists: Sequence[Sequence[RetrievedPassage]],
    *,
    k_rrf: int = 60,
    weights: Sequence[float] | None = None,
    top_k: int = 10,
) -> list[RetrievedPassage]:
    """Fuse multiple ranked passage lists via weighted Reciprocal Rank Fusion (RRF)."""
    if not ranked_lists or top_k <= 0:
        return []

    if weights is None:
        list_weights = [1.0] * len(ranked_lists)
    else:
        if len(weights) != len(ranked_lists):
            raise ValueError("weights length must match ranked_lists length")
        list_weights = list(weights)

    rrf_scores: dict[str, float] = defaultdict(float)
    chunk_by_id: dict[str, DocumentChunk] = {}
    merged_channels: dict[str, dict[str, float]] = defaultdict(dict)

    for w, rlist in zip(list_weights, ranked_lists):
        for pos, item in enumerate(rlist, start=1):
            cid = item.chunk.chunk_id
            chunk_by_id[cid] = item.chunk
            rrf_scores[cid] += w * (1.0 / (k_rrf + pos))
            merged_channels[cid].update(item.channel_scores)

    sorted_cids = sorted(rrf_scores.keys(), key=lambda cid: rrf_scores[cid], reverse=True)[:top_k]
    fused: list[RetrievedPassage] = []
    for rank_idx, cid in enumerate(sorted_cids, start=1):
        ch_scores = dict(merged_channels[cid])
        ch_scores["rrf"] = float(rrf_scores[cid])
        fused.append(
            RetrievedPassage(
                chunk=chunk_by_id[cid],
                score=float(rrf_scores[cid]),
                rank=rank_idx,
                channel_scores=ch_scores,
            )
        )
    return fused


class HybridRetriever:
    """Unified retriever supporting dense-only, bm25-only, and hybrid RRF modes."""

    def __init__(
        self,
        *,
        bm25_weight: float = 1.15,
        dense_weight: float = 0.85,
        k_rrf: int = 60,
        n_components: int = 128,
        embedder: TextEmbedder | None = None,
    ) -> None:
        self.bm25 = BM25Index()
        self.dense = DenseVectorIndex(n_components=n_components, embedder=embedder)
        self.bm25_weight = bm25_weight
        self.dense_weight = dense_weight
        self.k_rrf = k_rrf

    def fit(self, chunks: Sequence[DocumentChunk]) -> "HybridRetriever":
        """Index ``chunks`` in both sparse Bio-BM25 and dense LSA vector indices."""
        self.bm25.build(chunks)
        self.dense.build(chunks)
        return self

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 5,
        mode: str = "hybrid",
        candidate_pool: int = 25,
    ) -> list[RetrievedPassage]:
        """Retrieve ranked passages using ``dense``, ``bm25``, or ``hybrid`` RRF."""
        if mode == "dense":
            return self.dense.search(query, top_k=top_k)
        if mode == "bm25":
            return self.bm25.search(query, top_k=top_k)
        if mode == "hybrid":
            pool = max(top_k, candidate_pool)
            bm25_hits = self.bm25.search(query, top_k=pool)
            dense_hits = self.dense.search(query, top_k=pool)
            return reciprocal_rank_fusion(
                [bm25_hits, dense_hits],
                k_rrf=self.k_rrf,
                weights=[self.bm25_weight, self.dense_weight],
                top_k=top_k,
            )
        raise ValueError(f"Unsupported retrieval mode: {mode!r}")
