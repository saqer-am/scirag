"""Hybrid biomedical retrieval: Bio-BM25, PubMedBERT dense index, RRF fusion, ColBERT MaxSim, and Cross-Encoder reranking."""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Literal, Protocol, Sequence

import numpy as np
from scipy.sparse import hstack
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from scirag.neural_retrieval import (
    MiniLMCrossEncoder,
    PubMedBERTEmbedder,
    RidgeSemanticBridge,
    compute_colbert_maxsim,
    get_minilm_cross_encoder,
    get_pubmedbert_embedder,
    load_precomputed_embeddings,
)
from scirag.paths import resolve_data_dir
from scirag.schemas import DocumentChunk, RetrievedPassage
from scirag.tokenizer import extract_bio_identifiers, tokenize_biomedical


class TextEmbedder(Protocol):
    """Protocol for optional external dense embedding backends (e.g., PubMedBERT or SentenceTransformer)."""

    def encode(self, texts: list[str]) -> np.ndarray:
        """Return an L2-normalized 2D float32 array of shape (len(texts), dim)."""
        ...


class SentenceTransformerEmbedder:
    """Optional wrapper around ``sentence_transformers.SentenceTransformer`` when installed."""

    def __init__(self, model_name: str = "NeuML/pubmedbert-base-embeddings") -> None:
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "sentence_transformers is not installed. Use the built-in PubMedBERT/LSA backend "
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
                    bm25_rank=rank_idx,
                )
            )
        return results


class DenseVectorIndex:
    """PubMedBERT dense neural index with FP16 shard + Ridge CPU bridge and LSA fallback."""

    def __init__(
        self,
        n_components: int = 128,
        embedder: TextEmbedder | None = None,
        random_state: int = 42,
        use_neural: Literal["auto", "always", "never"] = "auto",
        data_dir: str | Path | None = None,
    ) -> None:
        self.n_components = n_components
        self.embedder = embedder
        self.random_state = random_state
        self.use_neural = use_neural
        self.data_dir = resolve_data_dir(data_dir)
        self.chunks: list[DocumentChunk] = []
        self._word_vec: TfidfVectorizer | None = None
        self._char_vec: TfidfVectorizer | None = None
        self._svd: TruncatedSVD | None = None
        self._doc_matrix: np.ndarray = np.empty((0, 0), dtype=np.float32)
        self._neural_embedder: PubMedBERTEmbedder | None = None
        self._ridge_bridge: RidgeSemanticBridge | None = None
        self._active_backend: str = "lsa"

    @staticmethod
    def _bio_analyzer(text: str) -> list[str]:
        tokens = tokenize_biomedical(text, include_subtokens=True, remove_stopwords=True)
        bigrams = [f"{tokens[i]}_{tokens[i + 1]}" for i in range(len(tokens) - 1)]
        return tokens + bigrams

    def build(self, chunks: Sequence[DocumentChunk]) -> "DenseVectorIndex":
        """Build dense L2-normalized vectors using PubMedBERT (or shards/Ridge/LSA fallback)."""
        self.chunks = list(chunks)
        if not self.chunks:
            self._doc_matrix = np.empty((0, 0), dtype=np.float32)
            return self

        texts = [f"{c.title}. {c.text}".strip() for c in self.chunks]

        if self.embedder is not None:
            vecs = np.asarray(self.embedder.encode(texts), dtype=np.float32)
            self._doc_matrix = normalize(vecs, norm="l2", axis=1).astype(np.float32)
            self._active_backend = "custom_embedder"
            return self

        if self.use_neural != "never":
            emb_map, bridge = load_precomputed_embeddings(self.data_dir)
            matched = sum(1 for c in self.chunks if c.chunk_id in emb_map)
            use_precomputed = matched >= max(1, int(0.8 * len(self.chunks))) and len(self.chunks) >= 20

            if use_precomputed or self.use_neural == "always":
                neural = get_pubmedbert_embedder()
                self._neural_embedder = neural
                self._ridge_bridge = bridge

                # Stored vectors are usable only with a matching query encoder.
                query_encoder = neural if neural is not None else bridge
                if use_precomputed and query_encoder is not None:
                    dim = len(next(iter(emb_map.values())))
                    mat = np.zeros((len(self.chunks), dim), dtype=np.float32)
                    missing_indices: list[int] = []
                    missing_texts: list[str] = []
                    for idx, ch in enumerate(self.chunks):
                        if ch.chunk_id in emb_map:
                            mat[idx] = emb_map[ch.chunk_id]
                        else:
                            missing_indices.append(idx)
                            missing_texts.append(texts[idx])
                    if missing_indices:
                        new_vecs = query_encoder.encode(missing_texts)
                        for i_pos, chunk_idx in enumerate(missing_indices):
                            mat[chunk_idx] = new_vecs[i_pos]
                    self._doc_matrix = normalize(mat, norm="l2", axis=1).astype(np.float32)
                    self._active_backend = "pubmedbert" if neural is not None else "pubmedbert_ridge"
                    return self

                if neural is not None:
                    self._doc_matrix = neural.encode(texts)
                    self._active_backend = "pubmedbert"
                    return self

        # Compact offline LSA fallback for small synthetic corpora or custom datasets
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
        self._active_backend = "lsa"
        return self

    def encode_query(self, query: str) -> np.ndarray:
        """Encode a single query string into the L2-normalized dense vector space."""
        if self.embedder is not None:
            q_vec = np.asarray(self.embedder.encode([query]), dtype=np.float32)
            return normalize(q_vec, norm="l2", axis=1)[0]

        if self._active_backend in {"pubmedbert", "pubmedbert_ridge"}:
            if self._neural_embedder is not None:
                return self._neural_embedder.encode([query])[0]
            if self._ridge_bridge is not None:
                return self._ridge_bridge.encode([query])[0]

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
                    dense_rank=rank_idx,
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
    bm25_ranks: dict[str, int | None] = {}
    dense_ranks: dict[str, int | None] = {}

    for w, rlist in zip(list_weights, ranked_lists):
        for pos, item in enumerate(rlist, start=1):
            cid = item.chunk.chunk_id
            chunk_by_id[cid] = item.chunk
            rrf_scores[cid] += w * (1.0 / (k_rrf + pos))
            merged_channels[cid].update(item.channel_scores)
            if item.bm25_rank is not None:
                bm25_ranks[cid] = item.bm25_rank
            if item.dense_rank is not None:
                dense_ranks[cid] = item.dense_rank

    sorted_cids = sorted(rrf_scores.keys(), key=lambda cid: rrf_scores[cid], reverse=True)[:top_k]
    fused: list[RetrievedPassage] = []
    for rank_idx, cid in enumerate(sorted_cids, start=1):
        ch_scores = dict(merged_channels[cid])
        rrf_val = float(rrf_scores[cid])
        ch_scores["rrf"] = rrf_val
        fused.append(
            RetrievedPassage(
                chunk=chunk_by_id[cid],
                score=rrf_val,
                rank=rank_idx,
                channel_scores=ch_scores,
                bm25_rank=bm25_ranks.get(cid),
                dense_rank=dense_ranks.get(cid),
                rrf_score=rrf_val,
            )
        )
    return fused


class CrossEncoderReranker:
    """Stage 3 reranker combining MiniLM Cross-Encoder, ColBERT token MaxSim, and bio-ID disambiguation."""

    _SECTION_PRIORS: dict[str, float] = {
        "RESULTS": 0.06,
        "CONCLUSIONS": 0.05,
        "DISCUSSION": 0.04,
        "ABSTRACT": 0.04,
        "BACKGROUND": 0.02,
        "METHODS": 0.02,
    }
    _NUM_RE = re.compile(r"\b\d+(?:\.\d+)?(?:\s*(?:nm|um|mm|mg|kg|ms|%|fold|a|å|h|hours|days))?\b", re.IGNORECASE)

    def __init__(
        self,
        dense_index: DenseVectorIndex | None = None,
        *,
        use_neural: bool = True,
    ) -> None:
        self.dense_index = dense_index
        self.use_neural = use_neural
        self._cross_encoder: MiniLMCrossEncoder | None = None
        self._token_embedder: PubMedBERTEmbedder | None = None
        self._doc_tok_cache: dict[str, tuple[list[str], np.ndarray]] = {}

    def _ensure_neural(self) -> tuple[MiniLMCrossEncoder | None, PubMedBERTEmbedder | None]:
        if not self.use_neural:
            return None, None
        if self._cross_encoder is None:
            self._cross_encoder = get_minilm_cross_encoder()
        if self._token_embedder is None:
            if self.dense_index is not None and self.dense_index._neural_embedder is not None:
                self._token_embedder = self.dense_index._neural_embedder
            else:
                self._token_embedder = get_pubmedbert_embedder()
        return self._cross_encoder, self._token_embedder

    @property
    def active_backend(self) -> str:
        """Identify the actual MaxSim implementation and optional cross-encoder."""
        cross_encoder, token_embedder = self._ensure_neural()
        maxsim = "pubmedbert-maxsim" if token_embedder is not None else "lexical-maxsim"
        return f"minilm+{maxsim}" if cross_encoder is not None else maxsim

    @staticmethod
    def _ordered_bigram_overlap(q_tokens: list[str], doc_tokens: list[str]) -> float:
        if len(q_tokens) < 2 or len(doc_tokens) < 2:
            return 0.0
        q_bi = {(q_tokens[i], q_tokens[i + 1]) for i in range(len(q_tokens) - 1)}
        d_bi = {(doc_tokens[i], doc_tokens[i + 1]) for i in range(len(doc_tokens) - 1)}
        return len(q_bi & d_bi) / max(1, len(q_bi))

    @staticmethod
    def _min_window_density(q_set: set[str], doc_tokens: list[str]) -> float:
        positions = [idx for idx, tok in enumerate(doc_tokens) if tok in q_set]
        if len(positions) < 2:
            return 1.0 if len(positions) == 1 else 0.0
        span = positions[-1] - positions[0] + 1
        matched_unique = len({doc_tokens[p] for p in positions})
        return min(1.0, matched_unique / max(1.0, math.sqrt(span)))

    def score_pair(
        self,
        query: str,
        passage: RetrievedPassage,
        *,
        dense_sim: float | None = None,
        rrf_norm: float = 0.0,
        bm25_norm: float = 0.0,
        minilm_score: float | None = None,
        maxsim_score: float | None = None,
    ) -> float:
        """Compute fine-grained interaction score between ``query`` and ``passage``."""
        doc_text = f"{passage.chunk.title}. {passage.chunk.text}".strip()
        q_tokens = tokenize_biomedical(query, include_subtokens=False, remove_stopwords=True)
        d_tokens = tokenize_biomedical(doc_text, include_subtokens=False, remove_stopwords=True)

        q_set = set(q_tokens)

        # 1) Exact biomedical identifier match (strictly distinguishes JAK1 vs JAK2, 3SN6 vs 2RH1, C797S vs T790M)
        q_ids = [ident.lower() for ident in extract_bio_identifiers(query)]
        d_ids_set = {ident.lower() for ident in passage.chunk.bio_entities} | {
            ident.lower() for ident in extract_bio_identifiers(doc_text)
        }
        if q_ids:
            matched_ids = sum(1 for ident in q_ids if ident in d_ids_set)
            id_recall = matched_ids / len(q_ids)
            missing_penalty = 0.14 * ((len(q_ids) - matched_ids) / len(q_ids))
        else:
            id_recall = 0.0
            missing_penalty = 0.0

        # 2) Core token recall & proximity
        q_sub = set(tokenize_biomedical(query, include_subtokens=True, remove_stopwords=True))
        d_sub = set(tokenize_biomedical(doc_text, include_subtokens=True, remove_stopwords=True))
        lex_recall = len(q_sub & d_sub) / max(1, len(q_sub))
        bigram_score = self._ordered_bigram_overlap(q_tokens, d_tokens)
        density_score = self._min_window_density(q_set, d_tokens)

        # 3) Numeric/unit matching
        q_nums = {m.group(0).lower().strip() for m in self._NUM_RE.finditer(query)}
        d_nums = {m.group(0).lower().strip() for m in self._NUM_RE.finditer(doc_text)}
        num_score = (len(q_nums & d_nums) / len(q_nums)) if q_nums else 0.0

        sec_prior = self._SECTION_PRIORS.get(passage.chunk.section.upper(), 0.02)
        if dense_sim is None:
            dense_sim = passage.channel_scores.get("dense", 0.0)
            if dense_sim == 0.0 and self.dense_index is not None and self.dense_index.chunks:
                q_vec = self.dense_index.encode_query(query)
                idx_map = {c.chunk_id: i for i, c in enumerate(self.dense_index.chunks)}
                if passage.chunk.chunk_id in idx_map:
                    dense_sim = float(self.dense_index._doc_matrix[idx_map[passage.chunk.chunk_id]] @ q_vec)

        if maxsim_score is None:
            maxsim_score, _ = compute_colbert_maxsim(query, doc_text, embedder=None)

        if minilm_score is not None:
            score = (
                0.10 * minilm_score
                + 0.14 * maxsim_score
                + 0.22 * id_recall
                + 0.24 * bm25_norm
                + 0.40 * rrf_norm
                + 0.08 * max(0.0, dense_sim)
                + 0.06 * lex_recall
                + 0.04 * bigram_score
                + 0.04 * num_score
                + sec_prior
                - missing_penalty
            )
        else:
            score = (
                0.22 * id_recall
                + 0.24 * bm25_norm
                + 0.38 * rrf_norm
                + 0.14 * maxsim_score
                + 0.10 * max(0.0, dense_sim)
                + 0.08 * lex_recall
                + 0.05 * bigram_score
                + 0.04 * num_score
                + sec_prior
                - missing_penalty
            )
        return float(max(0.0, score))

    def rerank(
        self,
        query: str,
        candidates: Sequence[RetrievedPassage],
        *,
        top_k: int = 5,
    ) -> list[RetrievedPassage]:
        """Rerank candidate passages with MiniLM cross-encoder + ColBERT MaxSim + bio-ID precision."""
        if not candidates or top_k <= 0:
            return []

        max_rrf = max((c.channel_scores.get("rrf", c.score) for c in candidates), default=1.0) or 1.0
        max_bm25 = max((c.channel_scores.get("bm25", 0.0) for c in candidates), default=1.0) or 1.0
        dense_lookup: dict[str, float] = {}
        if self.dense_index is not None and self.dense_index.chunks:
            sims = self.dense_index.score_all(query)
            for idx, chunk in enumerate(self.dense_index.chunks):
                dense_lookup[chunk.chunk_id] = float(sims[idx])

        cross_enc, tok_emb = self._ensure_neural()
        doc_texts = [f"{c.chunk.title}. {c.chunk.text}".strip() for c in candidates]

        minilm_scores: list[float | None]
        if cross_enc is not None:
            minilm_scores = [float(s) for s in cross_enc.score_pairs(query, doc_texts)]
        else:
            minilm_scores = [None] * len(candidates)

        q_tok_cache = tok_emb.encode_tokens(query, max_length=96) if tok_emb is not None else None

        scored: list[tuple[float, RetrievedPassage]] = []
        for pre_rank, (cand, doc_text, ml_score) in enumerate(zip(candidates, doc_texts, minilm_scores), start=1):
            rrf_val = cand.channel_scores.get("rrf", cand.score)
            rrf_norm = rrf_val / max_rrf if max_rrf > 0 else 0.0
            bm25_val = cand.channel_scores.get("bm25", 0.0)
            bm25_norm = bm25_val / max_bm25 if max_bm25 > 0 else 0.0
            d_sim = dense_lookup.get(cand.chunk.chunk_id, cand.channel_scores.get("dense"))

            if tok_emb is not None:
                d_tok_cache = self._doc_tok_cache.get(cand.chunk.chunk_id)
                if d_tok_cache is None:
                    d_tok_cache = tok_emb.encode_tokens(doc_text, max_length=256)
                    self._doc_tok_cache[cand.chunk.chunk_id] = d_tok_cache
                q_toks, q_vecs = q_tok_cache  # type: ignore[misc]
                d_toks, d_vecs = d_tok_cache
                if len(q_toks) > 0 and len(d_toks) > 0:
                    sim_mat = q_vecs @ d_vecs.T
                    max_q = sim_mat.max(axis=1)
                    best_d = sim_mat.argmax(axis=1)
                    maxsim_sc = float(max(0.0, min(1.0, float(np.mean(max_q)))))
                    matched_toks: list[str] = []
                    seen_hl: set[str] = set()
                    for qi in np.argsort(-max_q):
                        qt = q_toks[int(qi)]
                        dt = d_toks[int(best_d[int(qi)])]
                        if len(qt) < 3 or not any(ch.isalnum() for ch in qt) or float(max_q[int(qi)]) < 0.58:
                            continue
                        lbl = dt if qt.lower() == dt.lower() else f"{qt}~{dt}"
                        if lbl.lower() not in seen_hl:
                            seen_hl.add(lbl.lower())
                            matched_toks.append(lbl)
                        if len(matched_toks) >= 6:
                            break
                else:
                    maxsim_sc, matched_toks = 0.0, []
            else:
                maxsim_sc, matched_toks = compute_colbert_maxsim(
                    query,
                    doc_text,
                    embedder=None,
                    query_token_cache=None,
                )

            r_score = self.score_pair(
                query,
                cand,
                dense_sim=d_sim,
                rrf_norm=rrf_norm,
                bm25_norm=bm25_norm,
                minilm_score=ml_score,
                maxsim_score=maxsim_sc,
            )

            ch = dict(cand.channel_scores)
            if d_sim is not None:
                ch["dense"] = float(d_sim)
            ch["maxsim"] = round(float(maxsim_sc), 4)
            if ml_score is not None:
                ch["minilm"] = round(float(ml_score), 4)
            ch["rerank"] = round(float(r_score), 4)

            scored.append(
                (
                    r_score,
                    RetrievedPassage(
                        chunk=cand.chunk,
                        score=r_score,
                        rank=pre_rank,
                        channel_scores=ch,
                        bm25_rank=cand.bm25_rank,
                        dense_rank=cand.dense_rank,
                        rrf_score=cand.rrf_score if cand.rrf_score is not None else ch.get("rrf"),
                        maxsim_score=round(float(maxsim_sc), 4),
                        matched_tokens=matched_toks,
                    ),
                )
            )

        scored.sort(key=lambda item: item[0], reverse=True)
        reranked: list[RetrievedPassage] = []
        for rank_idx, (_, item) in enumerate(scored[:top_k], start=1):
            delta = item.rank - rank_idx
            reranked.append(
                RetrievedPassage(
                    chunk=item.chunk,
                    score=item.score,
                    rank=rank_idx,
                    channel_scores=item.channel_scores,
                    bm25_rank=item.bm25_rank,
                    dense_rank=item.dense_rank,
                    rrf_score=item.rrf_score,
                    rerank_rank=rank_idx,
                    delta_rank=delta,
                    maxsim_score=item.maxsim_score,
                    matched_tokens=item.matched_tokens,
                )
            )
        return reranked


class HybridRetriever:
    """Unified 3-stage retriever supporting dense, bm25, hybrid RRF, and neural hybrid_rerank modes."""

    def __init__(
        self,
        *,
        bm25_weight: float = 1.60,
        dense_weight: float = 0.80,
        k_rrf: int = 45,
        n_components: int = 128,
        embedder: TextEmbedder | None = None,
        use_neural: Literal["auto", "always", "never"] = "auto",
    ) -> None:
        self.bm25 = BM25Index()
        self.dense = DenseVectorIndex(
            n_components=n_components,
            embedder=embedder,
            use_neural=use_neural,
        )
        self.reranker = CrossEncoderReranker(dense_index=self.dense, use_neural=(use_neural != "never"))
        self.bm25_weight = bm25_weight
        self.dense_weight = dense_weight
        self.k_rrf = k_rrf

    def fit(self, chunks: Sequence[DocumentChunk]) -> "HybridRetriever":
        """Index ``chunks`` in both sparse Bio-BM25 and dense PubMedBERT/LSA indices."""
        self.bm25.build(chunks)
        self.dense.build(chunks)
        return self

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 5,
        mode: str = "hybrid_rerank",
        candidate_pool: int = 30,
    ) -> list[RetrievedPassage]:
        """Retrieve ranked passages using ``dense``, ``bm25``, ``hybrid``, or ``hybrid_rerank``."""
        if mode == "dense":
            return self.dense.search(query, top_k=top_k)
        if mode == "bm25":
            return self.bm25.search(query, top_k=top_k)
        if mode in {"hybrid", "hybrid_rerank", "full"}:
            pool = max(top_k, candidate_pool)
            rank_depth = max(pool, 60)
            bm25_all = self.bm25.search(query, top_k=rank_depth)
            dense_all = self.dense.search(query, top_k=rank_depth)
            bm25_ranks = {p.chunk.chunk_id: p.rank for p in bm25_all}
            dense_ranks = {p.chunk.chunk_id: p.rank for p in dense_all}

            fused = reciprocal_rank_fusion(
                [bm25_all[:pool], dense_all[:pool]],
                k_rrf=self.k_rrf,
                weights=[self.bm25_weight, self.dense_weight],
                top_k=pool if mode in {"hybrid_rerank", "full"} else top_k,
            )
            for item in fused:
                item.bm25_rank = bm25_ranks.get(item.chunk.chunk_id)
                item.dense_rank = dense_ranks.get(item.chunk.chunk_id)

            if mode == "hybrid":
                return fused
            rerank_pool = max(top_k, 12)
            return self.reranker.rerank(query, fused[:rerank_pool], top_k=top_k)
        raise ValueError(f"Unsupported retrieval mode: {mode!r}")
