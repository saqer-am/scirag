"""GPU-accelerated neural retrieval components for scirag v2.0.

Implements:
1. Stage 1 Dense Bi-Encoder using ``NeuML/pubmedbert-base-embeddings`` (CUDA/CPU)
   with FP16 sharded precomputed index + lightweight Hashing/Ridge CPU bridge.
2. Stage 3 ColBERT-style late-interaction token ``MaxSim`` scorer and highlighter.
3. Stage 3 Cross-Encoder reranker using ``cross-encoder/ms-marco-MiniLM-L-6-v2``.
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer
from sklearn.linear_model import Ridge
from sklearn.preprocessing import normalize

from scirag.paths import resolve_data_dir
from scirag.schemas import DocumentChunk
from scirag.tokenizer import tokenize_biomedical

logger = logging.getLogger(__name__)

PUBMEDBERT_MODEL_ID = "NeuML/pubmedbert-base-embeddings"
MINILM_RERANKER_ID = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# Module-level singletons to avoid reloading weights across queries/tests.
_EMBEDDER_SINGLETON: "PubMedBERTEmbedder | None" = None
_CROSS_ENCODER_SINGLETON: "MiniLMCrossEncoder | None" = None


def transformers_available() -> bool:
    """Return True if PyTorch and HuggingFace transformers are importable."""
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401

        return True
    except ImportError:
        return False


def _select_device() -> str:
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


class PubMedBERTEmbedder:
    """Bi-encoder wrapper around ``NeuML/pubmedbert-base-embeddings`` with token-level outputs."""

    def __init__(self, model_name: str = PUBMEDBERT_MODEL_ID, device: str | None = None) -> None:
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.model_name = model_name
        self.device = device or _select_device()
        self._torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device).eval()
        self.hidden_size = int(self.model.config.hidden_size)

    def encode(self, texts: Sequence[str], *, batch_size: int = 64, max_length: int = 384) -> np.ndarray:
        """Return L2-normalized float32 embeddings of shape ``(len(texts), 768)``."""
        if not texts:
            return np.empty((0, self.hidden_size), dtype=np.float32)

        torch = self._torch
        all_vecs: list[np.ndarray] = []
        with torch.inference_mode():
            for start in range(0, len(texts), batch_size):
                batch = list(texts[start : start + batch_size])
                encoded = self.tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=max_length,
                    return_tensors="pt",
                ).to(self.device)
                out = self.model(**encoded)
                mask = encoded["attention_mask"].unsqueeze(-1).type_as(out.last_hidden_state)
                summed = (out.last_hidden_state * mask).sum(dim=1)
                counts = mask.sum(dim=1).clamp(min=1e-9)
                pooled = summed / counts
                pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
                all_vecs.append(pooled.detach().cpu().numpy().astype(np.float32))
        return np.vstack(all_vecs)

    def encode_tokens(self, text: str, *, max_length: int = 256) -> tuple[list[str], np.ndarray]:
        """Encode word-merged tokens into L2-normalized token vectors for ColBERT MaxSim."""
        if not text.strip():
            return [], np.empty((0, self.hidden_size), dtype=np.float32)

        torch = self._torch
        with torch.inference_mode():
            encoded = self.tokenizer(
                text,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            ).to(self.device)
            out = self.model(**encoded)
            hidden = out.last_hidden_state[0].detach().cpu().numpy().astype(np.float32)
            input_ids = encoded["input_ids"][0].detach().cpu().tolist()
            raw_tokens = self.tokenizer.convert_ids_to_tokens(input_ids)

        special = set(self.tokenizer.all_special_tokens)
        merged_tokens: list[str] = []
        merged_vecs: list[list[np.ndarray]] = []

        for tok, vec in zip(raw_tokens, hidden):
            if tok in special:
                continue
            if tok.startswith("##") and merged_tokens:
                merged_tokens[-1] = merged_tokens[-1] + tok[2:]
                merged_vecs[-1].append(vec)
            else:
                merged_tokens.append(tok)
                merged_vecs.append([vec])

        if not merged_tokens:
            return [], np.empty((0, self.hidden_size), dtype=np.float32)

        stacked = np.vstack([np.mean(vs, axis=0) for vs in merged_vecs]).astype(np.float32)
        stacked = normalize(stacked, norm="l2", axis=1).astype(np.float32)
        return merged_tokens, stacked


class MiniLMCrossEncoder:
    """Transformer cross-encoder reranker backed by ``cross-encoder/ms-marco-MiniLM-L-6-v2``."""

    def __init__(self, model_name: str = MINILM_RERANKER_ID, device: str | None = None) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.model_name = model_name
        self.device = device or _select_device()
        self._torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name).to(self.device).eval()

    def score_pairs(
        self,
        query: str,
        passages: Sequence[str],
        *,
        batch_size: int = 32,
        max_length: int = 384,
    ) -> list[float]:
        """Score ``(query, passage)`` pairs and return sigmoid-scaled relevance in ``[0, 1]``."""
        if not passages:
            return []

        torch = self._torch
        scores: list[float] = []
        with torch.inference_mode():
            for start in range(0, len(passages), batch_size):
                batch_docs = list(passages[start : start + batch_size])
                encoded = self.tokenizer(
                    [query] * len(batch_docs),
                    batch_docs,
                    padding=True,
                    truncation=True,
                    max_length=max_length,
                    return_tensors="pt",
                ).to(self.device)
                logits = self.model(**encoded).logits.squeeze(-1)
                if logits.ndim == 0:
                    logits = logits.unsqueeze(0)
                probs = torch.sigmoid(logits).detach().cpu().tolist()
                scores.extend(float(p) for p in probs)
        return scores


def get_pubmedbert_embedder() -> PubMedBERTEmbedder | None:
    """Return cached PubMedBERTEmbedder if torch/transformers are available, else None."""
    global _EMBEDDER_SINGLETON
    if not transformers_available():
        return None
    if _EMBEDDER_SINGLETON is None:
        try:
            _EMBEDDER_SINGLETON = PubMedBERTEmbedder()
        except Exception as exc:  # pragma: no cover - defensive offline fallback
            logger.warning("Failed to initialize PubMedBERTEmbedder: %s", exc)
            return None
    return _EMBEDDER_SINGLETON


def get_minilm_cross_encoder() -> MiniLMCrossEncoder | None:
    """Return cached MiniLMCrossEncoder if torch/transformers are available, else None."""
    global _CROSS_ENCODER_SINGLETON
    if not transformers_available():
        return None
    if _CROSS_ENCODER_SINGLETON is None:
        try:
            _CROSS_ENCODER_SINGLETON = MiniLMCrossEncoder()
        except Exception as exc:  # pragma: no cover - defensive offline fallback
            logger.warning("Failed to initialize MiniLMCrossEncoder: %s", exc)
            return None
    return _CROSS_ENCODER_SINGLETON


class RidgeSemanticBridge:
    """Compact Hashing+TF-IDF -> PubMedBERT Ridge projector (< 1.2 MiB) for CPU-only CI."""

    def __init__(
        self,
        *,
        n_word_features: int = 512,
        n_char_features: int = 256,
        alpha: float = 2.0,
    ) -> None:
        self.n_word_features = n_word_features
        self.n_char_features = n_char_features
        self.alpha = alpha
        self.word_hasher = HashingVectorizer(
            n_features=n_word_features,
            ngram_range=(1, 2),
            alternate_sign=False,
            norm=None,
            lowercase=True,
        )
        self.char_hasher = HashingVectorizer(
            n_features=n_char_features,
            analyzer="char_wb",
            ngram_range=(3, 5),
            alternate_sign=False,
            norm=None,
            lowercase=True,
        )
        self.word_tfidf = TfidfTransformer(sublinear_tf=True)
        self.char_tfidf = TfidfTransformer(sublinear_tf=True)
        self.weight: np.ndarray = np.empty((0, 0), dtype=np.float32)
        self.bias: np.ndarray = np.empty((0,), dtype=np.float32)

    def _featurize(self, texts: Sequence[str], *, fit: bool = False) -> np.ndarray:
        w_counts = self.word_hasher.transform(texts)
        c_counts = self.char_hasher.transform(texts)
        if fit:
            w_mat = self.word_tfidf.fit_transform(w_counts)
            c_mat = self.char_tfidf.fit_transform(c_counts)
        else:
            w_mat = self.word_tfidf.transform(w_counts)
            c_mat = self.char_tfidf.transform(c_counts)
        feat = np.hstack([w_mat.toarray() * 1.15, c_mat.toarray() * 0.85]).astype(np.float32)
        return normalize(feat, norm="l2", axis=1).astype(np.float32)

    def fit(self, texts: Sequence[str], target_embeddings: np.ndarray) -> "RidgeSemanticBridge":
        """Fit linear Ridge mapping from sparse hashed TF-IDF features to PubMedBERT space."""
        x = self._featurize(texts, fit=True)
        reg = Ridge(alpha=self.alpha, fit_intercept=True, random_state=42)
        reg.fit(x, target_embeddings.astype(np.float32))
        self.weight = reg.coef_.T.astype(np.float32)  # (n_features, 768)
        self.bias = reg.intercept_.astype(np.float32)  # (768,)
        return self

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """Project unseen queries or passages into L2-normalized 768-dim PubMedBERT space."""
        x = self._featurize(texts, fit=False)
        proj = x @ self.weight + self.bias
        return normalize(proj, norm="l2", axis=1).astype(np.float32)

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            target,
            n_word_features=np.array([self.n_word_features], dtype=np.int32),
            n_char_features=np.array([self.n_char_features], dtype=np.int32),
            word_idf=self.word_tfidf.idf_.astype(np.float32),
            char_idf=self.char_tfidf.idf_.astype(np.float32),
            weight_fp16=self.weight.astype(np.float16),
            bias_fp32=self.bias.astype(np.float32),
        )
        return target

    @classmethod
    def load(cls, path: str | Path) -> "RidgeSemanticBridge":
        data = np.load(Path(path), allow_pickle=False)
        bridge = cls(
            n_word_features=int(data["n_word_features"][0]),
            n_char_features=int(data["n_char_features"][0]),
        )
        bridge.word_tfidf.idf_ = data["word_idf"].astype(np.float64)
        bridge.char_tfidf.idf_ = data["char_idf"].astype(np.float64)
        # Set sklearn diagonal matrix attributes expected by TfidfTransformer.transform
        import scipy.sparse as sp

        n_w = len(bridge.word_tfidf.idf_)
        n_c = len(bridge.char_tfidf.idf_)
        bridge.word_tfidf._idf_diag = sp.diags(bridge.word_tfidf.idf_, offsets=0, shape=(n_w, n_w), format="csr")
        bridge.char_tfidf._idf_diag = sp.diags(bridge.char_tfidf.idf_, offsets=0, shape=(n_c, n_c), format="csr")
        bridge.weight = data["weight_fp16"].astype(np.float32)
        bridge.bias = data["bias_fp32"].astype(np.float32)
        return bridge


def save_sharded_embeddings(
    chunk_ids: Sequence[str],
    embeddings: np.ndarray,
    data_dir: str | Path | None = None,
    *,
    num_shards: int = 2,
) -> list[Path]:
    """Persist L2-normalized FP16 embeddings in compact shards (< 1.6 MiB each)."""
    out_dir = resolve_data_dir(data_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    n = len(chunk_ids)
    shard_size = math.ceil(n / num_shards)
    paths: list[Path] = []
    emb_fp16 = embeddings.astype(np.float16)

    for idx in range(num_shards):
        start = idx * shard_size
        end = min(n, (idx + 1) * shard_size)
        shard_path = out_dir / f"pubmedbert_emb_part{idx + 1}.npz"
        np.savez_compressed(
            shard_path,
            chunk_ids=np.array(chunk_ids[start:end], dtype=str),
            embeddings=emb_fp16[start:end],
        )
        paths.append(shard_path)
    return paths


def load_precomputed_embeddings(data_dir: str | Path | None = None) -> tuple[dict[str, np.ndarray], RidgeSemanticBridge | None]:
    """Load precomputed PubMedBERT FP16 shards and optional Ridge semantic query projector."""
    d_dir = resolve_data_dir(data_dir)
    shard_paths = sorted(d_dir.glob("pubmedbert_emb_part*.npz"))
    emb_map: dict[str, np.ndarray] = {}
    for spath in shard_paths:
        arr = np.load(spath, allow_pickle=False)
        cids = arr["chunk_ids"].tolist()
        vecs = arr["embeddings"].astype(np.float32)
        for cid, vec in zip(cids, vecs):
            emb_map[str(cid)] = vec

    bridge: RidgeSemanticBridge | None = None
    bridge_path = d_dir / "pubmedbert_ridge_proj.npz"
    if bridge_path.exists():
        bridge = RidgeSemanticBridge.load(bridge_path)
    return emb_map, bridge


def compute_colbert_maxsim(
    query: str,
    doc_text: str,
    *,
    embedder: PubMedBERTEmbedder | None = None,
    query_token_cache: tuple[list[str], np.ndarray] | None = None,
    max_highlights: int = 6,
) -> tuple[float, list[str]]:
    """Compute ColBERT-style token MaxSim score and aligned tokens.

    Uses real PubMedBERT token embeddings when ``embedder`` is available,
    and falls back to biomedical subword + character-trigram MaxSim on CPU-only CI.
    """
    if embedder is not None:
        if query_token_cache is not None:
            q_toks, q_vecs = query_token_cache
        else:
            q_toks, q_vecs = embedder.encode_tokens(query, max_length=96)
        d_toks, d_vecs = embedder.encode_tokens(doc_text, max_length=256)
        if len(q_toks) == 0 or len(d_toks) == 0:
            return 0.0, []
        sim_matrix = q_vecs @ d_vecs.T  # (|Q|, |D|)
        max_per_q = sim_matrix.max(axis=1)
        best_d_idx = sim_matrix.argmax(axis=1)
        score = float(np.mean(max_per_q))

        # Collect informative matched tokens (skip punctuation / tiny stopwords)
        highlights: list[str] = []
        seen: set[str] = set()
        order = np.argsort(-max_per_q)
        for qi in order:
            qt = q_toks[int(qi)]
            dt = d_toks[int(best_d_idx[int(qi)])]
            if len(qt) < 3 or not any(ch.isalnum() for ch in qt):
                continue
            if float(max_per_q[int(qi)]) < 0.58:
                continue
            label = dt if qt.lower() == dt.lower() else f"{qt}~{dt}"
            low = label.lower()
            if low not in seen:
                seen.add(low)
                highlights.append(label)
            if len(highlights) >= max_highlights:
                break
        return float(max(0.0, min(1.0, score))), highlights

    # Deterministic CPU fallback: token + char-trigram cosine MaxSim
    q_toks = tokenize_biomedical(query, include_subtokens=False, remove_stopwords=True)
    d_toks = tokenize_biomedical(doc_text, include_subtokens=False, remove_stopwords=True)
    if not q_toks or not d_toks:
        return 0.0, []

    def _trigrams(tok: str) -> set[str]:
        padded = f"^{tok}$"
        if len(padded) <= 3:
            return {padded}
        return {padded[i : i + 3] for i in range(len(padded) - 2)}

    d_tris = [_trigrams(dt) for dt in d_toks]
    max_sims: list[tuple[float, str, str]] = []
    for qt in q_toks:
        q_tri = _trigrams(qt)
        best_sim = 0.0
        best_dt = ""
        for dt, d_tri in zip(d_toks, d_tris):
            if qt == dt:
                sim = 1.0
            else:
                inter = len(q_tri & d_tri)
                sim = inter / math.sqrt(len(q_tri) * len(d_tri)) if inter else 0.0
            if sim > best_sim:
                best_sim = sim
                best_dt = dt
        max_sims.append((best_sim, qt, best_dt))

    score = sum(s for s, _, _ in max_sims) / len(max_sims)
    highlights: list[str] = []
    seen_hl: set[str] = set()
    for sim, qt, dt in sorted(max_sims, key=lambda x: x[0], reverse=True):
        if sim < 0.55 or len(qt) < 3:
            continue
        label = dt if qt == dt else f"{qt}~{dt}"
        if label not in seen_hl:
            seen_hl.add(label)
            highlights.append(label)
        if len(highlights) >= max_highlights:
            break
    return float(max(0.0, min(1.0, score))), highlights


def build_and_save_pubmedbert_artifacts(
    chunks: Sequence[DocumentChunk],
    data_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Encode all chunks with PubMedBERT on GPU/CPU, save FP16 shards + Ridge CPU bridge."""
    embedder = get_pubmedbert_embedder()
    if embedder is None:
        raise RuntimeError("PyTorch and transformers are required to build PubMedBERT embeddings.")

    texts = [f"{c.title}. {c.text}".strip() for c in chunks]
    chunk_ids = [c.chunk_id for c in chunks]
    embeddings = embedder.encode(texts, batch_size=64)

    shard_paths = save_sharded_embeddings(chunk_ids, embeddings, data_dir=data_dir, num_shards=2)
    bridge = RidgeSemanticBridge().fit(texts, embeddings)
    bridge_path = bridge.save(resolve_data_dir(data_dir) / "pubmedbert_ridge_proj.npz")

    return {
        "chunks": len(chunks),
        "dim": int(embeddings.shape[1]),
        "device": embedder.device,
        "shards": [(str(p), round(p.stat().st_size / (1024 * 1024), 3)) for p in shard_paths],
        "bridge": (str(bridge_path), round(bridge_path.stat().st_size / (1024 * 1024), 3)),
    }
