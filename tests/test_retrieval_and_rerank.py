"""Tests for Bio-BM25, PubMedBERT dense shards/Ridge bridge, RRF fusion, ColBERT MaxSim, and Cross-Encoder reranking."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from scirag.ingest import ingest_corpus
from scirag.neural_retrieval import compute_colbert_maxsim, load_precomputed_embeddings
from scirag.retrieval import (
    BM25Index,
    CrossEncoderReranker,
    DenseVectorIndex,
    HybridRetriever,
    reciprocal_rank_fusion,
)
from scirag.schemas import DocumentChunk, RetrievedPassage

ROOT = Path(__file__).resolve().parents[1]
CORPUS_PATH = ROOT / "data" / "pubmed_real_corpus.jsonl.gz"
DATA_DIR = ROOT / "data"


def _load_chunks() -> list[DocumentChunk]:
    _, chunks = ingest_corpus([CORPUS_PATH])
    return chunks


def test_bm25_exact_identifier_retrieval_real_pubmed() -> None:
    chunks = _load_chunks()
    bm25 = BM25Index().build(chunks)
    hits = bm25.search("TCMDC-135051 PfCLK3 Cys368 covalent malaria", top_k=3)
    assert hits[0].chunk.pmid in {"39441986", "32787140"}
    assert hits[0].rank == 1
    assert "bm25" in hits[0].channel_scores


def test_precomputed_pubmedbert_shards_and_ridge_bridge() -> None:
    chunks = _load_chunks()
    emb_map, bridge = load_precomputed_embeddings(DATA_DIR)
    assert len(emb_map) == len(chunks)
    assert bridge is not None

    dense = DenseVectorIndex().build(chunks)
    assert dense._active_backend in {"pubmedbert", "pubmedbert_ridge"}
    norms = np.linalg.norm(dense._doc_matrix, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-2)

    hits = dense.search("fluoropyrimidine germline DPD enzyme deficiency toxicity dose reduction", top_k=5)
    assert len(hits) == 5
    assert any(
        "dpyd" in f"{h.chunk.title} {h.chunk.text}".lower()
        or "fluoropyrimidine" in f"{h.chunk.title} {h.chunk.text}".lower()
        or "dihydropyrimidine" in f"{h.chunk.title} {h.chunk.text}".lower()
        for h in hits
    )


def test_dense_lsa_fallback_on_small_synthetic_corpus() -> None:
    tiny = [
        DocumentChunk(chunk_id="PMID:1#c_0", pmid="1", text="PfCLK3 malarial RNA splicing kinase inhibitor.", char_start=0, char_end=47),
        DocumentChunk(chunk_id="PMID:2#c_0", pmid="2", text="SLCO1B1 statin skeletal muscle myopathy transporter.", char_start=0, char_end=52),
        DocumentChunk(chunk_id="PMID:3#c_0", pmid="3", text="ADRB2 Gs protein outward transmembrane helix 6 swing.", char_start=0, char_end=53),
    ]
    dense = DenseVectorIndex(n_components=2, use_neural="never").build(tiny)
    assert dense._active_backend == "lsa"
    hits = dense.search("statin transporter muscle myopathy", top_k=2)
    assert hits[0].chunk.pmid == "2"


def test_custom_embedder_protocol_hook() -> None:
    class DummyEmbedder:
        def encode(self, texts: list[str]) -> np.ndarray:
            out = []
            for t in texts:
                vec = np.array([1.0 if "jak1" in t.lower() else 0.1, 1.0 if "3sn6" in t.lower() else 0.1])
                out.append(vec)
            return np.asarray(out, dtype=np.float32)

    chunks = [
        DocumentChunk(chunk_id="PMID:1#c_0", pmid="1", text="JAK1 selective inhibitor", char_start=0, char_end=24),
        DocumentChunk(chunk_id="PMID:2#c_0", pmid="2", text="ADRB2 3SN6 crystal", char_start=0, char_end=18),
    ]
    dense = DenseVectorIndex(embedder=DummyEmbedder()).build(chunks)
    hits = dense.search("JAK1", top_k=2)
    assert hits[0].chunk.pmid == "1"


def test_reciprocal_rank_fusion_combines_channels_and_ranks() -> None:
    c1 = DocumentChunk(chunk_id="PMID:1#c_0", pmid="1", text="alpha", char_start=0, char_end=5)
    c2 = DocumentChunk(chunk_id="PMID:2#c_0", pmid="2", text="beta", char_start=0, char_end=4)
    c3 = DocumentChunk(chunk_id="PMID:3#c_0", pmid="3", text="gamma", char_start=0, char_end=5)

    list_a = [
        RetrievedPassage(chunk=c1, score=10.0, rank=1, channel_scores={"bm25": 10.0}, bm25_rank=1),
        RetrievedPassage(chunk=c2, score=5.0, rank=2, channel_scores={"bm25": 5.0}, bm25_rank=2),
    ]
    list_b = [
        RetrievedPassage(chunk=c2, score=0.9, rank=1, channel_scores={"dense": 0.9}, dense_rank=1),
        RetrievedPassage(chunk=c3, score=0.5, rank=2, channel_scores={"dense": 0.5}, dense_rank=2),
    ]
    fused = reciprocal_rank_fusion([list_a, list_b], k_rrf=60, weights=[1.0, 1.0], top_k=3)
    assert fused[0].chunk.chunk_id == "PMID:2#c_0"
    assert fused[0].bm25_rank == 2
    assert fused[0].dense_rank == 1
    assert fused[0].rrf_score is not None
    assert "bm25" in fused[0].channel_scores
    assert "dense" in fused[0].channel_scores
    assert "rrf" in fused[0].channel_scores


def test_colbert_maxsim_highlights_and_scoring() -> None:
    score, matched = compute_colbert_maxsim(
        "EGFR C797S acquired resistance to osimertinib",
        "Osimertinib resistance frequently involves MET amplification and the EGFR C797S mutation.",
        embedder=None,
    )
    assert 0.3 <= score <= 1.0
    low_matched = [m.lower() for m in matched]
    assert any("egfr" in m or "c797s" in m or "osimertinib" in m for m in low_matched)


def test_reranker_disambiguates_lookalike_identifiers_real_pubmed() -> None:
    chunks = _load_chunks()
    retriever = HybridRetriever().fit(chunks)

    # Fedratinib JAK2V617F
    res_jak2 = retriever.retrieve("fedratinib IC50 JAK2V617F JAKARTA myelofibrosis", mode="hybrid_rerank", top_k=3)
    assert res_jak2[0].chunk.pmid == "32343799"
    assert res_jak2[0].rerank_rank == 1
    assert res_jak2[0].maxsim_score is not None

    # DPYD*2A rs3918290 vs SLCO1B1 rs4149056
    res_dpyd = retriever.retrieve("DPYD*2A rs3918290 c.2846A>T fluoropyrimidine NCT02324452", mode="hybrid_rerank", top_k=3)
    assert res_dpyd[0].chunk.pmid == "30348537"

    res_slco = retriever.retrieve("SLCO1B1 c.521T>C rs4149056 simvastatin acid AUC", mode="hybrid_rerank", top_k=3)
    assert res_slco[0].chunk.pmid == "35652242"

    # SEQUOIA-HCM vs GALACTIC-HF
    res_seq = retriever.retrieve("aficamten SEQUOIA-HCM NCT05186818 peak oxygen uptake", mode="hybrid_rerank", top_k=3)
    assert any(h.chunk.pmid == "38739079" for h in res_seq)


def test_cross_encoder_reranker_direct_scoring_and_rank_delta() -> None:
    c_exact = DocumentChunk(
        chunk_id="PMID:10#c_0",
        pmid="10",
        title="ADRB2 3SN6",
        section="RESULTS",
        text="In PDB 3SN6, TM6 swings outward by 14 A relative to inactive 2RH1.",
        char_start=0,
        char_end=66,
        bio_entities=["ADRB2", "3SN6", "2RH1"],
    )
    c_wrong = DocumentChunk(
        chunk_id="PMID:11#c_0",
        pmid="11",
        title="A2AR 5G53",
        section="METHODS",
        text="In PDB 5G53, TM6 swings outward by 14 A relative to inactive 4EIY.",
        char_start=0,
        char_end=66,
        bio_entities=["A2AR", "5G53", "4EIY"],
    )

    reranker = CrossEncoderReranker(use_neural=False)
    reranked = reranker.rerank(
        "ADRB2 PDB 3SN6 TM6 outward swing",
        [
            RetrievedPassage(chunk=c_wrong, score=0.5, rank=1, channel_scores={"rrf": 0.5}),
            RetrievedPassage(chunk=c_exact, score=0.4, rank=2, channel_scores={"rrf": 0.4}),
        ],
        top_k=2,
    )
    assert reranked[0].chunk.pmid == "10"
    assert reranked[0].delta_rank == 1
    assert "rerank" in reranked[0].channel_scores
    assert "maxsim" in reranked[0].channel_scores


def test_hybrid_retriever_invalid_mode_raises() -> None:
    chunks = _load_chunks()
    retriever = HybridRetriever().fit(chunks)
    try:
        retriever.retrieve("PfCLK3", mode="unknown_mode")
    except ValueError as exc:
        assert "Unsupported retrieval mode" in str(exc)
    else:
        raise AssertionError("Expected ValueError for unsupported mode")
