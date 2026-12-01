"""Precompute PubMedBERT FP16 sharded embeddings and Ridge CPU bridge on GPU."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from scirag.ingest import ingest_corpus
from scirag.neural_retrieval import (
    RidgeSemanticBridge,
    build_and_save_pubmedbert_artifacts,
    get_pubmedbert_embedder,
    load_precomputed_embeddings,
)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    corpus_path = root / "data" / "pubmed_real_corpus.jsonl.gz"
    docs, chunks = ingest_corpus([corpus_path])
    print(f"Loaded {len(docs)} real articles -> {len(chunks)} chunks")

    summary = build_and_save_pubmedbert_artifacts(chunks, data_dir=root / "data")
    print(json.dumps(summary, indent=2))

    # Sanity-check shard sizes (< 1.6 MiB) and Ridge cosine fidelity
    for shard_str, size_mib in summary["shards"]:
        assert size_mib < 1.6, f"Shard {shard_str} exceeds 1.6 MiB: {size_mib}"
    assert summary["bridge"][1] < 1.6, f"Bridge exceeds 1.6 MiB: {summary['bridge'][1]}"

    emb_map, bridge = load_precomputed_embeddings(root / "data")
    assert len(emb_map) == len(chunks)
    assert bridge is not None

    embedder = get_pubmedbert_embedder()
    assert embedder is not None
    sample_queries = [
        "ATP-competitive PfCLK3 splicing kinase inhibitor in Plasmodium",
        "Allosteric cardiac myosin modulator for obstructive hypertrophic cardiomyopathy",
        "EGFR C797S resistance following osimertinib therapy",
        "CYP2C19 loss-of-function allele impact on clopidogrel antiplatelet response",
    ]
    q_true = embedder.encode(sample_queries)
    q_ridge = bridge.encode(sample_queries)
    cos = np.sum(q_true * q_ridge, axis=1)
    print(f"Ridge semantic query cosine vs live PubMedBERT: mean={cos.mean():.4f}, min={cos.min():.4f}")


if __name__ == "__main__":
    main()
