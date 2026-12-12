# SciRAG v2.0

**Biomedical Neural RAG & NLI Claim Verification Studio**

[![CI](https://github.com/saqer-am/scirag/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/saqer-am/scirag/actions/workflows/ci.yml)
[![Retrieval](https://img.shields.io/badge/Retrieval-PubMedBERT%20%2B%20ColBERT%20MaxSim%20%2B%20MiniLM-2b4ca8?style=flat-square)](#key-capabilities)
[![Verification](https://img.shields.io/badge/NLI-DeBERTa--v3%20%2B%20Abstention%20Gate-4c45ad?style=flat-square)](#key-capabilities)
[![License: MIT](https://img.shields.io/badge/License-MIT-1e293b?style=flat-square)](./LICENSE)

`scirag` combines live multi-batch **NCBI PubMed (`WebEnv`)**, **Europe PMC**, and **ClinicalTrials.gov v2** retrieval with a reproducible **512-article real PubMed benchmark** (`1,522` section-tagged chunks across 8 clinical and structural biology domains). It preserves exact biomedical identifiers (`TCMDC-135051`, `PfCLK3`, `EGFR C797S`, `CYP2C19*2`, `HLA-B*57:01`, `DPYD*2A`, `rs4149056`, `NCT02296125`) through neural retrieval, cross-encoder reranking, and `DeBERTa-v3` atomic-claim verification, with a precomputed FP16 sharded + Ridge bridge so CPU-only environments run cleanly without GPU dependencies.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./docs/assets/studio-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="./docs/assets/studio-light.png">
  <img alt="SciRAG v2.0 Biomedical Evidence Studio" src="./docs/assets/studio-dark.png" width="100%">
</picture>

<details>
<summary>Interactive Benchmarks Workspace Preview (100-Query 5-Mode Ablation)</summary>

![SciRAG v2.0 — Interactive Benchmarks Workspace](./docs/assets/benchmarks-dark.png)

</details>

---

## Architecture

```mermaid
flowchart LR
    Docs["512 Real PubMed Articles (.jsonl.gz / XML / MD)"] --> Ingest["Section-Aware Chunker + Bio Tokenizer"]
    Ingest --> BM25["Okapi Bio-BM25 Index"]
    Ingest --> Dense["NeuML/pubmedbert-base-embeddings (FP16 Shards + Ridge Bridge)"]
    Query["Biomedical Query"] --> BM25
    Query --> Dense
    BM25 --> RRF["Stage 2: Weighted Reciprocal Rank Fusion"]
    Dense --> RRF
    RRF --> Rerank["Stage 3: ColBERT MaxSim + MiniLM Cross-Encoder"]
    Rerank --> Gen["Citation-Constrained Synthesizer"]
    Gen --> Gate{"Threshold-calibrated abstention gate"}
    Gate -- "Missing evidence or low coverage" --> Abstain["INSUFFICIENT_EVIDENCE"]
    Gate -- "Evidence checks pass" --> NLI["Atomic claim NLI + inter-study contradiction detection"]
    NLI -- "No supported claims" --> Abstain
    NLI -- "Supported claims" --> Out["GroundedAnswer + Audit Trail + Workbench UI"]
```

---

## 100-Query Real PubMed Ablation Benchmark (RTX 5070 Ti GPU)

Evaluated on the **512-article real PubMed corpus** ([pubmed_real_corpus.jsonl.gz](data/pubmed_real_corpus.jsonl.gz), `1,522` chunks across 8 domains: *Plasmodium* kinases & resistance, cardiac sarcomere modulators, JAK/STAT selectivity & safety, EGFR/KRAS G12C resistance, CDK2/CDK4/6/AKT precision oncology, Class A GPCR activation, CPIC clinical pharmacogenomics, and conflicting clinical trials) and **100 real-PMID benchmark queries** ([benchmark_qa_100.jsonl](data/benchmark_qa_100.jsonl)):
- `30` **Paraphrase & Mechanistic Semantic** queries (avoiding exact title tokens)
- `30` **Exact Identifier / Mutation / Allele Disambiguation** queries (`C797S` vs `T790M`, `DPYD*2A`, `rs4149056`, `JAK2V617F`, `NCT05186818`)
- `15` **Clinical Contradiction / Multi-Trial Comparison** queries (`TAILOR-PCI` vs `POPular Genetics`, `GALACTIC-HF` vs `EXPLORER-HCM`, `ORAL Surveillance` vs `TYK2`, `SLCO1B1` discordant cohorts)
- `25` **Adversarial Unanswerable / Fabricated ID / Out-of-Corpus Trap** queries (`XZ-9901`, `W1815X`, `Q999Z`, `SOLOIST-WHF`, `remdesivir`, `lecanemab`)

| Mode | Recall@5 | MRR@10 | nDCG@10 | Citation Prec. | Hallucination Rate | Abstention F1 | Mean Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `BM25-Only` | 0.909 | 0.907 | 0.893 | 0.496 | 0.504 | 0.000 | 8.40 |
| `PubMedBERT Dense-Only` | 0.833 | 0.746 | 0.749 | 0.422 | 0.578 | 0.000 | 31.75 |
| `Hybrid RRF` | 0.940 | 0.891 | 0.882 | 0.468 | 0.532 | 0.000 | 29.73 |
| `Hybrid RRF + MaxSim + MiniLM` | 0.933 | 0.906 | 0.891 | 0.494 | 0.506 | 0.000 | 296.89 |
| **`Full Pipeline (+ DeBERTa NLI + Gate)`** | **0.933** | **0.906** | **0.891** | **0.693** | **0.307** | **0.926** | **210.47** |

![SciRAG v2.0 100-Query Real PubMed Ablation Benchmark](benchmarks/ablation_chart.svg)

![SciRAG Rank-Shift Diagnostic](benchmarks/rank_shift_diagnostic.svg)

See raw measured metrics in [benchmarks/latest_ablation.json](benchmarks/latest_ablation.json).

---

## Key Capabilities

- **3-Stage Neural Retrieval (`scirag.neural_retrieval`, `scirag.retrieval`)**:
  - **Stage 1 Dense Bi-Encoder (`NeuML/pubmedbert-base-embeddings`)**: L2-normalized 768-dim FP16 chunk embeddings stored across compact `< 1.1 MiB` shards (`pubmedbert_emb_part1.npz`, `pubmedbert_emb_part2.npz`) with a `HashingVectorizer + Ridge` semantic bridge (`pubmedbert_ridge_proj.npz`) for CPU-only CI environments.
  - **Stage 2 Weighted RRF**: Fuses Okapi Bio-BM25 and PubMedBERT dense similarity while recording per-passage channel ranks (`bm25_rank`, `dense_rank`, `rrf_score`, `rerank_rank`, `delta_rank`).
  - **Stage 3 Late Interaction & Cross-Attention**: `cross-encoder/ms-marco-MiniLM-L-6-v2` + `ColBERT`-style token `MaxSim` alignment with matched token highlighting.
- **DeBERTa-v3 NLI & Contradiction Verifier (`scirag.nli_verifier`, `scirag.verifier`)**:
  - Splits claims into atomic clauses and scores `(premise_window, clause)` via `cross-encoder/nli-deberta-v3-small` (`P_entailment`, `P_neutral`, `P_contradiction`) alongside strict bio-identifier and numeric verification.
  - **Inter-Study Contradiction Detection**: Evaluates distinct cited PMIDs on overlapping clinical/experimental topics and emits `CONFLICTING_EVIDENCE` with side-by-side PMID claims when studies diverge.
  - **Threshold-calibrated abstention gate** checks up to ten retrieved passages for the query's biomedical identifiers, drug and disease terms, and specific clinical premises. By default, at least 25% of salient query terms must match. The minimum falls to 15% when the leading passage has dense similarity of at least 0.65. Reranked results also require a top score of at least 0.24. Failed checks or zero supported claims produce `INSUFFICIENT_EVIDENCE`. These thresholds are configurable heuristics with no statistical coverage guarantee.
- **Interactive Biomedical Evidence & Citation Audit Workbench (`src/scirag/web/index.html`, `scirag.api`)**:
  - Responsive light/dark UI served at `GET /` with one-click showcase presets, live rank-shift attribution table, sentence-level NLI probability meters, clickable PubMed links, and embedded 5-mode ablation summary cards.

---

## Installation & Quickstart

```bash
pip install -e ".[dev]"
```

For a wheel installation, set `SCIRAG_HOME` to the directory containing `data/` and `benchmarks/`. The API and CLI look for `data/pubmed_real_corpus.jsonl.gz` there, then in the working directory, then in the source checkout. The Docker image sets `SCIRAG_HOME=/app`.

### Launch the Evidence Audit Workbench UI & API

```bash
uvicorn scirag.api:app --host 0.0.0.0 --port 8000
```

Open `http://localhost:8000/` in a browser for the interactive Workbench UI, or query REST endpoints directly:
- `GET /` — Interactive Biomedical Evidence & Citation Audit Workbench
- `GET /healthz` — Service status, `corpus_loaded`, document and chunk counts, and the active `dense_backend`, `rerank_backend` and `nli_backend`
- `GET /v1/corpus/stats` — Domain breakdown and corpus year range
- `GET /v1/benchmark/summary` — 5-mode ablation benchmark summary
- `POST /v1/query` — Grounded QA + rank-shift attribution + NLI audit
- `POST /v1/verify-claim` — Retrieve local evidence using the claim text or restrict the audit to a supplied PMID
- `POST /v1/ingest` — Dynamic PubMed XML / Europe PMC XML / Markdown / JSONL ingestion
- `GET /v1/evaluate` — Live 5-mode ablation execution

### CLI Usage

```bash
# Ask a grounded question with full JSON audit output
scirag ask "Which EGFR C797S mutation causes resistance to first-line osimertinib in FLAURA NCT02296125?" --json

# Check abstention for an identifier missing from the corpus
scirag ask "What is the biochemical IC50 of XZ-9901 against PfCLK3?"

# Run the 5-mode ablation suite on the 100-QA real PubMed benchmark
scirag benchmark --out-dir benchmarks
```

### Python API

```python
from scirag.pipeline import SciRAGPipeline

pipeline = SciRAGPipeline.from_corpus(["data/pubmed_real_corpus.jsonl.gz"])
result = pipeline.query(
    "In the FLAURA ctDNA analysis (NCT02296125), what frequencies of MET amplification and EGFR C797S occurred on first-line osimertinib without T790M?",
    mode="hybrid_rerank",
)
print(result.status, result.citations)
print(result.answer)
```

### Docker

```bash
docker build -t scirag:2.0.0 .
docker run -p 8000:8000 scirag:2.0.0
```

---

## Testing

```bash
pytest -q
```

The 69 unit and integration tests cover ingestion, retrieval, claim verification, API and CLI behaviour, and the 100-query ablation benchmark. The suite runs without a GPU.

## License

MIT License — see [LICENSE](LICENSE).

---

[github.com/saqer-am](https://github.com/saqer-am)
