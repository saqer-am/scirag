# SciRAG

**Hybrid Biomedical Retrieval-Augmented Generation with Interaction Cross-Reranking, Sentence-Level Citation Verification, and Deterministic Abstention.**

`scirag` is a zero-network, reproducible scientific RAG engine built for high-precision biomedical literature QA. It preserves exact compound, gene, star-allele, HLA, HGVS, rsID, and PDB identifiers across tokenization, sparse Okapi Bio-BM25, dense LSA vector retrieval, Reciprocal Rank Fusion (RRF), interaction cross-reranking, and sentence-level claim auditing.

---

## Architecture

```mermaid
flowchart LR
    Docs["PubMed / Europe PMC XML / Markdown / JSONL"] --> Ingest["Section-Aware Chunker + Bio Tokenizer"]
    Ingest --> BM25["Okapi Bio-BM25 Index"]
    Ingest --> Dense["TF-IDF + TruncatedSVD LSA Index"]
    Query["Biomedical Query"] --> BM25
    Query --> Dense
    BM25 --> RRF["Weighted Reciprocal Rank Fusion"]
    Dense --> RRF
    RRF --> Rerank["Interaction Cross-Reranker"]
    Rerank --> Gate{"Deterministic Abstention Gate"}
    Gate -- "Out-of-Corpus / Low Coverage" --> Abstain["INSUFFICIENT_EVIDENCE"]
    Gate -- "Verified Context" --> Gen["Citation-Constrained Synthesizer"]
    Gen --> Verifier["Sentence-Level Citation Verifier"]
    Verifier --> Out["GroundedAnswer + Audit Trail"]
```

---

## 60-Query Biomedical Ablation Benchmark

Evaluated completely offline on the bundled 40-document corpus ([biomed_corpus_40.jsonl](data/corpus_sample/biomed_corpus_40.jsonl)) across 5 biomedical domains (*PfCLK3* antimalarials, cardiac myosin modulators, precision oncology kinase selectivity, Class A GPCR activation, and clinical pharmacogenomics) and 60 benchmark queries ([benchmark_qa_60.jsonl](data/benchmark_qa_60.jsonl): 45 answerable queries including lookalike ID traps & multi-hop paraphrases + 15 unanswerable/unpublished/fabricated traps).

| Mode | Recall@5 | MRR@10 | nDCG@10 | Citation Prec. | Hallucination Rate | Abstention F1 | Mean Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Dense-Only` | 1.000 | 0.978 | 0.974 | 0.608 | 0.393 | 0.000 | 6.09 |
| `BM25-Only` | 0.994 | 0.989 | 0.978 | 0.613 | 0.387 | 0.000 | 2.53 |
| `Hybrid RRF` | 0.994 | 0.989 | 0.982 | 0.619 | 0.381 | 0.000 | 7.12 |
| **`Hybrid RRF + Reranker + Gate`** | **0.994** | **0.989** | **0.982** | **0.798** | **0.203** | **1.000** | **27.42** |

![SciRAG 60-Query Biomedical Ablation Benchmark](benchmarks/ablation_chart.svg)

See raw measured metrics in [benchmarks/latest_ablation.json](benchmarks/latest_ablation.json).

---

## Key Features

- **Biomedical Identifier-Preserving Tokenizer (`scirag.tokenizer`)**: Keeps structured tokens intact (`TCMDC-135051`, `PfCLK3`, `JAK1`, `JAK2`, `CYP2C19*2`, `HLA-B*57:01`, `p.Val600Glu`, `rs4244285`, `5N69`, `3SN6`, `4EIY`) alongside lowercased sub-tokens while stripping English stopwords.
- **Multi-Format Section-Aware Ingestion (`scirag.ingest`)**: Parses PubMed E-utilities XML, Europe PMC search/JATS XML, Markdown, and JSONL into overlapping section-tagged chunks (`ABSTRACT`, `METHODS`, `RESULTS`, `DISCUSSION`) with exact character spans (`section_text[char_start:char_end] == chunk.text`).
- **Dual-Channel Retrieval + RRF + Reranker (`scirag.retrieval`)**: First-principles numpy Okapi BM25 + scikit-learn word/char TF-IDF & `TruncatedSVD` LSA dense index (with optional `SentenceTransformerEmbedder` hook), weighted Reciprocal Rank Fusion, and interaction cross-reranking over exact bio-IDs, ordered bigrams, numeric measurements, and section priors.
- **Sentence-Level Citation Verifier & Abstention Gate (`scirag.verifier`)**: Verifies every sentence carries a valid `[PMID:xxxx#c_i]` tag, checks all biomedical identifiers and numbers against cited passages, and deterministically abstains (`INSUFFICIENT_EVIDENCE`) on out-of-corpus or unpublished-premise traps.
- **FastAPI Service & CLI (`scirag.api`, `scirag.cli`)**: Production REST endpoints (`/healthz`, `/v1/ingest`, `/v1/query`, `/v1/evaluate`) and CLI subcommands (`ingest`, `ask`, `benchmark`).

---

## Installation & Quickstart

```bash
pip install -e ".[dev]"
```

### CLI Usage

```bash
# Ask a grounded question
scirag ask "What is the cellular selectivity of upadacitinib for JAK1 over JAK2?"

# Test deterministic abstention on an out-of-corpus trap
scirag ask "What is the biochemical IC50 of ZXR-9041 against PfCLK3?"

# Run the 4-mode ablation benchmark and regenerate JSON + SVG
scirag benchmark --out-dir benchmarks
```

### Python API

```python
from scirag.pipeline import SciRAGPipeline

pipeline = SciRAGPipeline.from_corpus(["data/corpus_sample/biomed_corpus_40.jsonl"])
result = pipeline.query(
    "Compare TM6 displacement between active A2AR PDB 5G53 and inactive PDB 4EIY.",
    mode="hybrid_rerank",
)
print(result.status, result.citations)
print(result.answer)
```

### FastAPI Server

```bash
uvicorn scirag.api:app --host 0.0.0.0 --port 8000
```

### Docker

```bash
docker build -t scirag:1.0.0 .
docker run -p 8000:8000 scirag:1.0.0
```

---

## Testing

```bash
pytest -q
```

All 43 unit and integration tests execute 100% offline with zero external API keys or network calls required.

## License

MIT License — see [LICENSE](LICENSE).
