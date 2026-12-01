"""Pydantic v2 data contracts for scirag ingestion, retrieval, verification, and evaluation."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class DocumentRecord(BaseModel):
    """Normalized source document ingested from PubMed XML, Europe PMC XML, Markdown, or JSONL."""

    pmid: str = Field(..., description="Primary document identifier (e.g., PubMed ID or stable doc ID).")
    doi: str | None = Field(default=None, description="Digital Object Identifier if available.")
    title: str = Field(..., description="Document title.")
    abstract: str = Field(default="", description="Abstract text when present.")
    sections: dict[str, str] = Field(
        default_factory=dict,
        description="Mapping of normalized section names (ABSTRACT, METHODS, RESULTS, DISCUSSION) to text.",
    )
    authors: list[str] = Field(default_factory=list, description="Author names.")
    year: int | None = Field(default=None, description="Publication year.")
    journal: str | None = Field(default=None, description="Journal or source venue.")
    source: str = Field(default="jsonl", description="Source format tag (pubmed_xml, europepmc_xml, markdown, jsonl).")
    domain: str | None = Field(default=None, description="Optional biomedical domain label.")


class DocumentChunk(BaseModel):
    """Section-aware overlapping text chunk with exact character spans and biomedical identifiers."""

    chunk_id: str = Field(..., description="Unique chunk identifier formatted as PMID:<pmid>#c_<idx>.")
    pmid: str = Field(..., description="Parent document PMID or identifier.")
    doi: str | None = Field(default=None, description="Parent document DOI.")
    title: str = Field(default="", description="Parent document title.")
    section: str = Field(default="ABSTRACT", description="Normalized section label.")
    text: str = Field(..., description="Chunk text.")
    char_start: int = Field(..., ge=0, description="Start character offset within the section text.")
    char_end: int = Field(..., ge=0, description="End character offset within the section text.")
    token_count: int = Field(default=0, ge=0, description="Number of biomedical tokens in chunk.")
    bio_entities: list[str] = Field(default_factory=list, description="Extracted biomedical identifiers in chunk.")


class RetrievedPassage(BaseModel):
    """Retrieved passage with rank, final score, and per-channel rank/attribution scores."""

    chunk: DocumentChunk
    score: float = Field(..., description="Final ranking score for the selected retrieval mode.")
    rank: int = Field(..., ge=1, description="1-based rank in returned results.")
    channel_scores: dict[str, float] = Field(
        default_factory=dict,
        description="Scores from individual stages (bm25, dense, rrf, maxsim, rerank).",
    )
    bm25_rank: int | None = Field(default=None, description="1-based rank in BM25 channel.")
    dense_rank: int | None = Field(default=None, description="1-based rank in dense neural channel.")
    rrf_score: float | None = Field(default=None, description="Weighted Reciprocal Rank Fusion score.")
    rerank_rank: int | None = Field(default=None, description="1-based rank after neural reranking.")
    delta_rank: int | None = Field(default=None, description="Rank change from pre-rerank baseline to rerank (+ promoted).")
    maxsim_score: float | None = Field(default=None, description="ColBERT-style token MaxSim alignment score.")
    matched_tokens: list[str] = Field(default_factory=list, description="Top token alignments from MaxSim.")


class CitedClaim(BaseModel):
    """Sentence-level claim audit produced by the neural NLI & citation entailment verifier."""

    sentence: str
    citation_ids: list[str] = Field(default_factory=list)
    supported: bool
    entailment_score: float = Field(..., ge=0.0, le=1.0)
    matched_identifiers: list[str] = Field(default_factory=list)
    missing_identifiers: list[str] = Field(default_factory=list)
    reason: str = Field(default="")
    nli_entailment: float = Field(default=0.0, ge=0.0, le=1.0)
    nli_neutral: float = Field(default=0.0, ge=0.0, le=1.0)
    nli_contradiction: float = Field(default=0.0, ge=0.0, le=1.0)
    nli_label: str = Field(default="unknown")


class ContradictionPair(BaseModel):
    """Detected inter-study contradiction between two distinct PubMed studies."""

    pmid_a: str
    pmid_b: str
    chunk_id_a: str
    chunk_id_b: str
    claim_a: str
    claim_b: str
    contradiction_score: float = Field(..., ge=0.0, le=1.0)
    summary: str = Field(default="")


class VerificationVerdict(BaseModel):
    """Document-level verification summary, contradiction alerts, and conformal abstention decision."""

    status: Literal["GROUNDED", "PARTIALLY_SUPPORTED", "CONFLICTING_EVIDENCE", "INSUFFICIENT_EVIDENCE"]
    abstained: bool
    abstention_reason: str | None = None
    claim_verdicts: list[CitedClaim] = Field(default_factory=list)
    citation_precision: float = Field(..., ge=0.0, le=1.0)
    hallucination_rate: float = Field(..., ge=0.0, le=1.0)
    top_passage_confidence: float = Field(..., ge=0.0)
    contradictions: list[ContradictionPair] = Field(default_factory=list)
    nli_backend: str = Field(default="lexical")


class GroundedAnswer(BaseModel):
    """End-to-end RAG response containing answer text, citations, evidence, and verification."""

    query: str
    answer: str
    status: Literal["GROUNDED", "PARTIALLY_SUPPORTED", "CONFLICTING_EVIDENCE", "INSUFFICIENT_EVIDENCE"]
    abstained: bool
    citations: list[str] = Field(default_factory=list)
    retrieved_passages: list[RetrievedPassage] = Field(default_factory=list)
    verification: VerificationVerdict
    mode: str = Field(default="hybrid_rerank")
    latency_ms: float = Field(default=0.0, ge=0.0)
    contradictions: list[ContradictionPair] = Field(default_factory=list)


class BenchmarkExample(BaseModel):
    """Evaluation query with gold evidence PMIDs, expected entities/facts, and answerability label."""

    query_id: str
    query: str
    answerable: bool = True
    category: str = "general"
    gold_pmids: list[str] = Field(default_factory=list)
    expected_entities: list[str] = Field(default_factory=list)
    expected_facts: list[str] = Field(default_factory=list)
    notes: str | None = None


class EvalReport(BaseModel):
    """Aggregated retrieval, grounding, and abstention metrics for an ablation mode."""

    mode: str
    total_queries: int
    answerable_queries: int
    unanswerable_queries: int
    recall_at_5: float
    mrr_at_10: float
    ndcg_at_10: float
    citation_precision: float
    hallucination_rate: float
    abstention_f1: float
    abstention_precision: float
    abstention_recall: float
    mean_latency_ms: float
    contradiction_detection_rate: float = 0.0
    per_category: dict[str, dict[str, float]] = Field(default_factory=dict)
