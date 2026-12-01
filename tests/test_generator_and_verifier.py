"""Tests for citation-constrained synthesis, hallucination trapping, and abstention gate."""

from __future__ import annotations

from pathlib import Path

from scirag.eval_harness import load_benchmark
from scirag.generator import ExtractiveGroundedSynthesizer
from scirag.pipeline import SciRAGPipeline
from scirag.schemas import DocumentChunk, RetrievedPassage
from scirag.verifier import CitationVerifier

ROOT = Path(__file__).resolve().parents[1]
CORPUS_PATH = ROOT / "data" / "corpus_sample" / "biomed_corpus_40.jsonl"
QA_PATH = ROOT / "data" / "benchmark_qa_60.jsonl"


def _sample_passage() -> RetrievedPassage:
    chunk = DocumentChunk(
        chunk_id="PMID:31484991#c_0",
        pmid="31484991",
        title="Validation of PfCLK3 inhibited by TCMDC-135051",
        section="ABSTRACT",
        text="TCMDC-135051 is an ATP-competitive inhibitor of PfCLK3 with an enzymatic IC50 of 40 nM.",
        char_start=0,
        char_end=88,
        bio_entities=["TCMDC-135051", "PfCLK3"],
    )
    return RetrievedPassage(chunk=chunk, score=0.92, rank=1, channel_scores={"rerank": 0.92})


def test_generator_emits_valid_citation_tags() -> None:
    gen = ExtractiveGroundedSynthesizer()
    passage = _sample_passage()
    out = gen.generate("What is the IC50 of TCMDC-135051 against PfCLK3?", [passage])
    assert "[PMID:31484991#c_0]" in out
    assert "40 nM" in out


def test_verifier_passes_grounded_claim() -> None:
    ver = CitationVerifier()
    passage = _sample_passage()
    ans = "TCMDC-135051 inhibits PfCLK3 with an IC50 of 40 nM. [PMID:31484991#c_0]"
    verdict = ver.verify("What is the IC50 of TCMDC-135051 against PfCLK3?", ans, [passage], enable_gate=True)
    assert verdict.status == "GROUNDED"
    assert not verdict.abstained
    assert verdict.citation_precision == 1.0
    assert verdict.hallucination_rate == 0.0


def test_verifier_traps_missing_or_fabricated_citation_tag() -> None:
    ver = CitationVerifier()
    passage = _sample_passage()

    v_missing = ver.verify("PfCLK3 IC50", "TCMDC-135051 inhibits PfCLK3 at 40 nM.", [passage], enable_gate=False)
    assert v_missing.hallucination_rate == 1.0
    assert v_missing.claim_verdicts[0].supported is False

    v_fake = ver.verify("PfCLK3 IC50", "TCMDC-135051 inhibits PfCLK3 at 40 nM. [PMID:999999#c_0]", [passage], enable_gate=False)
    assert v_fake.hallucination_rate == 1.0
    assert v_fake.claim_verdicts[0].supported is False


def test_verifier_traps_swapped_entity_and_swapped_number() -> None:
    ver = CitationVerifier()
    passage = _sample_passage()

    # Swapped target entity (PvCLK3 instead of PfCLK3)
    v_ent = ver.verify(
        "PfCLK3",
        "TCMDC-135051 inhibits PvCLK3 with an IC50 of 40 nM. [PMID:31484991#c_0]",
        [passage],
        enable_gate=False,
    )
    assert v_ent.claim_verdicts[0].supported is False
    assert "PvCLK3" in v_ent.claim_verdicts[0].missing_identifiers

    # Swapped numeric measurement (500 nM instead of 40 nM)
    v_num = ver.verify(
        "PfCLK3",
        "TCMDC-135051 inhibits PfCLK3 with an IC50 of 500 nM. [PMID:31484991#c_0]",
        [passage],
        enable_gate=False,
    )
    assert v_num.claim_verdicts[0].supported is False
    assert "500" in v_num.claim_verdicts[0].missing_identifiers


def test_pipeline_abstains_on_all_15_unanswerable_traps() -> None:
    pipeline = SciRAGPipeline.from_corpus([CORPUS_PATH])
    traps = [q for q in load_benchmark(QA_PATH) if not q.answerable]
    assert len(traps) == 15
    for q in traps:
        ans = pipeline.query(q.query, mode="hybrid_rerank", enable_gate=True)
        assert ans.abstained is True, f"Failed to abstain on {q.query_id}: {q.query}"
        assert ans.status == "INSUFFICIENT_EVIDENCE"
        assert ans.citations == []
        assert ans.answer.startswith("INSUFFICIENT_EVIDENCE:")


def test_pipeline_answers_all_45_answerable_queries_without_false_abstention() -> None:
    pipeline = SciRAGPipeline.from_corpus([CORPUS_PATH])
    answerables = [q for q in load_benchmark(QA_PATH) if q.answerable]
    assert len(answerables) == 45
    for q in answerables:
        ans = pipeline.query(q.query, mode="hybrid_rerank", enable_gate=True)
        assert ans.abstained is False, f"False abstention on {q.query_id}: {ans.verification.abstention_reason}"
        assert ans.status in {"GROUNDED", "PARTIALLY_SUPPORTED"}
        assert len(ans.citations) >= 1
