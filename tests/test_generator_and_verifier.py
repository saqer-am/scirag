"""Tests for citation-constrained synthesis, DeBERTa/NLI claim verification, contradiction detection, and conformal gate."""

from __future__ import annotations

from pathlib import Path

from scirag.eval_harness import load_benchmark
from scirag.generator import ExtractiveGroundedSynthesizer
from scirag.nli_verifier import decompose_atomic_clauses, detect_inter_study_contradictions, heuristic_nli_probs
from scirag.pipeline import SciRAGPipeline
from scirag.schemas import DocumentChunk, RetrievedPassage
from scirag.verifier import CitationVerifier

ROOT = Path(__file__).resolve().parents[1]
CORPUS_PATH = ROOT / "data" / "pubmed_real_corpus.jsonl.gz"
QA_PATH = ROOT / "data" / "benchmark_qa_100.jsonl"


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


def test_verifier_passes_grounded_claim_with_nli_probs() -> None:
    ver = CitationVerifier()
    passage = _sample_passage()
    ans = "TCMDC-135051 is an ATP-competitive inhibitor of PfCLK3 with an IC50 of 40 nM. [PMID:31484991#c_0]"
    verdict = ver.verify("What is the IC50 of TCMDC-135051 against PfCLK3?", ans, [passage], enable_gate=True)
    assert verdict.status == "GROUNDED"
    assert not verdict.abstained
    assert verdict.citation_precision == 1.0
    assert verdict.hallucination_rate == 0.0
    cv = verdict.claim_verdicts[0]
    assert cv.nli_entailment > 0.5
    assert cv.nli_label == "entailment"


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

    v_ent = ver.verify(
        "PfCLK3",
        "TCMDC-135051 inhibits PvCLK3 with an IC50 of 40 nM. [PMID:31484991#c_0]",
        [passage],
        enable_gate=False,
    )
    assert v_ent.claim_verdicts[0].supported is False
    assert "PvCLK3" in v_ent.claim_verdicts[0].missing_identifiers

    v_num = ver.verify(
        "PfCLK3",
        "TCMDC-135051 inhibits PfCLK3 with an IC50 of 500 nM. [PMID:31484991#c_0]",
        [passage],
        enable_gate=False,
    )
    assert v_num.claim_verdicts[0].supported is False
    assert "500" in v_num.claim_verdicts[0].missing_identifiers


def test_atomic_clause_decomposition_and_heuristic_nli_polarity() -> None:
    clauses = decompose_atomic_clauses(
        "TAILOR-PCI found no significant primary endpoint difference, whereas POPular Genetics reduced bleeding."
    )
    assert len(clauses) == 2

    p_ent, _, p_con = heuristic_nli_probs(
        "Tofacitinib significantly increased risk of MACE compared with TNF inhibitors in ORAL Surveillance.",
        "Tofacitinib showed no significant difference in MACE versus TNF inhibitors.",
    )
    assert p_con > p_ent


def test_inter_study_contradiction_detection_surfaces_both_pmids() -> None:
    p_a = RetrievedPassage(
        chunk=DocumentChunk(
            chunk_id="PMID:35652242#c_0",
            pmid="35652242",
            title="Genomewide Association Study of Simvastatin Pharmacokinetics",
            section="RESULTS",
            text="SLCO1B1 c.521T>C significantly increased simvastatin acid AUC and statin myopathy risk.",
            char_start=0,
            char_end=88,
            bio_entities=["SLCO1B1"],
        ),
        score=0.90,
        rank=1,
        channel_scores={"rerank": 0.90},
    )
    p_b = RetrievedPassage(
        chunk=DocumentChunk(
            chunk_id="PMID:25992810#c_0",
            pmid="25992810",
            title="SLCO1B1 polymorphism and statin-induced myopathy",
            section="RESULTS",
            text="In patients treated with low statin doses, there is no significant association between SLCO1B1 polymorphism and risk of statin myopathy.",
            char_start=0,
            char_end=135,
            bio_entities=["SLCO1B1"],
        ),
        score=0.88,
        rank=2,
        channel_scores={"rerank": 0.88},
    )
    contradictions = detect_inter_study_contradictions([p_a, p_b], query="SLCO1B1 statin myopathy")
    assert len(contradictions) >= 1
    assert {contradictions[0].pmid_a, contradictions[0].pmid_b} == {"35652242", "25992810"}

    ver = CitationVerifier()
    ans = (
        "SLCO1B1 c.521T>C significantly increased simvastatin acid AUC and statin myopathy risk. [PMID:35652242#c_0] "
        "In patients treated with low statin doses, there is no significant association between SLCO1B1 polymorphism and risk of statin myopathy. [PMID:25992810#c_0]"
    )
    verdict = ver.verify("SLCO1B1 statin myopathy", ans, [p_a, p_b], enable_gate=True, check_contradictions=True)
    assert verdict.status == "CONFLICTING_EVIDENCE"
    assert len(verdict.contradictions) >= 1


def test_pipeline_abstains_on_all_25_unanswerable_traps() -> None:
    pipeline = SciRAGPipeline.from_corpus([CORPUS_PATH])
    traps = [q for q in load_benchmark(QA_PATH) if not q.answerable]
    assert len(traps) == 25
    for q in traps:
        ans = pipeline.query(q.query, mode="hybrid_rerank", enable_gate=True)
        assert ans.abstained is True, f"Failed to abstain on {q.query_id}: {q.query}"
        assert ans.status == "INSUFFICIENT_EVIDENCE"
        assert ans.citations == []
        assert ans.answer.startswith("INSUFFICIENT_EVIDENCE:")


def test_pipeline_answers_real_pubmed_queries_high_precision() -> None:
    pipeline = SciRAGPipeline.from_corpus([CORPUS_PATH])
    answerables = [q for q in load_benchmark(QA_PATH) if q.answerable]
    assert len(answerables) == 75
    abstained_count = 0
    for q in answerables:
        ans = pipeline.query(q.query, mode="hybrid_rerank", enable_gate=True)
        if ans.abstained:
            abstained_count += 1
        else:
            assert ans.status in {"GROUNDED", "PARTIALLY_SUPPORTED", "CONFLICTING_EVIDENCE"}
            assert len(ans.citations) >= 1
    assert abstained_count <= 5, f"Too many false abstentions: {abstained_count}/75"
