"""Edge-case and parametrized unit tests for tokenization, chunking, verification, API errors, and repo invariants."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from scirag.api import create_app
from scirag.ingest import chunk_document, normalize_section_name
from scirag.pipeline import SciRAGPipeline
from scirag.retrieval import DenseVectorIndex, reciprocal_rank_fusion
from scirag.schemas import DocumentChunk, DocumentRecord, RetrievedPassage
from scirag.tokenizer import extract_bio_identifiers, tokenize_biomedical
from scirag.verifier import CitationVerifier, split_claim_sentences
from tests.test_api_cli_and_ablation import _AppClient

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    ("raw_token", "expected_lower"),
    [
        ("TCMDC-135051", "tcmdc-135051"),
        ("CYP2C19*2", "cyp2c19*2"),
        ("HLA-B*57:01", "hla-b*57:01"),
        ("p.Val600Glu", "p.val600glu"),
        ("rs4244285", "rs4244285"),
        ("5N69", "5n69"),
        ("W1815X", "w1815x"),
        ("Q999Z", "q999z"),
    ],
)
def test_parametrized_bio_identifier_preservation(raw_token: str, expected_lower: str) -> None:
    toks = tokenize_biomedical(f"Assay tested {raw_token} binding.")
    assert expected_lower in toks
    ids = extract_bio_identifiers(f"Assay tested {raw_token} binding.")
    assert raw_token in ids


@pytest.mark.parametrize(
    ("raw_label", "expected"),
    [
        ("MATERIALS AND METHODS", "METHODS"),
        ("Patients and Methods", "METHODS"),
        ("Findings", "RESULTS"),
        ("Conclusions", "DISCUSSION"),
        ("Background", "ABSTRACT"),
    ],
)
def test_section_normalization_aliases(raw_label: str, expected: str) -> None:
    assert normalize_section_name(raw_label) == expected


def test_chunk_document_invalid_params_raise() -> None:
    doc = DocumentRecord(pmid="1", title="T", abstract="Sentence one.")
    with pytest.raises(ValueError):
        chunk_document(doc, max_chars=0, overlap_chars=0)
    with pytest.raises(ValueError):
        chunk_document(doc, max_chars=100, overlap_chars=100)


def test_chunk_document_oversized_single_sentence_splits_cleanly() -> None:
    long_sent = " ".join(["TCMDC-135051 inhibits PfCLK3 kinase activity potently"] * 12) + "."
    doc = DocumentRecord(pmid="55", title="Long", sections={"RESULTS": long_sent})
    chunks = chunk_document(doc, max_chars=160, overlap_chars=30)
    assert len(chunks) >= 3
    for ch in chunks:
        assert long_sent[ch.char_start:ch.char_end] == ch.text


def test_empty_index_edge_cases() -> None:
    dense = DenseVectorIndex().build([])
    assert dense.search("PfCLK3", top_k=5) == []
    assert reciprocal_rank_fusion([], top_k=5) == []
    with pytest.raises(ValueError):
        reciprocal_rank_fusion(
            [[RetrievedPassage(chunk=DocumentChunk(chunk_id="PMID:1#c_0", pmid="1", text="a", char_start=0, char_end=1), score=1.0, rank=1)]],
            weights=[1.0, 2.0],
        )


def test_verifier_partial_support_and_sentence_splitting() -> None:
    p1 = RetrievedPassage(
        chunk=DocumentChunk(
            chunk_id="PMID:1#c_0",
            pmid="1",
            title="PfCLK3",
            text="TCMDC-135051 inhibits PfCLK3 with an IC50 of 40 nM.",
            char_start=0,
            char_end=53,
            bio_entities=["TCMDC-135051", "PfCLK3"],
        ),
        score=0.9,
        rank=1,
        channel_scores={"rerank": 0.9},
    )
    ver = CitationVerifier()
    ans = (
        "TCMDC-135051 inhibits PfCLK3 with an IC50 of 40 nM. [PMID:1#c_0] "
        "Fabricated claim about ZXR-9041 at 999 nM. [PMID:1#c_0]"
    )
    assert len(split_claim_sentences(ans)) == 2
    verdict = ver.verify("PfCLK3 IC50", ans, [p1], enable_gate=False)
    assert verdict.status == "PARTIALLY_SUPPORTED"
    assert verdict.citation_precision == 0.5
    assert verdict.hallucination_rate == 0.5


def test_verifier_handles_empty_or_literal_insufficient_answer() -> None:
    ver = CitationVerifier()
    verdict = ver.verify("PfCLK3", "INSUFFICIENT_EVIDENCE", [], enable_gate=False)
    assert verdict.abstained is True
    assert verdict.status == "INSUFFICIENT_EVIDENCE"


def test_fastapi_error_responses_on_empty_pipeline() -> None:
    client = _AppClient(create_app(SciRAGPipeline()))
    q_resp = client.post("/v1/query", json={"query": "PfCLK3 IC50?"})
    assert q_resp.status_code == 400
    ing_resp = client.post("/v1/ingest", json={"format": "pubmed_xml"})
    assert ing_resp.status_code == 400
    empty_records = client.post("/v1/ingest", json={"format": "records", "records": []})
    assert empty_records.status_code == 400


def test_repo_size_limits_and_nda_cleanliness() -> None:
    max_bytes = int(1.85 * 1024 * 1024)
    for folder in ("src", "data", "benchmarks", "scripts"):
        for path in (ROOT / folder).rglob("*"):
            if path.is_file() and "__pycache__" not in path.parts:
                assert path.stat().st_size < max_bytes, f"File {path} exceeds 1.85 MiB limit"
    nda_rx = re.compile(r"ox2r|orexin|hcrtr2|7l1u|suvorexant|daridorexant|nhaagiltm", re.IGNORECASE)
    for path in list((ROOT / "src").rglob("*.py")) + list((ROOT / "data").rglob("*.jsonl")):
        content = path.read_text(encoding="utf-8")
        assert not nda_rx.search(content), f"NDA match in {path}"
