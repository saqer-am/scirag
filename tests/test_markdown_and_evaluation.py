"""Regression tests for Markdown document identity and concurrent evaluation."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from threading import Event

import pytest

from scirag.eval_harness import AblationConfig, evaluate_mode
from scirag.ingest import ingest_file, parse_markdown
from scirag.pipeline import SciRAGPipeline
from scirag.retrieval import HybridRetriever
from scirag.schemas import BenchmarkExample
from scirag.verifier import CitationVerifier


def test_markdown_ids_are_stable_across_files_and_requests(tmp_path: Path) -> None:
    pipeline = SciRAGPipeline(retriever=HybridRetriever(use_neural="never"))
    for name, body in (("a", "First observation."), ("b", "Second observation.")):
        text = f"# Shared heading\n## Results\n{body}"
        path = tmp_path / name / "notes.md"
        path.parent.mkdir()
        path.write_text(text, encoding="utf-8")
        doc = parse_markdown(text)
        assert doc.pmid == f"DOC_{sha256(text.encode('utf-8')).hexdigest()[:8]}"
        assert ingest_file(path)[0].pmid == doc.pmid
        pipeline.add_documents([doc])
        pipeline.add_documents([parse_markdown(text.replace("\n", "\r\n"))])

    assert len(pipeline.documents) == len(pipeline.chunks) == 2
    assert len({c.chunk_id for c in pipeline.chunks}) == 2
    assert [c.text for c in pipeline.chunks] == ["First observation.", "Second observation."]


def test_markdown_explicit_ids_take_precedence() -> None:
    assert parse_markdown("PMID: 123\nBody.", default_id="local").pmid == "123"
    assert parse_markdown("Body.", default_id="local").pmid == "local"
    assert parse_markdown("PMID:   \nBody.").pmid.startswith("DOC_")


@pytest.mark.parametrize("use_neural_nli", [True, False])
def test_evaluation_isolates_verifier_during_live_query(monkeypatch, use_neural_nli: bool) -> None:
    started, resume = Event(), Event()
    original_verify = CitationVerifier.verify
    shared = CitationVerifier(use_neural_nli=not use_neural_nli, min_top_confidence=0.73)
    pipeline = SciRAGPipeline(retriever=HybridRetriever(use_neural="never"), verifier=shared)
    pipeline.add_documents([parse_markdown("# Notes\nThe study reports stable sleep patterns.")])
    config = AblationConfig(
        "test",
        "bm25",
        enable_gate=use_neural_nli,
        check_contradictions=use_neural_nli,
        use_neural_nli=use_neural_nli,
    )
    example = BenchmarkExample(query_id="test", query="study sleep", gold_pmids=[pipeline.documents[0].pmid])

    def verify(self, query, *args, **kwargs):
        if query == example.query:
            started.set()
            assert resume.wait(timeout=10)
            assert self is not shared
            assert self.use_neural_nli is use_neural_nli
            assert self.min_top_confidence == shared.min_top_confidence
            assert kwargs["enable_gate"] is config.enable_gate
            assert kwargs["check_contradictions"] is config.check_contradictions
        else:
            assert self is shared
            assert self.use_neural_nli is not use_neural_nli
        return original_verify(self, query, *args, **kwargs)

    monkeypatch.setattr(CitationVerifier, "verify", verify)
    monkeypatch.setattr("scirag.verifier.get_deberta_nli_scorer", lambda: None)
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(evaluate_mode, pipeline, [example], config)
        try:
            assert started.wait(timeout=10)
            pipeline.query("sleep patterns", mode="bm25")
        finally:
            resume.set()
        assert future.result().recall_at_5 == 1.0
    assert pipeline.verifier is shared
    assert shared.use_neural_nli is not use_neural_nli
