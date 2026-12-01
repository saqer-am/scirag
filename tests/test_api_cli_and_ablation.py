"""Tests for FastAPI endpoints, CLI commands, and 60-query ablation invariants."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from scirag.api import create_app
from scirag.cli import main as cli_main
from scirag.eval_harness import run_ablation_suite
from scirag.pipeline import SciRAGPipeline

ROOT = Path(__file__).resolve().parents[1]
CORPUS_PATH = ROOT / "data" / "corpus_sample" / "biomed_corpus_40.jsonl"
QA_PATH = ROOT / "data" / "benchmark_qa_60.jsonl"


def test_fastapi_health_query_and_abstention() -> None:
    pipeline = SciRAGPipeline.from_corpus([CORPUS_PATH])
    client = TestClient(create_app(pipeline))

    health = client.get("/healthz")
    assert health.status_code == 200
    assert health.json()["documents"] == 40

    resp_ok = client.post(
        "/v1/query",
        json={"query": "What is the IC50 of TCMDC-135051 against PfCLK3?", "mode": "hybrid_rerank"},
    )
    assert resp_ok.status_code == 200
    body_ok = resp_ok.json()
    assert body_ok["abstained"] is False
    assert body_ok["status"] == "GROUNDED"
    assert any("31484991" in c for c in body_ok["citations"])

    resp_trap = client.post(
        "/v1/query",
        json={"query": "What is the biochemical IC50 of ZXR-9041 against PfCLK3?", "mode": "hybrid_rerank"},
    )
    assert resp_trap.status_code == 200
    body_trap = resp_trap.json()
    assert body_trap["abstained"] is True
    assert body_trap["status"] == "INSUFFICIENT_EVIDENCE"


def test_fastapi_ingest_pubmed_xml_and_evaluate() -> None:
    client = TestClient(create_app(SciRAGPipeline.from_corpus([CORPUS_PATH])))
    xml_payload = """<PubmedArticleSet><PubmedArticle><MedlineCitation><PMID>998877</PMID>
    <Article><ArticleTitle>Custom Test Doc</ArticleTitle>
    <Abstract><AbstractText Label="RESULTS">Custom compound KTX-555 inhibits CDK2 at 2 nM.</AbstractText></Abstract>
    </Article></MedlineCitation></PubmedArticle></PubmedArticleSet>"""

    ing = client.post("/v1/ingest", json={"format": "pubmed_xml", "raw_text": xml_payload})
    assert ing.status_code == 200
    assert ing.json()["ingested_documents"] == 1
    assert ing.json()["total_documents"] == 41

    q = client.post("/v1/query", json={"query": "What is KTX-555 potency on CDK2?"})
    assert q.status_code == 200
    assert q.json()["abstained"] is False
    assert "2 nM" in q.json()["answer"]


def test_fastapi_evaluate_endpoint() -> None:
    client = TestClient(create_app(SciRAGPipeline.from_corpus([CORPUS_PATH])))
    ev = client.get("/v1/evaluate")
    assert ev.status_code == 200
    reports = ev.json()
    assert len(reports) == 4
    assert reports[-1]["mode"] == "Hybrid RRF + Reranker + Gate"


def test_cli_ask_ingest_and_benchmark(tmp_path: Path, capsys) -> None:
    out_chunks = tmp_path / "chunks.jsonl"
    rc_ingest = cli_main(["ingest", str(CORPUS_PATH), "--out", str(out_chunks)])
    assert rc_ingest == 0
    assert out_chunks.exists()
    capsys.readouterr()

    rc_ask = cli_main(["ask", "Which mutation causes osimertinib resistance in EGFR T790M?", "--json"])
    assert rc_ask == 0
    captured = capsys.readouterr().out
    payload = json.loads(captured)
    assert payload["abstained"] is False
    assert "C797S" in payload["answer"]

    bench_dir = tmp_path / "bench"
    rc_bench = cli_main(["benchmark", "--out-dir", str(bench_dir)])
    assert rc_bench == 0
    assert (bench_dir / "latest_ablation.json").exists()
    assert (bench_dir / "ablation_chart.svg").exists()


def test_ablation_suite_invariants(tmp_path: Path) -> None:
    reports = run_ablation_suite([CORPUS_PATH], QA_PATH, out_dir=tmp_path)
    assert len(reports) == 4
    by_mode = {r.mode: r for r in reports}

    full = by_mode["Hybrid RRF + Reranker + Gate"]
    dense = by_mode["Dense-Only"]
    bm25 = by_mode["BM25-Only"]
    hybrid = by_mode["Hybrid RRF"]

    assert full.abstention_f1 >= 0.95
    assert full.mrr_at_10 >= 0.95
    assert full.ndcg_at_10 >= 0.95
    assert full.citation_precision > dense.citation_precision
    assert full.citation_precision > bm25.citation_precision
    assert full.citation_precision > hybrid.citation_precision
    assert full.hallucination_rate < dense.hallucination_rate
    assert full.hallucination_rate < bm25.hallucination_rate
    assert full.hallucination_rate < hybrid.hallucination_rate
    assert (tmp_path / "ablation_chart.svg").read_text(encoding="utf-8").startswith("<svg")
