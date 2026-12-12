"""Tests for FastAPI v2 endpoints, Workbench UI HTML, CLI commands, and 5-mode 100-QA ablation invariants."""

from __future__ import annotations

import gzip
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from scirag import api, cli
from scirag.api import ClaimAuditRequest, HAS_FASTAPI, HTTPException, IngestRequest, QueryRequest, create_app
from scirag.cli import main as cli_main
from scirag.eval_harness import run_ablation_suite
from scirag.neural_retrieval import transformers_available
from scirag.paths import resolve_resource_root
from scirag.pipeline import SciRAGPipeline
from scirag.retrieval import DenseVectorIndex, HybridRetriever
from scirag.verifier import CitationVerifier

ROOT = Path(__file__).resolve().parents[1]
CORPUS_PATH = ROOT / "data" / "pubmed_real_corpus.jsonl.gz"
QA_PATH = ROOT / "data" / "benchmark_qa_100.jsonl"


@dataclass
class _MockResp:
    status_code: int
    payload: Any = None
    text: str = ""

    def json(self) -> Any:
        return self.payload


class _AppClient:
    """Unified test client using real FastAPI TestClient when installed, else direct route dispatch."""

    def __init__(self, app: Any) -> None:
        self.app = app
        if HAS_FASTAPI:
            from fastapi.testclient import TestClient

            self._client = TestClient(app)
        else:
            self._client = None

    def get(self, path: str) -> Any:
        if self._client is not None:
            return self._client.get(path)
        if ("GET", path) in self.app.routes_map:
            fn = self.app.routes_map[("GET", path)]
            args: tuple[Any, ...] = ()
        elif path.startswith("/v1/documents/"):
            fn = self.app.routes_map[("GET", "/v1/documents/{pmid}")]
            args = (path.removeprefix("/v1/documents/"),)
        else:
            raise KeyError(path)
        try:
            res = fn(*args)
        except HTTPException as exc:
            return _MockResp(status_code=exc.status_code, payload={"detail": exc.detail})
        if isinstance(res, str):
            return _MockResp(status_code=200, text=res)
        if isinstance(res, list):
            return _MockResp(status_code=200, payload=[r.model_dump() if hasattr(r, "model_dump") else r for r in res])
        return _MockResp(status_code=200, payload=res.model_dump() if hasattr(res, "model_dump") else res)

    def post(self, path: str, json: dict[str, Any]) -> Any:
        if self._client is not None:
            return self._client.post(path, json=json)
        fn = self.app.routes_map[("POST", path)]
        if path == "/v1/query":
            req_cls: Any = QueryRequest
        elif path == "/v1/verify-claim":
            req_cls = ClaimAuditRequest
        else:
            req_cls = IngestRequest
        try:
            req = req_cls(**json)
            res = fn(req)
        except HTTPException as exc:
            return _MockResp(status_code=exc.status_code, payload={"detail": exc.detail})
        return _MockResp(status_code=200, payload=res.model_dump() if hasattr(res, "model_dump") else res)


def test_workbench_ui_and_v2_metadata_endpoints() -> None:
    pipeline = SciRAGPipeline.from_corpus([CORPUS_PATH])
    client = _AppClient(create_app(pipeline))

    ui = client.get("/")
    assert ui.status_code == 200
    assert "SciRAG v2.0 Biomedical Evidence" in ui.text
    assert 'name="color-scheme"' in ui.text
    assert "<search>" in ui.text
    assert 'role="region"' in ui.text
    assert "backend-pill" in ui.text

    stats = client.get("/v1/corpus/stats")
    assert stats.status_code == 200
    s_json = stats.json()
    assert s_json["documents"] == len(pipeline.documents)
    assert len(s_json["domains"]) >= 8

    summary = client.get("/v1/benchmark/summary")
    assert summary.status_code == 200
    rows = summary.json()
    assert len(rows) == 5


def test_resource_root_precedence_for_api_cli_and_index(tmp_path: Path, monkeypatch) -> None:
    home, launch = tmp_path / "resources", tmp_path / "launch"
    for root in (home, launch):
        data = root / "data"
        data.mkdir(parents=True)
        (data / CORPUS_PATH.name).write_bytes(gzip.compress(b'{"pmid":"42","title":"Test","abstract":"Local evidence."}'))
        (data / QA_PATH.name).touch()

    monkeypatch.chdir(launch)
    monkeypatch.setenv("SCIRAG_HOME", str(home))
    monkeypatch.delenv("SCIRAG_CORPUS_PATH", raising=False)
    monkeypatch.delenv("SCIRAG_QA_PATH", raising=False)
    assert resolve_resource_root() == home
    assert cli._default_data_paths() == (home / "data" / CORPUS_PATH.name, home / "data" / QA_PATH.name)
    assert (api._default_corpus_path(), api._default_qa_path()) == cli._default_data_paths()
    assert api._default_ablation_json_path() == home / "benchmarks" / "latest_ablation.json"
    assert cli.build_parser().parse_args(["benchmark"]).out_dir == home / "benchmarks"
    assert DenseVectorIndex().data_dir == home / "data"
    assert DenseVectorIndex(data_dir=launch).data_dir == launch
    assert create_app().state.pipeline.documents[0].pmid == "42"

    monkeypatch.setenv("SCIRAG_HOME", str(tmp_path / "missing"))
    assert resolve_resource_root() == launch
    monkeypatch.chdir(tmp_path)
    assert resolve_resource_root() == ROOT


def test_corrupt_harvest_cache_leaves_base_corpus_available(tmp_path: Path, monkeypatch, caplog) -> None:
    cache = tmp_path / "harvested_pubmed.jsonl.gz"
    cache.write_bytes(b"invalid gzip")
    monkeypatch.setattr(api, "_default_harvest_cache_path", lambda: cache)
    monkeypatch.setattr(api, "_default_corpus_path", lambda: CORPUS_PATH)
    monkeypatch.setenv("SCIRAG_LOAD_HARVEST_CACHE", "1")
    app = create_app()
    assert app.state.pipeline.chunks
    assert "Ignoring unreadable harvest cache" in caplog.text
    assert cache.name in caplog.text
    new_docs = app.state.pipeline.documents[:1]
    api._persist_harvest_cache(cache, new_docs)
    assert api._load_harvest_cache(cache)[0].pmid == new_docs[0].pmid


def test_health_tracks_local_index_and_selected_backends(monkeypatch) -> None:
    pipe = SciRAGPipeline(
        retriever=HybridRetriever(use_neural="never"),
        verifier=CitationVerifier(use_neural_nli=False),
    )
    client = _AppClient(create_app(pipe))
    assert client.get("/healthz").json()["corpus_loaded"] is False
    client.post("/v1/ingest", json={"format": "markdown", "raw_text": "# Trial\nResults of the study."})
    for endpoint in ("/healthz", "/v1/corpus/stats"):
        info = client.get(endpoint).json()
        assert info["corpus_loaded"] is True
        assert info["dense_backend"] == "lsa"
        assert info["rerank_backend"] == "lexical-maxsim"
        assert info["nli_backend"] == "biomedical-nli-fallback"

    monkeypatch.setattr(pipe.retriever.reranker, "_ensure_neural", lambda: (object(), object()))
    monkeypatch.setattr(pipe.verifier, "_get_nli_scorer", lambda: object())
    info = client.get("/healthz").json()
    assert info["rerank_backend"] == "minilm+pubmedbert-maxsim"
    assert info["nli_backend"] == "deberta-v3-small"


def test_standalone_claim_retrieves_claim_even_with_stale_query(monkeypatch) -> None:
    pipe = SciRAGPipeline.from_corpus([CORPUS_PATH])
    client = _AppClient(create_app(pipe))
    claim = "Chloroacetamide 4 shows nanomolar potency and covalent inhibition against PfCLK3 targeting Cys368."
    searches = []
    retrieve = pipe.retriever.retrieve

    def capture(query, **kwargs):
        searches.append(query)
        return retrieve(query, **kwargs)

    monkeypatch.setattr(pipe.retriever, "retrieve", capture)
    for extra in ({}, {"query": "FLAURA osimertinib C797S"}):
        response = client.post("/v1/verify-claim", json={"claim": claim, **extra})
        assert response.status_code == 200
        assert response.json()["evidence_pmid"] == "39441986"
    assert searches == [claim, claim]


def test_fastapi_health_query_and_abstention() -> None:
    pipeline = SciRAGPipeline.from_corpus([CORPUS_PATH])
    client = _AppClient(create_app(pipeline))

    health = client.get("/healthz")
    assert health.status_code == 200
    assert health.json()["documents"] == len(pipeline.documents)
    assert health.json()["version"] == "2.0.0"

    resp_ok = client.post(
        "/v1/query",
        json={"query": "What potency does covalent PfCLK3 Cys368 inhibitor compound 4 achieve relative to TCMDC-135051?", "mode": "hybrid_rerank"},
    )
    assert resp_ok.status_code == 200
    body_ok = resp_ok.json()
    assert body_ok["abstained"] is False
    assert body_ok["status"] in {"GROUNDED", "PARTIALLY_SUPPORTED", "CONFLICTING_EVIDENCE"}
    assert any("39441986" in c or "32787140" in c for c in body_ok["citations"])
    assert body_ok["retrieved_passages"][0]["rerank_rank"] == 1

    resp_trap = client.post(
        "/v1/query",
        json={"query": "What is the biochemical IC50 of XZ-9901 against PfCLK3?", "mode": "hybrid_rerank"},
    )
    assert resp_trap.status_code == 200
    body_trap = resp_trap.json()
    assert body_trap["abstained"] is True
    assert body_trap["status"] == "INSUFFICIENT_EVIDENCE"


def test_fastapi_ingest_pubmed_xml_and_evaluate() -> None:
    pipeline = SciRAGPipeline.from_corpus([CORPUS_PATH])
    base_docs = len(pipeline.documents)
    client = _AppClient(create_app(pipeline))
    xml_payload = """<PubmedArticleSet><PubmedArticle><MedlineCitation><PMID>998877</PMID>
    <Article><ArticleTitle>Custom Test Doc KTX-555</ArticleTitle>
    <Abstract><AbstractText Label="RESULTS">Custom compound KTX-555 inhibits CDK2 at 2 nM potently.</AbstractText></Abstract>
    </Article></MedlineCitation></PubmedArticle></PubmedArticleSet>"""

    ing = client.post("/v1/ingest", json={"format": "pubmed_xml", "raw_text": xml_payload})
    assert ing.status_code == 200
    assert ing.json()["ingested_documents"] == 1
    assert ing.json()["total_documents"] == base_docs + 1

    q = client.post("/v1/query", json={"query": "What is KTX-555 potency on CDK2?"})
    assert q.status_code == 200
    assert q.json()["abstained"] is False
    assert "2 nM" in q.json()["answer"]


def test_document_detail_and_verify_claim_endpoints() -> None:
    pipeline = SciRAGPipeline.from_corpus([CORPUS_PATH])
    client = _AppClient(create_app(pipeline))

    doc_resp = client.get("/v1/documents/36849494")
    assert doc_resp.status_code == 200
    doc = doc_resp.json()
    assert doc["pmid"] == "36849494"
    assert doc["year"] == 2023
    assert "FLAURA" in doc["abstract"]
    assert doc["pubmed_url"] == "https://pubmed.ncbi.nlm.nih.gov/36849494/"

    doc_prefixed = client.get("/v1/documents/PMID:36849494")
    assert doc_prefixed.status_code == 200
    assert doc_prefixed.json()["title"] == doc["title"]

    doc_missing = client.get("/v1/documents/00000000")
    assert doc_missing.status_code == 404

    false_claim_resp = client.post(
        "/v1/verify-claim",
        json={
            "claim": "EGFR T790M is the most frequent acquired resistance mechanism (55%) to first-line osimertinib in the FLAURA trial.",
            "pmid": "36849494",
        },
    )
    assert false_claim_resp.status_code == 200
    false_body = false_claim_resp.json()
    assert false_body["label"] == "CONTRADICTED"
    assert false_body["nli_contradiction"] >= 0.5
    assert "55" in false_body["missing_identifiers"]
    assert false_body["evidence_pmid"] == "36849494"

    true_claim_resp = client.post(
        "/v1/verify-claim",
        json={
            "claim": "No EGFR T790M-mediated acquired resistance is observed; most frequent resistance mechanisms are MET amplification (16%) and EGFR C797S mutations (6%).",
            "pmid": "36849494",
        },
    )
    assert true_claim_resp.status_code == 200
    true_body = true_claim_resp.json()
    assert true_body["label"] == "SUPPORTED"
    assert true_body["nli_entailment"] >= 0.52
    assert true_body["missing_identifiers"] == []

    query_backed_resp = client.post(
        "/v1/verify-claim",
        json={
            "claim": "Chloroacetamide 4 shows nanomolar potency and covalent inhibition against PfCLK3 targeting Cys368.",
            "query": "PfCLK3 Cys368 covalent inhibitor compound 4",
        },
    )
    assert query_backed_resp.status_code == 200
    qb_body = query_backed_resp.json()
    assert qb_body["label"] == "SUPPORTED"
    assert qb_body["evidence_pmid"] == "39441986"

    bad_pmid_verify = client.post(
        "/v1/verify-claim",
        json={"claim": "EGFR T790M test claim.", "pmid": "00000000"},
    )
    assert bad_pmid_verify.status_code == 404


def test_cli_ask_ingest_and_benchmark(tmp_path: Path, capsys) -> None:
    out_chunks = tmp_path / "chunks.jsonl"
    rc_ingest = cli_main(["ingest", str(CORPUS_PATH), "--out", str(out_chunks)])
    assert rc_ingest == 0
    assert out_chunks.exists()
    capsys.readouterr()

    rc_ask = cli_main(["ask", "Which EGFR C797S mutation causes resistance to first-line osimertinib in FLAURA NCT02296125?", "--json"])
    assert rc_ask == 0
    captured = capsys.readouterr().out
    payload = json.loads(captured)
    assert payload["abstained"] is False
    assert "C797S" in payload["answer"]


def test_ablation_suite_invariants_100qa(tmp_path: Path) -> None:
    reports = run_ablation_suite([CORPUS_PATH], QA_PATH, out_dir=tmp_path)
    assert len(reports) == 5
    by_mode = {r.mode: r for r in reports}

    full = by_mode["Full Pipeline (+ DeBERTa NLI + Gate)"]
    dense = by_mode["PubMedBERT Dense-Only"]
    bm25 = by_mode["BM25-Only"]
    hybrid = by_mode["Hybrid RRF"]

    assert full.abstention_f1 >= 0.90
    assert full.recall_at_5 > dense.recall_at_5
    assert full.mrr_at_10 > dense.mrr_at_10
    if transformers_available():
        assert full.recall_at_5 >= 0.92
        assert full.mrr_at_10 >= 0.90
        assert full.ndcg_at_10 >= 0.88
    else:
        assert full.recall_at_5 >= 0.88
        assert full.mrr_at_10 >= 0.84
        assert full.ndcg_at_10 >= 0.84
    assert full.citation_precision > dense.citation_precision
    assert full.citation_precision > bm25.citation_precision
    assert full.citation_precision > hybrid.citation_precision
    assert full.hallucination_rate < dense.hallucination_rate
    assert full.hallucination_rate < bm25.hallucination_rate
    assert full.hallucination_rate < hybrid.hallucination_rate
    assert (tmp_path / "ablation_chart.svg").read_text(encoding="utf-8").startswith("<svg")
    assert (tmp_path / "rank_shift_diagnostic.svg").read_text(encoding="utf-8").startswith("<svg")
