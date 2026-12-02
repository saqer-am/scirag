"""Offline unit and API integration tests for live biomedical APIs and endpoints."""

from __future__ import annotations

import io
import json
import urllib.error
import urllib.parse
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from scirag.api import (
    HAS_FASTAPI,
    ClaimAuditRequest,
    HTTPException,
    LiveQueryRequest,
    create_app,
)
from scirag.live_apis import (
    clear_live_caches,
    fetch_live_clinical_trials,
    fetch_live_europepmc_enrichment,
    fetch_live_pubmed,
    format_bibtex,
    optional_llm_summarize,
)
from scirag.pipeline import SciRAGPipeline
from scirag.schemas import DocumentChunk, DocumentRecord, RetrievedPassage

ROOT = Path(__file__).resolve().parents[1]
CORPUS_PATH = ROOT / "data" / "pubmed_real_corpus.jsonl.gz"

SAMPLE_PUBMED_XML = """<?xml version="1.0" encoding="utf-8"?>
<PubmedArticleSet>
  <PubmedArticle>
    <MedlineCitation>
      <PMID>39000001</PMID>
      <Article>
        <Journal>
          <JournalIssue>
            <PubDate><Year>2024</Year></PubDate>
          </JournalIssue>
          <Title>New England Journal of Medicine</Title>
        </Journal>
        <ArticleTitle>Mavacamten in Symptomatic Obstructive Hypertrophic Cardiomyopathy (EXPLORER-HCM).</ArticleTitle>
        <Abstract>
          <AbstractText Label="RESULTS">Mavacamten improved peak VO2 by 1.4 mL/kg/min and reduced post-exercise LVOT gradient by 36 mm Hg in NCT03470545.</AbstractText>
        </Abstract>
        <AuthorList>
          <Author><LastName>Olivotto</LastName><ForeName>Iacopo</ForeName></Author>
          <Author><LastName>Oreziak</LastName><ForeName>Artur</ForeName></Author>
        </AuthorList>
      </Article>
    </MedlineCitation>
    <PubmedData>
      <ArticleIdList>
        <ArticleId IdType="doi">10.1056/NEJMoa2024001</ArticleId>
      </ArticleIdList>
    </PubmedData>
  </PubmedArticle>
</PubmedArticleSet>"""

SAMPLE_EPMC_JSON = {
    "resultList": {
        "result": [
            {
                "pmid": "39000001",
                "pmcid": "PMC1111111",
                "doi": "10.1056/NEJMoa2024001",
                "title": "<i>Mavacamten</i> in Symptomatic Obstructive Hypertrophic Cardiomyopathy.",
                "abstractText": "Mavacamten improved peak VO2 by 1.4 mL/kg/min and reduced post-exercise LVOT gradient by 36 mm Hg in NCT03470545.",
                "pubYear": "2024",
                "journalTitle": "New England Journal of Medicine",
                "citedByCount": 142,
                "isOpenAccess": "Y",
                "authorString": "Olivotto I, Oreziak A",
                "fullTextUrlList": {
                    "fullTextUrl": [
                        {
                            "availabilityCode": "OA",
                            "documentStyle": "pdf",
                            "url": "https://europepmc.org/articles/PMC1111111?pdf=render",
                        }
                    ]
                },
            },
            {
                "pmid": "39000002",
                "pmcid": "PMC2222222",
                "doi": "10.1016/j.jacc.2024.002",
                "title": "Long-Term Extension of Mavacamten Therapy in Obstructive HCM.",
                "abstractText": "Sustained reduction in resting LVOT gradient was observed over 120 weeks with mavacamten.",
                "pubYear": "2024",
                "journalTitle": "JACC",
                "citedByCount": 38,
                "isOpenAccess": "N",
                "authorList": {
                    "author": [
                        {"fullName": "Saberi S"},
                        {"fullName": "Desai MY"},
                    ]
                },
            },
        ]
    }
}

SAMPLE_CTGOV_JSON = {
    "studies": [
        {
            "protocolSection": {
                "identificationModule": {
                    "nctId": "NCT03470545",
                    "briefTitle": "Clinical Study to Evaluate Mavacamten (MYK-461) in Adults With Symptomatic Obstructive Hypertrophic Cardiomyopathy",
                },
                "statusModule": {"overallStatus": "COMPLETED"},
                "designModule": {
                    "phases": ["PHASE3"],
                    "enrollmentInfo": {"count": 251},
                },
                "conditionsModule": {"conditions": ["Obstructive Hypertrophic Cardiomyopathy"]},
                "armsInterventionsModule": {
                    "interventions": [{"name": "Mavacamten"}, {"name": "Placebo"}]
                },
                "sponsorCollaboratorsModule": {
                    "leadSponsor": {"name": "MyoKardia, Inc."}
                },
            }
        }
    ]
}


class _FakeHTTPResponse:
    def __init__(self, body: str) -> None:
        self._buf = io.BytesIO(body.encode("utf-8"))

    def read(self) -> bytes:
        return self._buf.read()

    def __enter__(self) -> "_FakeHTTPResponse":
        return self

    def __exit__(self, *_: Any) -> None:
        return None


def _mock_urlopen_router(calls: list[str] | None = None):
    def _fake_urlopen(req: Any, timeout: float = 8.0) -> _FakeHTTPResponse:
        url = req.full_url if hasattr(req, "full_url") else str(req)
        if calls is not None:
            calls.append(url)
        if "eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi" in url:
            if "XZ-9901" in url or "XZ-9901" in urllib.parse.unquote_plus(url):
                return _FakeHTTPResponse(json.dumps({"esearchresult": {"idlist": []}}))
            return _FakeHTTPResponse(json.dumps({"esearchresult": {"idlist": ["39000001"]}}))
        if "eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi" in url:
            return _FakeHTTPResponse(SAMPLE_PUBMED_XML)
        if "ebi.ac.uk/europepmc/webservices/rest/search" in url:
            if "XZ-9901" in urllib.parse.unquote_plus(url):
                return _FakeHTTPResponse(json.dumps({"resultList": {"result": []}}))
            return _FakeHTTPResponse(json.dumps(SAMPLE_EPMC_JSON))
        if "clinicaltrials.gov/api/v2/studies" in url:
            if "XZ-9901" in urllib.parse.unquote_plus(url):
                return _FakeHTTPResponse(json.dumps({"studies": []}))
            return _FakeHTTPResponse(json.dumps(SAMPLE_CTGOV_JSON))
        if "generativelanguage.googleapis.com" in url:
            return _FakeHTTPResponse(
                json.dumps(
                    {
                        "candidates": [
                            {
                                "content": {
                                    "parts": [
                                        {
                                            "text": (
                                                "Mavacamten improved peak VO2 by 1.4 mL/kg/min and reduced "
                                                "post-exercise LVOT gradient by 36 mm Hg in NCT03470545. [PMID:39000001#c_0]"
                                            )
                                        }
                                    ]
                                }
                            }
                        ]
                    }
                )
            )
        if "api.openai.com" in url:
            return _FakeHTTPResponse(
                json.dumps(
                    {
                        "choices": [
                            {
                                "message": {
                                    "content": (
                                        "Mavacamten improved peak VO2 by 1.4 mL/kg/min in NCT03470545. [PMID:39000001#c_0]"
                                    )
                                }
                            }
                        ]
                    }
                )
            )
        if "127.0.0.1:11434/api/chat" in url:
            return _FakeHTTPResponse(
                json.dumps(
                    {
                        "message": {
                            "content": "Mavacamten reduced LVOT gradient by 36 mm Hg in NCT03470545. [PMID:39000001#c_0]"
                        }
                    }
                )
            )
        raise urllib.error.URLError(f"Unexpected test URL: {url}")

    return _fake_urlopen


def setup_function() -> None:
    clear_live_caches()


def test_fetch_live_pubmed_and_ttl_cache() -> None:
    calls: list[str] = []
    with patch("urllib.request.urlopen", side_effect=_mock_urlopen_router(calls)):
        docs1 = fetch_live_pubmed("mavacamten obstructive HCM", max_results=5)
        docs2 = fetch_live_pubmed("mavacamten obstructive HCM", max_results=5)

    assert len(docs1) == 1
    assert docs1[0].pmid == "39000001"
    assert docs1[0].year == 2024
    assert docs1[0].doi == "10.1056/NEJMoa2024001"
    assert "36 mm Hg" in docs1[0].abstract
    assert docs2 == docs1
    # Second call served from in-memory TTL/LRU cache (only 1 esearch + 1 efetch)
    assert len(calls) == 2


def test_fetch_live_europepmc_enrichment_parse() -> None:
    with patch("urllib.request.urlopen", side_effect=_mock_urlopen_router()):
        docs, meta = fetch_live_europepmc_enrichment("mavacamten HCM", max_results=10)

    assert len(docs) == 2
    assert docs[0].pmid == "39000001"
    assert docs[0].title == "Mavacamten in Symptomatic Obstructive Hypertrophic Cardiomyopathy."
    assert meta["39000001"]["cited_by_count"] == 142
    assert meta["39000001"]["pmcid"] == "PMC1111111"
    assert meta["39000001"]["is_open_access"] is True
    assert meta["39000001"]["pdf_url"] == "https://europepmc.org/articles/PMC1111111?pdf=render"
    assert meta["39000002"]["cited_by_count"] == 38
    assert meta["39000002"]["is_open_access"] is False
    assert meta["39000002"]["authors"] == ["Saberi S", "Desai MY"]


def test_fetch_live_clinical_trials_parse() -> None:
    with patch("urllib.request.urlopen", side_effect=_mock_urlopen_router()):
        studies = fetch_live_clinical_trials("mavacamten NCT03470545", max_studies=5)

    assert len(studies) == 1
    st = studies[0]
    assert st["nct_id"] == "NCT03470545"
    assert st["status"] == "COMPLETED"
    assert st["phases"] == ["PHASE3"]
    assert st["enrollment"] == 251
    assert "Mavacamten" in st["interventions"]
    assert st["lead_sponsor"] == "MyoKardia, Inc."
    assert st["url"] == "https://clinicaltrials.gov/study/NCT03470545"


def test_live_apis_fail_gracefully_when_unreachable() -> None:
    def _boom(*_args: Any, **_kwargs: Any) -> None:
        raise urllib.error.URLError("offline")

    with patch("urllib.request.urlopen", side_effect=_boom):
        assert fetch_live_pubmed("mavacamten") == []
        assert fetch_live_europepmc_enrichment("mavacamten") == ([], {})
        assert fetch_live_clinical_trials("mavacamten") == []


def test_format_bibtex() -> None:
    doc = DocumentRecord(
        pmid="39000001",
        doi="10.1056/NEJMoa2024001",
        title="Mavacamten in Obstructive HCM.",
        authors=["Iacopo Olivotto", "Artur Oreziak"],
        year=2024,
        journal="New England Journal of Medicine",
    )
    bib = format_bibtex([doc, doc])
    assert bib.count("@article{") == 1
    assert "@article{olivotto2024_39000001," in bib
    assert "author = {Iacopo Olivotto and Artur Oreziak}," in bib
    assert "doi = {10.1056/NEJMoa2024001}," in bib
    assert "pmid = {39000001}," in bib
    assert "https://pubmed.ncbi.nlm.nih.gov/39000001/" in bib


def test_optional_llm_summarize_providers() -> None:
    passage = RetrievedPassage(
        chunk=DocumentChunk(
            chunk_id="PMID:39000001#c_0",
            pmid="39000001",
            title="EXPLORER-HCM",
            text="Mavacamten improved peak VO2 by 1.4 mL/kg/min and reduced post-exercise LVOT gradient by 36 mm Hg in NCT03470545.",
            char_start=0,
            char_end=115,
            bio_entities=["NCT03470545"],
        ),
        score=0.92,
        rank=1,
    )

    assert optional_llm_summarize("mavacamten", [passage], "extractive") is None
    assert optional_llm_summarize("mavacamten", [passage], "gemini", api_key="") is None

    with patch("urllib.request.urlopen", side_effect=_mock_urlopen_router()):
        gem_out = optional_llm_summarize("mavacamten", [passage], "gemini", api_key="test-gem-key")
        oai_out = optional_llm_summarize("mavacamten", [passage], "openai", api_key="test-oai-key")
        oll_out = optional_llm_summarize("mavacamten", [passage], "ollama")

    assert gem_out and "[PMID:39000001#c_0]" in gem_out
    assert oai_out and "[PMID:39000001#c_0]" in oai_out
    assert oll_out and "[PMID:39000001#c_0]" in oll_out


class _FallbackLiveResp:
    def __init__(self, status_code: int, payload: Any) -> None:
        self.status_code = status_code
        self._payload = payload

    def json(self) -> Any:
        return self._payload


class _FallbackLiveClient:
    def __init__(self, app: Any) -> None:
        self.app = app

    def post(self, path: str, *, json: dict[str, Any], headers: dict[str, str] | None = None) -> _FallbackLiveResp:
        fn = self.app.routes_map[("POST", path)]
        try:
            if path == "/v1/live-query":
                req = LiveQueryRequest(**json)
                api_key = (headers or {}).get("X-LLM-Api-Key")
                res = fn(req, x_llm_api_key=api_key)
            elif path == "/v1/verify-claim":
                req_c = ClaimAuditRequest(**json)
                res = fn(req_c)
            else:
                raise KeyError(path)
        except HTTPException as exc:
            return _FallbackLiveResp(exc.status_code, {"detail": exc.detail})
        return _FallbackLiveResp(200, res.model_dump() if hasattr(res, "model_dump") else res)

    def get(self, path: str, *, params: dict[str, Any] | None = None) -> _FallbackLiveResp:
        try:
            if path == "/v1/trials":
                fn = self.app.routes_map[("GET", "/v1/trials")]
                res = fn(**(params or {}))
            elif path.startswith("/v1/documents/"):
                fn = self.app.routes_map[("GET", "/v1/documents/{pmid}")]
                res = fn(path.removeprefix("/v1/documents/"))
            else:
                raise KeyError(path)
        except HTTPException as exc:
            return _FallbackLiveResp(exc.status_code, {"detail": exc.detail})
        if isinstance(res, list):
            return _FallbackLiveResp(200, [r.model_dump() if hasattr(r, "model_dump") else r for r in res])
        return _FallbackLiveResp(200, res.model_dump() if hasattr(res, "model_dump") else res)


def test_live_query_and_document_endpoints() -> None:
    pipeline = SciRAGPipeline.from_corpus([CORPUS_PATH])
    app = create_app(pipeline)
    if HAS_FASTAPI:
        from fastapi.testclient import TestClient

        client: Any = TestClient(app)
    else:
        client = _FallbackLiveClient(app)

    with patch("urllib.request.urlopen", side_effect=_mock_urlopen_router()):
        resp = client.post(
            "/v1/live-query",
            json={
                "query": "Mavacamten LVOT gradient peak VO2 NCT03470545",
                "source": "live",
                "llm_provider": "gemini",
            },
            headers={"X-LLM-Api-Key": "ephemeral-secret-key"},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["source_mode"] == "live"
        assert body["live_docs_ingested"] == 2
        assert body["llm_used"] == "gemini"
        assert body["grounded_answer"]["abstained"] is False
        assert body["grounded_answer"]["status"] in {"GROUNDED", "PARTIALLY_SUPPORTED"}
        assert "39000001" in body["paper_metadata"]
        assert body["paper_metadata"]["39000001"]["cited_by_count"] == 142
        assert len(body["clinical_trials"]) == 1
        assert body["clinical_trials"][0]["nct_id"] == "NCT03470545"
        assert "@article{" in body["bibtex"]

        # Live-fetched paper is now openable via /v1/documents/{pmid} with Europe PMC metadata
        doc_resp = client.get("/v1/documents/39000001")
        assert doc_resp.status_code == 200
        doc_json = doc_resp.json()
        assert doc_json["pmid"] == "39000001"
        assert doc_json["cited_by_count"] == 142
        assert doc_json["pdf_url"] == "https://europepmc.org/articles/PMC1111111?pdf=render"

        # Claim verification also works against cached live PMID
        claim_resp = client.post(
            "/v1/verify-claim",
            json={
                "claim": "Mavacamten reduced post-exercise LVOT gradient by 36 mm Hg in NCT03470545.",
                "pmid": "39000001",
            },
        )
        assert claim_resp.status_code == 200
        assert claim_resp.json()["label"] == "SUPPORTED"

        # Out-of-corpus trap in live mode abstains cleanly instead of erroring
        trap_resp = client.post(
            "/v1/live-query",
            json={"query": "XZ-9901", "source": "live"},
        )
        assert trap_resp.status_code == 200
        assert trap_resp.json()["grounded_answer"]["abstained"] is True
        assert trap_resp.json()["grounded_answer"]["status"] == "INSUFFICIENT_EVIDENCE"

        # /v1/trials endpoint
        trials_resp = client.get("/v1/trials", params={"q": "mavacamten"})
        assert trials_resp.status_code == 200
        assert trials_resp.json()[0]["nct_id"] == "NCT03470545"


def test_ui_stripped_of_ai_fluff_and_resume_copy() -> None:
    html = (ROOT / "src" / "scirag" / "web" / "index.html").read_text(encoding="utf-8")
    assert "<title>SciRAG v2.0 Biomedical Evidence</title>" in html
    assert "<h1>SciRAG</h1>" in html
    assert "github.com/saqer-am" in html
    assert "Live PubMed + Trials" in html
    assert "Check a claim" in html
    assert "ClinicalTrials.gov matches" in html
    assert "Copy BibTeX" in html
    assert "Copy Markdown" in html

    # Stripped AI/resume copy
    assert "KCL PHARMACOLOGY" not in html
    assert "QMUL AI DRUG DISCOVERY" not in html
    assert "Standard LLM chatbots often conflate" not in html
    assert "Try Lying to SciRAG" not in html
    assert "Crafted by" not in html
