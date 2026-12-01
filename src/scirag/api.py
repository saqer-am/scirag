"""FastAPI service exposing the Evidence Workbench UI, corpus stats, grounded querying, ingestion, and ablation."""

from __future__ import annotations

import json
import os
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Literal

try:
    from fastapi import FastAPI, HTTPException
    from fastapi.responses import HTMLResponse

    HAS_FASTAPI = True
except ImportError:  # pragma: no cover - lightweight router fallback when fastapi is absent
    HAS_FASTAPI = False

    class HTTPException(Exception):  # type: ignore[no-redef]
        def __init__(self, status_code: int, detail: str) -> None:
            super().__init__(detail)
            self.status_code = status_code
            self.detail = detail

    class HTMLResponse(str):  # type: ignore[no-redef]
        pass

    class _AppState:
        pass

    class FastAPI:  # type: ignore[no-redef]
        """Minimal route-dispatch fallback when fastapi is not installed."""

        def __init__(self, **kwargs: Any) -> None:
            self.meta = kwargs
            self.state = _AppState()
            self.routes_map: dict[tuple[str, str], Callable[..., Any]] = {}

        def get(self, path: str, **_: Any) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
            def _dec(fn: Callable[..., Any]) -> Callable[..., Any]:
                self.routes_map[("GET", path)] = fn
                return fn

            return _dec

        def post(self, path: str, **_: Any) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
            def _dec(fn: Callable[..., Any]) -> Callable[..., Any]:
                self.routes_map[("POST", path)] = fn
                return fn

            return _dec

from scirag.eval_harness import DEFAULT_ABLATION_CONFIGS, evaluate_mode, load_benchmark
from scirag.ingest import parse_europepmc_xml, parse_jsonl, parse_markdown, parse_pubmed_xml
from scirag.nli_verifier import get_deberta_nli_scorer
from scirag.pipeline import SciRAGPipeline
from scirag.schemas import BaseModel, DocumentRecord, EvalReport, Field, GroundedAnswer


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=2)
    top_k: int = Field(default=5, ge=1, le=20)
    mode: Literal["dense", "bm25", "hybrid", "hybrid_rerank", "full"] = "hybrid_rerank"
    enable_gate: bool = True


class IngestRequest(BaseModel):
    format: Literal["records", "jsonl", "pubmed_xml", "europepmc_xml", "markdown"] = "records"
    records: list[DocumentRecord] = Field(default_factory=list)
    raw_text: str | None = None
    replace: bool = False


class IngestResponse(BaseModel):
    ingested_documents: int
    ingested_chunks: int
    total_documents: int
    total_chunks: int


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _default_corpus_path() -> Path | None:
    env_path = os.environ.get("SCIRAG_CORPUS_PATH")
    if env_path and Path(env_path).exists():
        return Path(env_path)
    rel = _repo_root() / "data" / "pubmed_real_corpus.jsonl.gz"
    return rel if rel.exists() else None


def _default_qa_path() -> Path | None:
    env_path = os.environ.get("SCIRAG_QA_PATH")
    if env_path and Path(env_path).exists():
        return Path(env_path)
    rel = _repo_root() / "data" / "benchmark_qa_100.jsonl"
    return rel if rel.exists() else None


def _default_ablation_json_path() -> Path:
    return _repo_root() / "benchmarks" / "latest_ablation.json"


def _workbench_html_path() -> Path:
    return Path(__file__).resolve().parent / "web" / "index.html"


def create_app(pipeline: SciRAGPipeline | None = None) -> FastAPI:
    """Create a FastAPI application backed by a SciRAGPipeline instance."""
    app = FastAPI(
        title="SciRAG v2.0 API",
        version="2.0.0",
        description="Neural Biomedical RAG with PubMedBERT, ColBERT MaxSim, MiniLM Cross-Encoder, and DeBERTa-v3 NLI",
    )

    if pipeline is None:
        corpus = _default_corpus_path()
        pipeline = SciRAGPipeline.from_corpus([corpus]) if corpus is not None else SciRAGPipeline()
    app.state.pipeline = pipeline

    @app.get("/", response_class=HTMLResponse)
    def workbench_ui() -> HTMLResponse:
        html_path = _workbench_html_path()
        if not html_path.exists():
            raise HTTPException(status_code=404, detail="Workbench UI HTML file not found.")
        return HTMLResponse(html_path.read_text(encoding="utf-8"))

    @app.get("/healthz")
    def healthz() -> dict[str, object]:
        pipe: SciRAGPipeline = app.state.pipeline
        nli_backend = "deberta-v3-small" if get_deberta_nli_scorer() is not None else "biomedical-nli-fallback"
        return {
            "status": "ok",
            "version": "2.0.0",
            "documents": len(pipe.documents),
            "chunks": len(pipe.chunks),
            "dense_backend": pipe.retriever.dense._active_backend,
            "nli_backend": nli_backend,
        }

    @app.get("/v1/corpus/stats")
    def corpus_stats() -> dict[str, object]:
        pipe: SciRAGPipeline = app.state.pipeline
        domains = Counter(d.domain or "untagged" for d in pipe.documents)
        years = [d.year for d in pipe.documents if d.year is not None]
        nli_backend = "deberta-v3-small" if get_deberta_nli_scorer() is not None else "biomedical-nli-fallback"
        return {
            "documents": len(pipe.documents),
            "chunks": len(pipe.chunks),
            "domains": dict(sorted(domains.items(), key=lambda kv: (-kv[1], kv[0]))),
            "year_min": min(years) if years else None,
            "year_max": max(years) if years else None,
            "dense_backend": pipe.retriever.dense._active_backend,
            "nli_backend": nli_backend,
        }

    @app.get("/v1/benchmark/summary", response_model=list[EvalReport])
    def benchmark_summary() -> list[EvalReport]:
        cached_path = _default_ablation_json_path()
        if cached_path.exists():
            payload = json.loads(cached_path.read_text(encoding="utf-8"))
            return [EvalReport(**row) for row in payload]
        return evaluate_endpoint()

    @app.post("/v1/ingest", response_model=IngestResponse)
    def ingest_endpoint(req: IngestRequest) -> IngestResponse:
        pipe: SciRAGPipeline = app.state.pipeline
        docs: list[DocumentRecord]
        if req.format == "records":
            docs = req.records
        else:
            if not req.raw_text:
                raise HTTPException(status_code=400, detail="raw_text is required for non-records format.")
            if req.format == "jsonl":
                docs = parse_jsonl(req.raw_text)
            elif req.format == "pubmed_xml":
                docs = parse_pubmed_xml(req.raw_text)
            elif req.format == "europepmc_xml":
                docs = parse_europepmc_xml(req.raw_text)
            else:
                docs = [parse_markdown(req.raw_text)]

        if not docs:
            raise HTTPException(status_code=400, detail="No valid documents parsed from request.")

        n_docs, n_chunks = pipe.add_documents(docs, replace=req.replace)
        return IngestResponse(
            ingested_documents=n_docs,
            ingested_chunks=n_chunks,
            total_documents=len(pipe.documents),
            total_chunks=len(pipe.chunks),
        )

    @app.post("/v1/query", response_model=GroundedAnswer)
    def query_endpoint(req: QueryRequest) -> GroundedAnswer:
        pipe: SciRAGPipeline = app.state.pipeline
        if not pipe.chunks:
            raise HTTPException(status_code=400, detail="Corpus index is empty; ingest documents first.")
        return pipe.query(
            req.query,
            top_k=req.top_k,
            mode=req.mode,
            enable_gate=req.enable_gate,
        )

    @app.get("/v1/evaluate", response_model=list[EvalReport])
    def evaluate_endpoint() -> list[EvalReport]:
        pipe: SciRAGPipeline = app.state.pipeline
        qa_path = _default_qa_path()
        if qa_path is None:
            raise HTTPException(status_code=404, detail="Benchmark QA file not found.")
        examples = load_benchmark(qa_path)
        return [evaluate_mode(pipe, examples, cfg) for cfg in DEFAULT_ABLATION_CONFIGS]

    return app


app = create_app()
