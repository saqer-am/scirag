"""FastAPI service exposing health, ingestion, grounded querying, and ablation evaluation."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from scirag.eval_harness import AblationConfig, evaluate_mode, load_benchmark
from scirag.ingest import parse_europepmc_xml, parse_jsonl, parse_markdown, parse_pubmed_xml
from scirag.pipeline import SciRAGPipeline
from scirag.schemas import DocumentRecord, EvalReport, GroundedAnswer


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=2)
    top_k: int = Field(default=5, ge=1, le=20)
    mode: Literal["dense", "bm25", "hybrid", "hybrid_rerank"] = "hybrid_rerank"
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


def _default_corpus_path() -> Path | None:
    env_path = os.environ.get("SCIRAG_CORPUS_PATH")
    if env_path and Path(env_path).exists():
        return Path(env_path)
    rel = Path(__file__).resolve().parents[2] / "data" / "corpus_sample" / "biomed_corpus_40.jsonl"
    return rel if rel.exists() else None


def _default_qa_path() -> Path | None:
    env_path = os.environ.get("SCIRAG_QA_PATH")
    if env_path and Path(env_path).exists():
        return Path(env_path)
    rel = Path(__file__).resolve().parents[2] / "data" / "benchmark_qa_60.jsonl"
    return rel if rel.exists() else None


def create_app(pipeline: SciRAGPipeline | None = None) -> FastAPI:
    """Create a FastAPI application backed by a SciRAGPipeline instance."""
    app = FastAPI(
        title="SciRAG API",
        version="1.0.0",
        description="Hybrid Biomedical RAG with Interaction Reranking and Citation Verification",
    )

    if pipeline is None:
        corpus = _default_corpus_path()
        pipeline = SciRAGPipeline.from_corpus([corpus]) if corpus is not None else SciRAGPipeline()
    app.state.pipeline = pipeline

    @app.get("/healthz")
    def healthz() -> dict[str, object]:
        pipe: SciRAGPipeline = app.state.pipeline
        return {
            "status": "ok",
            "documents": len(pipe.documents),
            "chunks": len(pipe.chunks),
        }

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
        configs = [
            AblationConfig("Dense-Only", "dense", False),
            AblationConfig("BM25-Only", "bm25", False),
            AblationConfig("Hybrid RRF", "hybrid", False),
            AblationConfig("Hybrid RRF + Reranker + Gate", "hybrid_rerank", True),
        ]
        return [evaluate_mode(pipe, examples, cfg) for cfg in configs]

    return app


app = create_app()
