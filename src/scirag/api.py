"""FastAPI service exposing the Evidence Workbench UI, corpus stats, grounded querying, ingestion, and ablation."""

from __future__ import annotations

import gzip
import json
import os
import re
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Literal, Sequence

try:
    from fastapi import FastAPI, Header, HTTPException
    from fastapi.responses import HTMLResponse

    HAS_FASTAPI = True
except ImportError:  # pragma: no cover - lightweight router fallback when fastapi is absent
    HAS_FASTAPI = False

    def Header(default: Any = None, **_: Any) -> Any:  # type: ignore[no-redef]
        return default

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
from scirag.ingest import chunk_document, ingest_file, parse_europepmc_xml, parse_jsonl, parse_markdown, parse_pubmed_xml
from scirag.live_apis import (
    fetch_live_clinical_trials,
    fetch_live_europepmc_enrichment,
    fetch_live_pubmed,
    fetch_live_pubmed_by_pmid,
    fetch_live_pubmed_with_total,
    format_bibtex,
    optional_llm_summarize,
)
from scirag.nli_verifier import decompose_atomic_clauses, get_deberta_nli_scorer, heuristic_nli_probs
from scirag.pipeline import SciRAGPipeline
from scirag.retrieval import HybridRetriever
from scirag.schemas import (
    BaseModel,
    DocumentChunk,
    DocumentRecord,
    EvalReport,
    Field,
    GroundedAnswer,
    VerificationVerdict,
)
from scirag.tokenizer import extract_bio_identifiers, tokenize_biomedical
from scirag.verifier import _SENT_WINDOW_RE, _extract_numbers, _normalize_id


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=2)
    top_k: int = Field(default=5, ge=1, le=20)
    mode: Literal["dense", "bm25", "hybrid", "hybrid_rerank", "full"] = "hybrid_rerank"
    enable_gate: bool = True


class LiveQueryRequest(BaseModel):
    query: str = Field(..., min_length=2)
    top_k: int = Field(default=5, ge=1, le=50)
    mode: Literal["dense", "bm25", "hybrid", "hybrid_rerank", "full"] = "hybrid_rerank"
    enable_gate: bool = True
    source: Literal["local", "live", "hybrid_live"] = "live"
    max_live_docs: int = Field(default=25, ge=1, le=1000)
    include_trials: bool = True
    llm_provider: Literal["extractive", "gemini", "openai", "ollama"] = "extractive"
    llm_model: str | None = None


class LiveQueryResponse(BaseModel):
    grounded_answer: GroundedAnswer
    source_mode: Literal["local", "live", "hybrid_live"]
    live_docs_ingested: int = 0
    pubmed_total_count: int = 0
    all_papers: list[dict[str, Any]] = Field(default_factory=list)
    paper_metadata: dict[str, dict[str, Any]] = Field(default_factory=dict)
    clinical_trials: list[dict[str, Any]] = Field(default_factory=list)
    bibtex: str = ""
    llm_used: str = "extractive"


class HarvestRequest(BaseModel):
    query: str = Field(..., min_length=2)
    max_docs: int = Field(default=500, ge=1, le=1000)
    persist_cache: bool = True


class HarvestResponse(BaseModel):
    query: str
    pubmed_total_count: int = 0
    fetched_docs: int = 0
    newly_added_docs: int = 0
    total_local_documents: int = 0
    total_local_chunks: int = 0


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


class DocumentDetailResponse(BaseModel):
    pmid: str
    doi: str | None = None
    title: str
    authors: list[str] = Field(default_factory=list)
    year: int | None = None
    journal: str | None = None
    domain: str | None = None
    abstract: str = ""
    sections: dict[str, str] = Field(default_factory=dict)
    pubmed_url: str
    cited_by_count: int | None = None
    pmcid: str | None = None
    is_open_access: bool | None = None
    pdf_url: str | None = None


class ClaimAuditRequest(BaseModel):
    claim: str = Field(..., min_length=2)
    pmid: str | None = None
    query: str | None = None


class ClaimAuditResponse(BaseModel):
    claim: str
    label: str
    verdict_banner: str
    nli_entailment: float
    nli_contradiction: float
    nli_neutral: float
    matched_identifiers: list[str] = Field(default_factory=list)
    missing_identifiers: list[str] = Field(default_factory=list)
    evidence_pmid: str | None = None
    evidence_title: str | None = None
    evidence_text: str = ""


_CLAIM_NEGATION_RE = re.compile(r"\b(?:no|not|without|absent|absence|never|none|neither|failed)\b", re.IGNORECASE)


def _strip_pmid_prefix(raw_pmid: str) -> str:
    cleaned = raw_pmid.strip()
    if cleaned.upper().startswith("PMID:"):
        cleaned = cleaned[5:].strip()
    if "#" in cleaned:
        cleaned = cleaned.split("#", 1)[0].strip()
    return cleaned


def _build_candidate_premises(chunk_text: str, claim: str) -> list[str]:
    text = chunk_text.strip()
    if not text:
        return []
    sents = [s.strip() for s in _SENT_WINDOW_RE.split(text) if len(s.strip()) >= 12]
    if len(sents) <= 1:
        return [text]

    c_toks = set(tokenize_biomedical(claim, include_subtokens=True, remove_stopwords=True))
    c_ids = {_normalize_id(i) for i in extract_bio_identifiers(claim)}

    scored: list[tuple[float, int, str]] = []
    for idx, sent in enumerate(sents):
        s_toks = set(tokenize_biomedical(sent, include_subtokens=True, remove_stopwords=True))
        s_ids = {_normalize_id(i) for i in extract_bio_identifiers(sent)}
        tok_ov = len(c_toks & s_toks) / max(1, len(c_toks)) if c_toks else 0.0
        id_ov = len(c_ids & s_ids) / max(1, len(c_ids)) if c_ids else 0.0
        scored.append((0.65 * tok_ov + 0.35 * id_ov, -idx, sent))
    scored.sort(reverse=True)

    top_indices = [-neg_idx for _, neg_idx, _ in scored[:3]]
    candidates: list[str] = []
    for idx in top_indices:
        candidates.append(sents[idx])

    if len(top_indices) >= 2:
        pair_indices = sorted(top_indices[:2])
        candidates.append(" ".join(sents[i] for i in pair_indices))
    if top_indices[0] != 0:
        candidates.append(f"{sents[0]} {sents[top_indices[0]]}")
    if len(sents) >= 2 and top_indices[0] != 1:
        pair_1 = sorted([1, top_indices[0]])
        candidates.append(" ".join(sents[i] for i in pair_1))
    candidates.append(text)

    seen: set[str] = set()
    unique: list[str] = []
    for cand in candidates:
        if cand not in seen:
            seen.add(cand)
            unique.append(cand)
    return unique


def _has_negation_conflict(
    premise: str,
    claim: str,
    claim_ids: list[str],
    missing_nums: list[str],
) -> bool:
    if _CLAIM_NEGATION_RE.search(claim):
        return False
    p_low = premise.lower()
    for ident in claim_ids:
        esc = re.escape(ident.lower())
        if re.search(rf"\b(?:no|without|absence\s+of|lack\s+of)\s+(?:[a-z0-9-]+\s+){{0,3}}{esc}\b", p_low):
            return True
        if re.search(rf"\b{esc}\b[^.;]{{0,45}}\b(?:not\s+observed|absent|undetectable|negative)\b", p_low):
            return True
    if missing_nums and re.search(r"\b(?:no|not|without)\b", p_low) and _extract_numbers(premise):
        return True
    return False


def _audit_single_claim(
    pipe: SciRAGPipeline,
    req: ClaimAuditRequest,
    live_doc_cache: dict[str, DocumentRecord] | None = None,
) -> ClaimAuditResponse:
    claim = req.claim.strip()
    candidate_chunks: list[DocumentChunk] = []

    if req.pmid is not None and req.pmid.strip():
        target_pmid = _strip_pmid_prefix(req.pmid)
        candidate_chunks = [c for c in pipe.chunks if _strip_pmid_prefix(c.pmid) == target_pmid]
        if not candidate_chunks and live_doc_cache is not None:
            cached_doc = live_doc_cache.get(target_pmid)
            if cached_doc is None:
                cached_doc = fetch_live_pubmed_by_pmid(target_pmid)
                if cached_doc is not None:
                    live_doc_cache[target_pmid] = cached_doc
            if cached_doc is not None:
                candidate_chunks = chunk_document(cached_doc, max_chars=pipe.max_chars, overlap_chars=pipe.overlap_chars)
        if not candidate_chunks:
            if not pipe.chunks and live_doc_cache is None:
                raise HTTPException(status_code=400, detail="Corpus index is empty; ingest documents first.")
            raise HTTPException(status_code=404, detail=f"Document PMID {target_pmid} not found.")
        c_toks = set(tokenize_biomedical(claim, include_subtokens=True, remove_stopwords=True))
        candidate_chunks.sort(
            key=lambda ch: len(c_toks & set(tokenize_biomedical(ch.text, include_subtokens=True, remove_stopwords=True))),
            reverse=True,
        )
        candidate_chunks = candidate_chunks[:4]
    else:
        if not pipe.chunks:
            raise HTTPException(status_code=400, detail="Corpus index is empty; ingest documents first.")
        search_query = (req.query or claim).strip()
        passages = pipe.retriever.retrieve(search_query, top_k=5, mode="hybrid_rerank")
        candidate_chunks = [p.chunk for p in passages]

    if not candidate_chunks:
        return ClaimAuditResponse(
            claim=claim,
            label="INSUFFICIENT_EVIDENCE",
            verdict_banner="INSUFFICIENT EVIDENCE — No candidate passages retrieved from the corpus.",
            nli_entailment=0.0,
            nli_contradiction=0.0,
            nli_neutral=1.0,
            matched_identifiers=[],
            missing_identifiers=extract_bio_identifiers(claim),
            evidence_pmid=None,
            evidence_title=None,
            evidence_text="",
        )

    clauses = decompose_atomic_clauses(claim) or [claim]
    nli_scorer = get_deberta_nli_scorer()
    backend_tag = "DeBERTa-v3 NLI" if nli_scorer is not None else "Biomedical NLI"

    all_premises: list[tuple[int, str]] = []
    for c_idx, ch in enumerate(candidate_chunks):
        for prem in _build_candidate_premises(ch.text, claim):
            all_premises.append((c_idx, prem))

    scored_rows: list[tuple[int, str, float, float, float]] = []
    if nli_scorer is not None:
        nli_pairs: list[tuple[str, str]] = []
        meta_idx: list[tuple[int, str, int, int]] = []
        for c_idx, prem in all_premises:
            start = len(nli_pairs)
            for cl in clauses:
                nli_pairs.append((prem, cl))
            end = len(nli_pairs)
            meta_idx.append((c_idx, prem, start, end))
        raw_probs = nli_scorer.score_pairs(nli_pairs)
        for c_idx, prem, start, end in meta_idx:
            slice_p = raw_probs[start:end]
            p_ent = min(r[0] for r in slice_p)
            p_neu = sum(r[1] for r in slice_p) / len(slice_p)
            p_con = max(r[2] for r in slice_p)
            scored_rows.append((c_idx, prem, float(p_ent), float(p_neu), float(p_con)))
    else:
        for c_idx, prem in all_premises:
            clause_probs = [heuristic_nli_probs(prem, cl) for cl in clauses]
            p_ent = min(r[0] for r in clause_probs)
            p_neu = sum(r[1] for r in clause_probs) / len(clause_probs)
            p_con = max(r[2] for r in clause_probs)
            scored_rows.append((c_idx, prem, float(p_ent), float(p_neu), float(p_con)))

    # Evaluate per-chunk grounding so a direct entailing sentence in a chunk isn't overridden
    # by an unrelated background sentence from the same chunk.
    chunk_summaries: list[tuple[int, str, float, float, float, list[str], list[str], bool]] = []
    claim_ids = extract_bio_identifiers(claim)
    claim_nums = _extract_numbers(claim)

    for c_idx, ch in enumerate(candidate_chunks):
        rows_for_chunk = [r for r in scored_rows if r[0] == c_idx]
        evidence_full = f"{ch.title}. {ch.text}"
        ev_ids = {_normalize_id(i) for i in extract_bio_identifiers(evidence_full)}
        ev_ids.update(_normalize_id(i) for i in ch.bio_entities)
        ev_toks_exact = set(tokenize_biomedical(evidence_full, include_subtokens=False, remove_stopwords=True))

        matched_ids: list[str] = []
        missing_ids: list[str] = []
        for ident in claim_ids:
            low = _normalize_id(ident)
            if low in ev_ids or low in ev_toks_exact:
                matched_ids.append(ident)
            else:
                missing_ids.append(ident)

        ev_nums = _extract_numbers(ch.text)
        missing_nums = sorted(claim_nums - ev_nums)
        all_missing = missing_ids + missing_nums

        best_ent_row = max(rows_for_chunk, key=lambda r: (r[2], -r[4]))
        best_con_row = max(rows_for_chunk, key=lambda r: (r[4], -r[2]))

        if not all_missing and best_ent_row[2] >= 0.65:
            chosen = best_ent_row
            is_supported = True
        elif best_con_row[4] >= 0.50:
            chosen = best_con_row
            is_supported = False
        elif best_ent_row[2] >= best_con_row[4]:
            chosen = best_ent_row
            is_supported = (not all_missing) and (chosen[2] >= 0.52)
        else:
            chosen = best_con_row
            is_supported = False

        chunk_summaries.append(
            (
                c_idx,
                chosen[1],
                chosen[2],
                chosen[3],
                chosen[4],
                matched_ids,
                all_missing,
                is_supported,
            )
        )

    winner = max(
        chunk_summaries,
        key=lambda item: (
            1 if item[7] else 0,
            max(item[2], item[4]),
            -item[0],
        ),
    )
    best_c_idx, best_prem, nli_entail, nli_neutral, nli_contra, matched_ids, all_missing, _ = winner
    best_chunk = candidate_chunks[best_c_idx]
    missing_nums = sorted(claim_nums - _extract_numbers(best_chunk.text))

    if nli_scorer is None and _has_negation_conflict(best_chunk.text, claim, claim_ids, missing_nums):
        nli_contra = max(nli_contra, 0.78)
        nli_entail = min(nli_entail, 0.14)
        nli_neutral = max(0.0, 1.0 - nli_contra - nli_entail)

    if nli_contra >= 0.50 or (nli_contra > nli_entail and nli_contra >= 0.45):
        label = "CONTRADICTED"
        verdict_banner = (
            f"CONTRADICTED by PMID:{best_chunk.pmid} ({backend_tag} contradiction {(nli_contra * 100):.0f}%)"
        )
        if all_missing:
            verdict_banner += f" · ungrounded: {', '.join(all_missing)}"
    elif not all_missing and nli_entail >= 0.52:
        label = "SUPPORTED"
        verdict_banner = (
            f"SUPPORTED by PMID:{best_chunk.pmid} ({backend_tag} entailment {(nli_entail * 100):.0f}%)"
        )
    else:
        label = "UNVERIFIED"
        if all_missing:
            verdict_banner = (
                f"UNVERIFIED against PMID:{best_chunk.pmid} — ungrounded identifier(s)/value(s): {', '.join(all_missing)}"
            )
        else:
            verdict_banner = (
                f"UNVERIFIED against PMID:{best_chunk.pmid} — insufficient entailment ({(nli_entail * 100):.0f}%)"
            )

    return ClaimAuditResponse(
        claim=claim,
        label=label,
        verdict_banner=verdict_banner,
        nli_entailment=round(float(nli_entail), 4),
        nli_contradiction=round(float(nli_contra), 4),
        nli_neutral=round(float(nli_neutral), 4),
        matched_identifiers=matched_ids,
        missing_identifiers=all_missing,
        evidence_pmid=best_chunk.pmid,
        evidence_title=best_chunk.title,
        evidence_text=best_chunk.text,
    )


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


def _default_harvest_cache_path() -> Path:
    return _repo_root() / ".cache" / "harvested_pubmed.jsonl.gz"


def _workbench_html_path() -> Path:
    return Path(__file__).resolve().parent / "web" / "index.html"


def _short_authors(authors: Sequence[str]) -> str:
    if not authors:
        return ""
    if len(authors) == 1:
        return authors[0]
    if len(authors) == 2:
        return f"{authors[0]}, {authors[1]}"
    return f"{authors[0]} et al."


def _build_paper_summary(doc: DocumentRecord, meta: dict[str, Any]) -> dict[str, Any]:
    authors = doc.authors or list(meta.get("authors") or [])
    return {
        "pmid": _strip_pmid_prefix(doc.pmid),
        "title": doc.title,
        "journal": doc.journal or meta.get("journal") or "",
        "year": doc.year if doc.year is not None else meta.get("year"),
        "authors_short": _short_authors(authors),
        "cited_by_count": meta.get("cited_by_count"),
        "pmcid": meta.get("pmcid"),
        "pdf_url": meta.get("pdf_url"),
        "has_abstract": bool(
            (doc.abstract or "").strip() or any((v or "").strip() for v in doc.sections.values())
        ),
    }


def _persist_harvest_cache(cache_path: Path, new_docs: Sequence[DocumentRecord]) -> None:
    existing: list[DocumentRecord] = []
    if cache_path.exists():
        try:
            existing = ingest_file(cache_path)
        except Exception:
            existing = []
    by_pmid: dict[str, DocumentRecord] = {}
    order: list[str] = []
    for doc in list(existing) + list(new_docs):
        key = _strip_pmid_prefix(doc.pmid)
        if not key or key in by_pmid:
            continue
        by_pmid[key] = doc
        order.append(key)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(cache_path, "wt", encoding="utf-8") as fh:
        for key in order:
            fh.write(by_pmid[key].model_dump_json() + "\n")


def _merge_live_documents(
    pubmed_docs: list[DocumentRecord],
    epmc_docs: list[DocumentRecord],
    epmc_meta: dict[str, dict[str, Any]],
) -> list[DocumentRecord]:
    by_id: dict[str, DocumentRecord] = {}
    order: list[str] = []

    for doc in pubmed_docs:
        key = _strip_pmid_prefix(doc.pmid)
        meta = epmc_meta.get(key) or {}
        if not doc.doi and meta.get("doi"):
            doc.doi = meta["doi"]
        if not doc.journal and meta.get("journal"):
            doc.journal = meta["journal"]
        if doc.year is None and meta.get("year") is not None:
            doc.year = meta["year"]
        if not doc.authors and meta.get("authors"):
            doc.authors = list(meta["authors"])
        by_id[key] = doc
        order.append(key)

    for doc in epmc_docs:
        key = _strip_pmid_prefix(doc.pmid)
        if key in by_id:
            existing = by_id[key]
            if not existing.abstract.strip() and doc.abstract.strip():
                existing.abstract = doc.abstract
                if not existing.sections:
                    existing.sections = dict(doc.sections)
            continue
        by_id[key] = doc
        order.append(key)

    return [by_id[k] for k in order]


def _build_ephemeral_pipeline(
    docs: list[DocumentRecord],
    base_pipeline: SciRAGPipeline,
) -> SciRAGPipeline:
    ephemeral = SciRAGPipeline(
        retriever=HybridRetriever(use_neural=base_pipeline.retriever.dense.use_neural),
        generator=base_pipeline.generator,
        verifier=base_pipeline.verifier,
        max_chars=base_pipeline.max_chars,
        overlap_chars=base_pipeline.overlap_chars,
    )
    if docs:
        ephemeral.add_documents(docs, replace=True)
    return ephemeral


def _run_verified_query(
    active_pipe: SciRAGPipeline,
    query: str,
    *,
    top_k: int,
    mode: str,
    enable_gate: bool,
    llm_provider: str,
    llm_model: str | None,
    api_key: str | None,
) -> tuple[GroundedAnswer, str]:
    nli_backend = "deberta-v3-small" if get_deberta_nli_scorer() is not None else "biomedical-nli-fallback"
    if not active_pipe.chunks:
        empty_verdict = VerificationVerdict(
            status="INSUFFICIENT_EVIDENCE",
            abstained=True,
            abstention_reason="No matching PubMed or Europe PMC articles were found.",
            claim_verdicts=[],
            citation_precision=0.0,
            hallucination_rate=0.0,
            top_passage_confidence=0.0,
            contradictions=[],
            nli_backend=nli_backend,
        )
        return (
            GroundedAnswer(
                query=query,
                answer="INSUFFICIENT_EVIDENCE: No matching PubMed or Europe PMC articles were found.",
                status="INSUFFICIENT_EVIDENCE",
                abstained=True,
                citations=[],
                retrieved_passages=[],
                verification=empty_verdict,
                mode=mode,
                latency_ms=0.0,
                contradictions=[],
            ),
            "extractive",
        )

    if llm_provider == "extractive":
        return active_pipe.query(query, top_k=top_k, mode=mode, enable_gate=enable_gate), "extractive"

    t0 = time.perf_counter()
    passages = active_pipe.retriever.retrieve(query, top_k=top_k, mode=mode)
    if enable_gate:
        should_abstain, _, _ = active_pipe.verifier._check_abstention_gate(query, passages)
        if should_abstain:
            return active_pipe.query(query, top_k=top_k, mode=mode, enable_gate=enable_gate), "extractive"

    llm_text = optional_llm_summarize(
        query,
        passages,
        provider=llm_provider,
        api_key=api_key,
        model=llm_model,
    )
    if not llm_text:
        return active_pipe.query(query, top_k=top_k, mode=mode, enable_gate=enable_gate), "extractive"

    verdict = active_pipe.verifier.verify(
        query,
        llm_text,
        passages,
        enable_gate=enable_gate,
        check_contradictions=True,
    )
    if verdict.abstained:
        final_answer = f"INSUFFICIENT_EVIDENCE: {verdict.abstention_reason or 'Evidence insufficient.'}"
        citations: list[str] = []
    else:
        final_answer = llm_text
        seen_cids: set[str] = set()
        citations = []
        for cv in verdict.claim_verdicts:
            for cid in cv.citation_ids:
                if cid not in seen_cids:
                    seen_cids.add(cid)
                    citations.append(cid)

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    grounded = GroundedAnswer(
        query=query,
        answer=final_answer,
        status=verdict.status,
        abstained=verdict.abstained,
        citations=citations,
        retrieved_passages=passages,
        verification=verdict,
        mode=mode,
        latency_ms=latency_ms,
        contradictions=verdict.contradictions,
    )
    llm_label = f"{llm_provider}:{llm_model}" if llm_model else llm_provider
    return grounded, llm_label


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
        harvest_cache = _default_harvest_cache_path()
        if (
            harvest_cache.exists()
            and not os.environ.get("PYTEST_CURRENT_TEST")
            and os.environ.get("SCIRAG_LOAD_HARVEST_CACHE", "1") != "0"
        ):
            try:
                cached_docs = ingest_file(harvest_cache)
                if cached_docs:
                    pipeline.add_documents(cached_docs, replace=False)
            except Exception:
                pass
    app.state.pipeline = pipeline
    app.state.live_doc_cache: dict[str, DocumentRecord] = {}
    app.state.live_meta_cache: dict[str, dict[str, Any]] = {}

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

    @app.post("/v1/live-query", response_model=LiveQueryResponse)
    def live_query_endpoint(
        req: LiveQueryRequest,
        x_llm_api_key: str | None = Header(default=None, alias="X-LLM-Api-Key"),
    ) -> LiveQueryResponse:
        pipe: SciRAGPipeline = app.state.pipeline
        api_key = x_llm_api_key.strip() if isinstance(x_llm_api_key, str) and x_llm_api_key.strip() else None

        live_docs: list[DocumentRecord] = []
        epmc_meta: dict[str, dict[str, Any]] = {}
        trials: list[dict[str, Any]] = []
        pubmed_total_count = 0

        if req.source == "local":
            if not pipe.chunks:
                raise HTTPException(status_code=400, detail="Corpus index is empty; ingest documents first.")
            active_pipe = pipe
            if req.include_trials:
                trials = fetch_live_clinical_trials(req.query, max_studies=5)
        else:
            with ThreadPoolExecutor(max_workers=3) as pool:
                fut_pm = pool.submit(fetch_live_pubmed_with_total, req.query, req.max_live_docs)
                fut_epmc = pool.submit(fetch_live_europepmc_enrichment, req.query, req.max_live_docs)
                fut_trials = (
                    pool.submit(fetch_live_clinical_trials, req.query, None, 5)
                    if req.include_trials
                    else None
                )
                pm_docs, pubmed_total_count = fut_pm.result()
                epmc_docs, epmc_meta = fut_epmc.result()
                if fut_trials is not None:
                    trials = fut_trials.result()

            live_docs = _merge_live_documents(pm_docs, epmc_docs, epmc_meta)
            for doc in live_docs:
                app.state.live_doc_cache[_strip_pmid_prefix(doc.pmid)] = doc
            for pmid_key, meta_val in epmc_meta.items():
                app.state.live_meta_cache[_strip_pmid_prefix(pmid_key)] = meta_val

            if req.source == "hybrid_live":
                combined: list[DocumentRecord] = []
                seen_pmids: set[str] = set()
                for doc in list(pipe.documents) + live_docs:
                    k = _strip_pmid_prefix(doc.pmid)
                    if k not in seen_pmids:
                        seen_pmids.add(k)
                        combined.append(doc)
                active_pipe = _build_ephemeral_pipeline(combined, pipe)
            else:
                active_pipe = _build_ephemeral_pipeline(live_docs, pipe)

        grounded, llm_used = _run_verified_query(
            active_pipe,
            req.query,
            top_k=req.top_k,
            mode=req.mode,
            enable_gate=req.enable_gate,
            llm_provider=req.llm_provider,
            llm_model=req.llm_model,
            api_key=api_key,
        )

        # Enrich clinical trials with any NCT IDs discovered in top retrieved passages
        if req.include_trials and grounded.retrieved_passages and len(trials) < 5:
            extra_ncts: list[str] = []
            seen_trial_ids = {t.get("nct_id") for t in trials}
            for p in grounded.retrieved_passages[:5]:
                for m in re.findall(r"\bNCT\d{8}\b", f"{p.chunk.title} {p.chunk.text}", re.IGNORECASE):
                    up = m.upper()
                    if up not in seen_trial_ids and up not in extra_ncts:
                        extra_ncts.append(up)
            if extra_ncts:
                extra_trials = fetch_live_clinical_trials("", extra_nct_ids=extra_ncts, max_studies=5 - len(trials))
                for t in extra_trials:
                    if t.get("nct_id") not in seen_trial_ids:
                        seen_trial_ids.add(t.get("nct_id"))
                        trials.append(t)

        doc_map = {_strip_pmid_prefix(d.pmid): d for d in active_pipe.documents}
        cited_pmids: list[str] = []
        for cid in grounded.citations:
            p = _strip_pmid_prefix(cid)
            if p and p not in cited_pmids:
                cited_pmids.append(p)
        if not cited_pmids:
            for pas in grounded.retrieved_passages:
                p = _strip_pmid_prefix(pas.chunk.pmid)
                if p and p not in cited_pmids:
                    cited_pmids.append(p)

        cited_docs = [doc_map[p] for p in cited_pmids if p in doc_map]
        bibtex = format_bibtex(cited_docs)

        all_papers: list[dict[str, Any]] = []
        seen_paper_pmids: set[str] = set()
        source_docs_for_list: list[DocumentRecord] = []
        if req.source != "local":
            source_docs_for_list.extend(live_docs)
        for pas in grounded.retrieved_passages:
            p = _strip_pmid_prefix(pas.chunk.pmid)
            if p in doc_map:
                source_docs_for_list.append(doc_map[p])

        relevant_meta: dict[str, dict[str, Any]] = {}
        for doc in source_docs_for_list:
            p = _strip_pmid_prefix(doc.pmid)
            if not p or p in seen_paper_pmids:
                continue
            seen_paper_pmids.add(p)
            meta = epmc_meta.get(p) or app.state.live_meta_cache.get(p) or {}
            all_papers.append(_build_paper_summary(doc, meta))
            if meta:
                relevant_meta[p] = meta

        for pas in grounded.retrieved_passages:
            p = _strip_pmid_prefix(pas.chunk.pmid)
            if p and p not in relevant_meta:
                meta = epmc_meta.get(p) or app.state.live_meta_cache.get(p)
                if meta:
                    relevant_meta[p] = meta

        return LiveQueryResponse(
            grounded_answer=grounded,
            source_mode=req.source,
            live_docs_ingested=len(live_docs),
            pubmed_total_count=pubmed_total_count,
            all_papers=all_papers,
            paper_metadata=relevant_meta,
            clinical_trials=trials,
            bibtex=bibtex,
            llm_used=llm_used,
        )

    @app.post("/v1/harvest", response_model=HarvestResponse)
    def harvest_endpoint(req: HarvestRequest) -> HarvestResponse:
        pipe: SciRAGPipeline = app.state.pipeline
        with ThreadPoolExecutor(max_workers=2) as pool:
            fut_pm = pool.submit(fetch_live_pubmed_with_total, req.query, req.max_docs)
            fut_epmc = pool.submit(fetch_live_europepmc_enrichment, req.query, req.max_docs)
            pm_docs, pubmed_total_count = fut_pm.result()
            epmc_docs, epmc_meta = fut_epmc.result()

        merged = _merge_live_documents(pm_docs, epmc_docs, epmc_meta)
        for doc in merged:
            app.state.live_doc_cache[_strip_pmid_prefix(doc.pmid)] = doc
        for pmid_key, meta_val in epmc_meta.items():
            app.state.live_meta_cache[_strip_pmid_prefix(pmid_key)] = meta_val

        existing_pmids = {_strip_pmid_prefix(d.pmid) for d in pipe.documents}
        new_docs = [doc for doc in merged if _strip_pmid_prefix(doc.pmid) not in existing_pmids]
        if new_docs:
            pipe.add_documents(new_docs, replace=False)
            if req.persist_cache:
                _persist_harvest_cache(_default_harvest_cache_path(), new_docs)

        return HarvestResponse(
            query=req.query.strip(),
            pubmed_total_count=pubmed_total_count,
            fetched_docs=len(merged),
            newly_added_docs=len(new_docs),
            total_local_documents=len(pipe.documents),
            total_local_chunks=len(pipe.chunks),
        )

    @app.get("/v1/trials")
    def trials_endpoint(q: str = "", max_studies: int = 5) -> list[dict[str, Any]]:
        if not q.strip():
            return []
        return fetch_live_clinical_trials(q.strip(), max_studies=max(1, min(20, max_studies)))

    @app.get("/v1/documents/{pmid}", response_model=DocumentDetailResponse)
    def get_document_endpoint(pmid: str) -> DocumentDetailResponse:
        pipe: SciRAGPipeline = app.state.pipeline
        target_pmid = _strip_pmid_prefix(pmid)

        found_doc: DocumentRecord | None = None
        for doc in pipe.documents:
            if _strip_pmid_prefix(doc.pmid) == target_pmid:
                found_doc = doc
                break
        if found_doc is None:
            found_doc = app.state.live_doc_cache.get(target_pmid)
        if found_doc is None and target_pmid.isdigit() and int(target_pmid) > 0:
            found_doc = fetch_live_pubmed_by_pmid(target_pmid)
            if found_doc is not None:
                app.state.live_doc_cache[target_pmid] = found_doc

        if found_doc is not None:
            meta = app.state.live_meta_cache.get(target_pmid, {})
            return DocumentDetailResponse(
                pmid=found_doc.pmid,
                doi=found_doc.doi or meta.get("doi"),
                title=found_doc.title,
                authors=found_doc.authors or list(meta.get("authors") or []),
                year=found_doc.year if found_doc.year is not None else meta.get("year"),
                journal=found_doc.journal or meta.get("journal"),
                domain=found_doc.domain,
                abstract=found_doc.abstract,
                sections=found_doc.sections,
                pubmed_url=f"https://pubmed.ncbi.nlm.nih.gov/{found_doc.pmid}/",
                cited_by_count=meta.get("cited_by_count"),
                pmcid=meta.get("pmcid"),
                is_open_access=meta.get("is_open_access"),
                pdf_url=meta.get("pdf_url"),
            )
        raise HTTPException(status_code=404, detail=f"Document PMID {target_pmid} not found.")

    @app.post("/v1/verify-claim", response_model=ClaimAuditResponse)
    def verify_claim_endpoint(req: ClaimAuditRequest) -> ClaimAuditResponse:
        pipe: SciRAGPipeline = app.state.pipeline
        return _audit_single_claim(pipe, req, live_doc_cache=app.state.live_doc_cache)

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
