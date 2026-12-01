"""Automated 5-mode ablation harness and publication SVG chart generators for scirag v2.0."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from scirag.pipeline import SciRAGPipeline
from scirag.schemas import BenchmarkExample, EvalReport, GroundedAnswer


@dataclass(frozen=True)
class AblationConfig:
    """Configuration for a single ablation row."""

    label: str
    retrieval_mode: str
    enable_gate: bool
    check_contradictions: bool = False
    use_neural_nli: bool = False


DEFAULT_ABLATION_CONFIGS: list[AblationConfig] = [
    AblationConfig(label="BM25-Only", retrieval_mode="bm25", enable_gate=False),
    AblationConfig(label="PubMedBERT Dense-Only", retrieval_mode="dense", enable_gate=False),
    AblationConfig(label="Hybrid RRF", retrieval_mode="hybrid", enable_gate=False),
    AblationConfig(label="Hybrid RRF + MaxSim + MiniLM", retrieval_mode="hybrid_rerank", enable_gate=False),
    AblationConfig(
        label="Full Pipeline (+ DeBERTa NLI + Gate)",
        retrieval_mode="hybrid_rerank",
        enable_gate=True,
        check_contradictions=True,
        use_neural_nli=True,
    ),
]


def load_benchmark(path: str | Path) -> list[BenchmarkExample]:
    """Load a JSONL evaluation benchmark file into BenchmarkExample models."""
    examples: list[BenchmarkExample] = []
    for raw in Path(path).read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if line:
            examples.append(BenchmarkExample(**json.loads(line)))
    return examples


def _unique_ranked_pmids(answer: GroundedAnswer) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for p in answer.retrieved_passages:
        if p.chunk.pmid not in seen:
            seen.add(p.chunk.pmid)
            ordered.append(p.chunk.pmid)
    return ordered


def _recall_at_k(ranked_pmids: Sequence[str], gold_pmids: Sequence[str], k: int = 5) -> float:
    if not gold_pmids:
        return 0.0
    gold_set = set(gold_pmids)
    hits = len(set(ranked_pmids[:k]) & gold_set)
    return hits / len(gold_set)


def _mrr_at_k(ranked_pmids: Sequence[str], gold_pmids: Sequence[str], k: int = 10) -> float:
    gold_set = set(gold_pmids)
    for rank_idx, pmid in enumerate(ranked_pmids[:k], start=1):
        if pmid in gold_set:
            return 1.0 / rank_idx
    return 0.0


def _ndcg_at_k(ranked_pmids: Sequence[str], gold_pmids: Sequence[str], k: int = 10) -> float:
    gold_set = set(gold_pmids)
    if not gold_set:
        return 0.0
    dcg = 0.0
    for rank_idx, pmid in enumerate(ranked_pmids[:k], start=1):
        if pmid in gold_set:
            dcg += 1.0 / math.log2(rank_idx + 1)
    ideal_hits = min(len(gold_set), k)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


def evaluate_mode(
    pipeline: SciRAGPipeline,
    examples: Sequence[BenchmarkExample],
    config: AblationConfig,
    *,
    top_k_eval: int = 10,
) -> EvalReport:
    """Run all benchmark queries under ``config`` and aggregate retrieval + grounding metrics."""
    answerable = [ex for ex in examples if ex.answerable]
    unanswerable = [ex for ex in examples if not ex.answerable]

    recalls: list[float] = []
    mrrs: list[float] = []
    ndcgs: list[float] = []
    latencies: list[float] = []

    total_emitted_claims = 0
    valid_relevant_claims = 0
    contradiction_queries = 0
    contradictions_detected = 0

    # Abstention confusion counts (positive = should abstain, i.e., not ex.answerable)
    tp = fp = fn = 0

    cat_stats: dict[str, dict[str, list[float]]] = {}
    prev_nli_flag = pipeline.verifier.use_neural_nli
    pipeline.verifier.use_neural_nli = config.use_neural_nli

    try:
        for ex in examples:
            res = pipeline.query(
                ex.query,
                top_k=top_k_eval,
                mode=config.retrieval_mode,
                enable_gate=config.enable_gate,
                check_contradictions=config.check_contradictions,
            )
            latencies.append(res.latency_ms)
            ranked_pmids = _unique_ranked_pmids(res)
            cat_bucket = cat_stats.setdefault(ex.category, {"recall_at_5": [], "mrr_at_10": [], "abstained": []})
            cat_bucket["abstained"].append(1.0 if res.abstained else 0.0)

            if ex.answerable:
                r5 = _recall_at_k(ranked_pmids, ex.gold_pmids, k=5)
                m10 = _mrr_at_k(ranked_pmids, ex.gold_pmids, k=10)
                n10 = _ndcg_at_k(ranked_pmids, ex.gold_pmids, k=10)
                recalls.append(r5)
                mrrs.append(m10)
                ndcgs.append(n10)
                cat_bucket["recall_at_5"].append(r5)
                cat_bucket["mrr_at_10"].append(m10)

                if ex.category == "clinical_contradiction":
                    contradiction_queries += 1
                    if res.status == "CONFLICTING_EVIDENCE" or len(res.contradictions) > 0:
                        contradictions_detected += 1

                if res.abstained:
                    fp += 1
                else:
                    gold_set = set(ex.gold_pmids)
                    for cv in res.verification.claim_verdicts:
                        total_emitted_claims += 1
                        cited_pmids = {cid.replace("PMID:", "").split("#", 1)[0] for cid in cv.citation_ids}
                        if cv.supported and (cited_pmids & gold_set):
                            valid_relevant_claims += 1
            else:
                if res.abstained:
                    tp += 1
                else:
                    fn += 1
                    n_claims = max(1, len(res.verification.claim_verdicts))
                    total_emitted_claims += n_claims
    finally:
        pipeline.verifier.use_neural_nli = prev_nli_flag

    abs_prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    abs_rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    abs_f1 = (2.0 * abs_prec * abs_rec / (abs_prec + abs_rec)) if (abs_prec + abs_rec) > 0 else 0.0

    cit_prec = valid_relevant_claims / total_emitted_claims if total_emitted_claims > 0 else 0.0
    halluc_rate = (
        (total_emitted_claims - valid_relevant_claims) / total_emitted_claims
        if total_emitted_claims > 0
        else 0.0
    )
    contra_rate = (contradictions_detected / contradiction_queries) if contradiction_queries > 0 else 0.0

    per_category: dict[str, dict[str, float]] = {}
    for cat, vals in cat_stats.items():
        per_category[cat] = {
            "count": float(len(vals["abstained"])),
            "recall_at_5": round(sum(vals["recall_at_5"]) / len(vals["recall_at_5"]), 4) if vals["recall_at_5"] else 0.0,
            "mrr_at_10": round(sum(vals["mrr_at_10"]) / len(vals["mrr_at_10"]), 4) if vals["mrr_at_10"] else 0.0,
            "abstention_rate": round(sum(vals["abstained"]) / len(vals["abstained"]), 4),
        }

    return EvalReport(
        mode=config.label,
        total_queries=len(examples),
        answerable_queries=len(answerable),
        unanswerable_queries=len(unanswerable),
        recall_at_5=round(sum(recalls) / max(1, len(recalls)), 4),
        mrr_at_10=round(sum(mrrs) / max(1, len(mrrs)), 4),
        ndcg_at_10=round(sum(ndcgs) / max(1, len(ndcgs)), 4),
        citation_precision=round(cit_prec, 4),
        hallucination_rate=round(halluc_rate, 4),
        abstention_f1=round(abs_f1, 4),
        abstention_precision=round(abs_prec, 4),
        abstention_recall=round(abs_rec, 4),
        mean_latency_ms=round(sum(latencies) / max(1, len(latencies)), 2),
        contradiction_detection_rate=round(contra_rate, 4),
        per_category=per_category,
    )


def render_ablation_svg(reports: Sequence[EvalReport], out_path: str | Path) -> Path:
    """Render a publication-grade grouped bar SVG chart for the 5 ablation modes."""
    metrics: list[tuple[str, str]] = [
        ("recall_at_5", "Recall@5"),
        ("mrr_at_10", "MRR@10"),
        ("ndcg_at_10", "nDCG@10"),
        ("citation_precision", "Citation Prec."),
        ("hallucination_rate", "Hallucination (Low=Good)"),
        ("abstention_f1", "Abstention F1"),
    ]
    colors = ["#64748b", "#0ea5e9", "#6366f1", "#f59e0b", "#10b981"]

    width = 1040
    height = 490
    margin_left = 70
    margin_right = 30
    margin_top = 98
    margin_bottom = 85
    plot_w = width - margin_left - margin_right
    plot_h = height - margin_top - margin_bottom

    n_groups = len(metrics)
    n_bars = len(reports)
    group_w = plot_w / n_groups
    bar_w = min(24.0, (group_w * 0.78) / max(1, n_bars))
    group_inner_w = bar_w * n_bars + (n_bars - 1) * 4

    total_q = reports[0].total_queries if reports else 100
    ans_q = reports[0].answerable_queries if reports else 75
    unans_q = reports[0].unanswerable_queries if reports else 25

    lines: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#0f172a" rx="12"/>',
        f'<text x="{width // 2}" y="32" text-anchor="middle" fill="#f8fafc" font-family="Segoe UI, Arial, sans-serif" font-size="18" font-weight="700">SciRAG v2.0 {total_q}-Query Real PubMed Ablation Benchmark</text>',
        f'<text x="{width // 2}" y="52" text-anchor="middle" fill="#94a3b8" font-family="Segoe UI, Arial, sans-serif" font-size="12">512 Real PubMed Articles (8 Domains) | {ans_q} Answerable + {unans_q} Adversarial Trap Queries</text>',
    ]

    # 2-row compact legend
    for idx, rep in enumerate(reports):
        col = colors[idx % len(colors)]
        row = idx // 3
        col_pos = idx % 3
        lx = 90 + col_pos * 315
        ly = 68 + row * 16
        lines.append(f'<rect x="{lx}" y="{ly - 9}" width="11" height="11" rx="2" fill="{col}"/>')
        lines.append(
            f'<text x="{lx + 16}" y="{ly}" fill="#e2e8f0" font-family="Segoe UI, Arial, sans-serif" font-size="11">{rep.mode}</text>'
        )

    for step in range(0, 6):
        val = step * 0.2
        y = margin_top + plot_h - (val * plot_h)
        lines.append(f'<line x1="{margin_left}" y1="{y:.1f}" x2="{width - margin_right}" y2="{y:.1f}" stroke="#1e293b" stroke-width="1"/>')
        lines.append(
            f'<text x="{margin_left - 10}" y="{y + 4:.1f}" text-anchor="end" fill="#94a3b8" font-family="Segoe UI, Arial, sans-serif" font-size="11">{val:.1f}</text>'
        )

    for g_idx, (field, label) in enumerate(metrics):
        gx = margin_left + g_idx * group_w + (group_w - group_inner_w) / 2.0
        for b_idx, rep in enumerate(reports):
            val = float(getattr(rep, field))
            bh = max(2.0, val * plot_h)
            bx = gx + b_idx * (bar_w + 4)
            by = margin_top + plot_h - bh
            col = colors[b_idx % len(colors)]
            lines.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" rx="3" fill="{col}"/>')
            lines.append(
                f'<text x="{bx + bar_w / 2:.1f}" y="{by - 5:.1f}" text-anchor="middle" fill="#cbd5e1" font-family="Segoe UI, Arial, sans-serif" font-size="9">{val:.2f}</text>'
            )
        cx = margin_left + (g_idx + 0.5) * group_w
        lines.append(
            f'<text x="{cx:.1f}" y="{margin_top + plot_h + 24}" text-anchor="middle" fill="#e2e8f0" font-family="Segoe UI, Arial, sans-serif" font-size="11" font-weight="600">{label}</text>'
        )

    lines.append(
        f'<line x1="{margin_left}" y1="{margin_top + plot_h}" x2="{width - margin_right}" y2="{margin_top + plot_h}" stroke="#475569" stroke-width="1.5"/>'
    )
    lines.append("</svg>")

    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(lines), encoding="utf-8")
    return target


def render_rank_shift_diagnostic_svg(
    pipeline: SciRAGPipeline,
    examples: Sequence[BenchmarkExample],
    out_path: str | Path,
) -> Path:
    """Render a diagnostic SVG showing gold-PMID rank shifts across BM25, PubMedBERT, RRF, and Stage-3 Rerank."""
    sample = [ex for ex in examples if ex.answerable][:10]
    rows: list[tuple[str, int, int, int, int]] = []

    def _gold_rank(passages: Sequence, gold: set[str], cap: int = 25) -> int:
        seen: set[str] = set()
        r = 0
        for p in passages:
            if p.chunk.pmid not in seen:
                seen.add(p.chunk.pmid)
                r += 1
                if p.chunk.pmid in gold:
                    return r
        return cap

    for ex in sample:
        gold = set(ex.gold_pmids)
        b_hits = pipeline.retriever.retrieve(ex.query, top_k=25, mode="bm25")
        d_hits = pipeline.retriever.retrieve(ex.query, top_k=25, mode="dense")
        h_hits = pipeline.retriever.retrieve(ex.query, top_k=25, mode="hybrid")
        r_hits = pipeline.retriever.retrieve(ex.query, top_k=10, mode="hybrid_rerank")
        rows.append(
            (
                ex.query_id,
                _gold_rank(b_hits, gold),
                _gold_rank(d_hits, gold),
                _gold_rank(h_hits, gold),
                _gold_rank(r_hits, gold, cap=11),
            )
        )

    width = 960
    height = 68 + max(1, len(rows)) * 34 + 36
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#0f172a" rx="12"/>',
        '<text x="480" y="30" text-anchor="middle" fill="#f8fafc" font-family="Segoe UI, Arial, sans-serif" font-size="16" font-weight="700">Rank-Shift Diagnostic: Gold PMID Rank Across Retrieval Stages (Lower = Better)</text>',
        '<text x="480" y="50" text-anchor="middle" fill="#94a3b8" font-family="Segoe UI, Arial, sans-serif" font-size="11">BM25 vs PubMedBERT Dense vs Hybrid RRF vs Stage-3 ColBERT MaxSim + MiniLM Reranker</text>',
    ]

    headers = [("Query ID", 32), ("BM25", 220), ("PubMedBERT", 340), ("Hybrid RRF", 480), ("Stage-3 Rerank", 630), ("Best ΔRank", 800)]
    for text_lbl, x_pos in headers:
        lines.append(f'<text x="{x_pos}" y="76" fill="#cbd5e1" font-family="Segoe UI, Arial, sans-serif" font-size="11" font-weight="700">{text_lbl}</text>')

    for idx, (qid, rb, rd, rh, rr) in enumerate(rows):
        y = 104 + idx * 32
        lines.append(f'<line x1="28" y1="{y - 18}" x2="932" y2="{y - 18}" stroke="#1e293b" stroke-width="1"/>')
        delta = max(rb, rd) - rr
        d_col = "#10b981" if delta > 0 else "#94a3b8"
        d_txt = f"+{delta}" if delta > 0 else str(delta)
        lines.append(f'<text x="32" y="{y}" fill="#e2e8f0" font-family="Consolas, monospace" font-size="11">{qid}</text>')
        lines.append(f'<text x="220" y="{y}" fill="#94a3b8" font-family="Consolas, monospace" font-size="11">#{rb if rb <= 24 else "25+"}</text>')
        lines.append(f'<text x="340" y="{y}" fill="#38bdf8" font-family="Consolas, monospace" font-size="11">#{rd if rd <= 24 else "25+"}</text>')
        lines.append(f'<text x="480" y="{y}" fill="#818cf8" font-family="Consolas, monospace" font-size="11">#{rh if rh <= 24 else "25+"}</text>')
        lines.append(f'<text x="630" y="{y}" fill="#34d399" font-family="Consolas, monospace" font-size="11" font-weight="700">#{rr if rr <= 10 else "11+"}</text>')
        lines.append(f'<text x="800" y="{y}" fill="{d_col}" font-family="Consolas, monospace" font-size="11" font-weight="700">{d_txt}</text>')

    lines.append("</svg>")
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(lines), encoding="utf-8")
    return target


def run_ablation_suite(
    corpus_paths: Sequence[str | Path],
    qa_path: str | Path,
    *,
    out_dir: str | Path = "benchmarks",
) -> list[EvalReport]:
    """Run all 5 ablation configurations and persist JSON + SVG artifacts."""
    pipeline = SciRAGPipeline.from_corpus(corpus_paths)
    examples = load_benchmark(qa_path)
    reports = [evaluate_mode(pipeline, examples, cfg) for cfg in DEFAULT_ABLATION_CONFIGS]

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    json_path = out / "latest_ablation.json"
    json_path.write_text(
        json.dumps([r.model_dump() for r in reports], indent=2),
        encoding="utf-8",
    )
    render_ablation_svg(reports, out / "ablation_chart.svg")
    render_rank_shift_diagnostic_svg(pipeline, examples, out / "rank_shift_diagnostic.svg")
    return reports
