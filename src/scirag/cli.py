"""Command-line interface for scirag ingestion, grounded Q&A, and ablation benchmarking."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from scirag.eval_harness import run_ablation_suite
from scirag.ingest import ingest_corpus
from scirag.paths import CORPUS_PATH, resolve_resource_root
from scirag.pipeline import SciRAGPipeline


def _default_data_paths() -> tuple[Path, Path]:
    root = resolve_resource_root()
    return (
        root / CORPUS_PATH,
        root / "data" / "benchmark_qa_100.jsonl",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="scirag", description="SciRAG Biomedical Hybrid RAG CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ingest = sub.add_parser("ingest", help="Ingest XML/Markdown/JSONL documents into chunks JSONL.")
    p_ingest.add_argument("inputs", nargs="+", help="Input files or directories.")
    p_ingest.add_argument("--out", default=None, help="Optional path to write chunk JSONL.")
    p_ingest.add_argument("--max-chars", type=int, default=520)
    p_ingest.add_argument("--overlap-chars", type=int, default=100)

    p_ask = sub.add_parser("ask", help="Query the biomedical RAG pipeline.")
    p_ask.add_argument("query", help="Biomedical question.")
    p_ask.add_argument("--corpus", nargs="+", default=None, help="Corpus path(s). Defaults to 512-article real PubMed corpus.")
    p_ask.add_argument("--mode", choices=["dense", "bm25", "hybrid", "hybrid_rerank"], default="hybrid_rerank")
    p_ask.add_argument("--top-k", type=int, default=5)
    p_ask.add_argument("--no-gate", action="store_true", help="Disable the threshold-based abstention gate.")
    p_ask.add_argument("--json", action="store_true", dest="as_json", help="Print full JSON response.")

    p_bench = sub.add_parser("benchmark", help="Run 5-mode ablation suite on the 100-query real PubMed benchmark.")
    p_bench.add_argument("--corpus", nargs="+", default=None, help="Corpus path(s).")
    p_bench.add_argument("--qa", default=None, help="Benchmark QA JSONL path.")
    p_bench.add_argument("--out-dir", default=resolve_resource_root() / "benchmarks", help="Output directory for JSON and SVG.")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    default_corpus, default_qa = _default_data_paths()

    if args.command == "ingest":
        docs, chunks = ingest_corpus(args.inputs, max_chars=args.max_chars, overlap_chars=args.overlap_chars)
        if args.out:
            out_path = Path(args.out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(
                "\n".join(c.model_dump_json() for c in chunks) + "\n",
                encoding="utf-8",
            )
        print(json.dumps({"documents": len(docs), "chunks": len(chunks)}, indent=2))
        return 0

    if args.command == "ask":
        corpus_paths = args.corpus or [default_corpus]
        pipeline = SciRAGPipeline.from_corpus(corpus_paths)
        res = pipeline.query(
            args.query,
            top_k=args.top_k,
            mode=args.mode,
            enable_gate=not args.no_gate,
        )
        if args.as_json:
            print(res.model_dump_json(indent=2))
        else:
            print(f"[{res.status}] (mode={res.mode}, abstained={res.abstained}, {res.latency_ms:.1f} ms)")
            print(res.answer)
            if res.citations:
                print(f"Citations: {', '.join(res.citations)}")
        return 0

    if args.command == "benchmark":
        corpus_paths = args.corpus or [default_corpus]
        qa_path = args.qa or default_qa
        reports = run_ablation_suite(corpus_paths, qa_path, out_dir=args.out_dir)
        header = f"{'Mode':30s} | {'R@5':>6s} | {'MRR@10':>6s} | {'nDCG@10':>7s} | {'CitPrec':>7s} | {'Halluc':>6s} | {'AbsF1':>6s} | {'ms':>6s}"
        print(header)
        print("-" * len(header))
        for r in reports:
            print(
                f"{r.mode:30s} | {r.recall_at_5:6.3f} | {r.mrr_at_10:6.3f} | {r.ndcg_at_10:7.3f} | "
                f"{r.citation_precision:7.3f} | {r.hallucination_rate:6.3f} | {r.abstention_f1:6.3f} | {r.mean_latency_ms:6.2f}"
            )
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
