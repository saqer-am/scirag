"""Locate the external corpus, embedding shards and benchmark files."""

from __future__ import annotations

import os
from pathlib import Path

CORPUS_PATH = Path("data") / "pubmed_real_corpus.jsonl.gz"


def resolve_resource_root() -> Path:
    """Prefer a configured resource tree, then the launch directory, then the checkout."""
    home = os.environ.get("SCIRAG_HOME")
    roots = [Path.cwd(), Path(__file__).resolve().parents[2]]
    if home:
        roots.insert(0, Path(home).expanduser().resolve())
    for root in roots:
        if (root / CORPUS_PATH).is_file():
            return root
    # An empty installation can still ingest documents and write its harvest cache.
    return roots[0]


def resolve_data_dir(data_dir: str | Path | None = None) -> Path:
    """Keep explicit index paths independent of the default corpus location."""
    return Path(data_dir) if data_dir is not None else resolve_resource_root() / "data"
