"""scirag: Neural biomedical RAG with PubMedBERT, ColBERT MaxSim, MiniLM reranking, and DeBERTa NLI verification."""

from scirag.schemas import (
    BenchmarkExample,
    CitedClaim,
    ContradictionPair,
    DocumentChunk,
    DocumentRecord,
    EvalReport,
    GroundedAnswer,
    RetrievedPassage,
    VerificationVerdict,
)

__version__ = "2.0.0"

__all__ = [
    "__version__",
    "BenchmarkExample",
    "CitedClaim",
    "ContradictionPair",
    "DocumentChunk",
    "DocumentRecord",
    "EvalReport",
    "GroundedAnswer",
    "RetrievedPassage",
    "VerificationVerdict",
]
