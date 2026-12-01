"""scirag: Hybrid biomedical RAG with interaction reranking and citation verification."""

from scirag.schemas import (
    BenchmarkExample,
    CitedClaim,
    DocumentChunk,
    DocumentRecord,
    EvalReport,
    GroundedAnswer,
    RetrievedPassage,
    VerificationVerdict,
)

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "BenchmarkExample",
    "CitedClaim",
    "DocumentChunk",
    "DocumentRecord",
    "EvalReport",
    "GroundedAnswer",
    "RetrievedPassage",
    "VerificationVerdict",
]
