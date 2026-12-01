"""End-to-end SciRAG pipeline orchestrating ingestion, hybrid retrieval, generation, and verification."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Iterable, Sequence

from scirag.generator import AnswerGenerator, ExtractiveGroundedSynthesizer
from scirag.ingest import chunk_document, ingest_corpus
from scirag.retrieval import HybridRetriever, TextEmbedder
from scirag.schemas import DocumentChunk, DocumentRecord, GroundedAnswer
from scirag.verifier import CitationVerifier


class SciRAGPipeline:
    """High-level biomedical RAG pipeline with retrieval, synthesis, and citation verification."""

    def __init__(
        self,
        *,
        retriever: HybridRetriever | None = None,
        generator: AnswerGenerator | None = None,
        verifier: CitationVerifier | None = None,
        max_chars: int = 900,
        overlap_chars: int = 120,
    ) -> None:
        self.retriever = retriever or HybridRetriever()
        self.generator: AnswerGenerator = generator or ExtractiveGroundedSynthesizer()
        self.verifier = verifier or CitationVerifier()
        self.max_chars = max_chars
        self.overlap_chars = overlap_chars
        self.documents: list[DocumentRecord] = []
        self.chunks: list[DocumentChunk] = []

    @classmethod
    def from_corpus(
        cls,
        paths: Iterable[str | Path],
        *,
        embedder: TextEmbedder | None = None,
        generator: AnswerGenerator | None = None,
        max_chars: int = 900,
        overlap_chars: int = 120,
    ) -> "SciRAGPipeline":
        """Create and index a pipeline from one or more corpus files or directories."""
        docs, chunks = ingest_corpus(paths, max_chars=max_chars, overlap_chars=overlap_chars)
        pipeline = cls(
            retriever=HybridRetriever(embedder=embedder),
            generator=generator,
            max_chars=max_chars,
            overlap_chars=overlap_chars,
        )
        pipeline.documents = docs
        pipeline.chunks = chunks
        pipeline.retriever.fit(chunks)
        return pipeline

    def add_documents(self, docs: Sequence[DocumentRecord], *, replace: bool = False) -> tuple[int, int]:
        """Chunk and index new DocumentRecords into the pipeline."""
        new_chunks: list[DocumentChunk] = []
        for doc in docs:
            new_chunks.extend(
                chunk_document(doc, max_chars=self.max_chars, overlap_chars=self.overlap_chars)
            )

        if replace:
            self.documents = list(docs)
            self.chunks = new_chunks
        else:
            existing_pmids = {d.pmid for d in self.documents}
            for doc in docs:
                if doc.pmid not in existing_pmids:
                    self.documents.append(doc)
                    existing_pmids.add(doc.pmid)
            existing_cids = {c.chunk_id for c in self.chunks}
            for chunk in new_chunks:
                if chunk.chunk_id not in existing_cids:
                    self.chunks.append(chunk)
                    existing_cids.add(chunk.chunk_id)

        self.retriever.fit(self.chunks)
        return len(docs), len(new_chunks)

    def query(
        self,
        query_text: str,
        *,
        top_k: int = 5,
        mode: str = "hybrid_rerank",
        enable_gate: bool = True,
        check_contradictions: bool = True,
    ) -> GroundedAnswer:
        """Execute retrieval, citation-constrained generation, and verification."""
        t0 = time.perf_counter()
        passages = self.retriever.retrieve(query_text, top_k=top_k, mode=mode)
        raw_answer = self.generator.generate(query_text, passages)
        verdict = self.verifier.verify(
            query_text,
            raw_answer,
            passages,
            enable_gate=enable_gate,
            check_contradictions=check_contradictions,
        )

        if verdict.abstained:
            final_answer = f"INSUFFICIENT_EVIDENCE: {verdict.abstention_reason or 'Evidence insufficient.'}"
            citations: list[str] = []
        else:
            final_answer = raw_answer
            seen: set[str] = set()
            citations = []
            for cv in verdict.claim_verdicts:
                for cid in cv.citation_ids:
                    if cid not in seen:
                        seen.add(cid)
                        citations.append(cid)

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return GroundedAnswer(
            query=query_text,
            answer=final_answer,
            status=verdict.status,
            abstained=verdict.abstained,
            citations=citations,
            retrieved_passages=passages,
            verification=verdict,
            mode=mode,
            latency_ms=round(latency_ms, 3),
            contradictions=verdict.contradictions,
        )
