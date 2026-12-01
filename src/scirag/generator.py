"""Citation-constrained biomedical answer synthesis with offline and optional API providers."""

from __future__ import annotations

import os
import re
from typing import Protocol, Sequence

import httpx

from scirag.schemas import RetrievedPassage
from scirag.tokenizer import extract_bio_identifiers, tokenize_biomedical

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[])")
_CITATION_TAG_RE = re.compile(r"\[PMID:[^\]]+\]")


class AnswerGenerator(Protocol):
    """Protocol for citation-constrained RAG answer generators."""

    def generate(self, query: str, passages: Sequence[RetrievedPassage]) -> str:
        """Synthesize a grounded answer citing ``[PMID:xxxx#c_i]`` tags from ``passages``."""
        ...


def _split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_SPLIT_RE.split(text.strip()) if s.strip()]


class ExtractiveGroundedSynthesizer:
    """Deterministic offline generator emitting concise claims strictly anchored to retrieved chunks."""

    def __init__(self, max_claims: int = 3, min_relative_score: float = 0.72) -> None:
        self.max_claims = max_claims
        self.min_relative_score = min_relative_score

    def generate(self, query: str, passages: Sequence[RetrievedPassage]) -> str:
        """Select the highest-scoring evidence sentences and format them with ``[PMID:xxxx#c_i]`` tags."""
        if not passages:
            return "Insufficient evidence in the indexed corpus to answer this query."

        q_tokens = set(tokenize_biomedical(query, include_subtokens=True, remove_stopwords=True))
        q_ids = {i.lower() for i in extract_bio_identifiers(query)}

        scored_sentences: list[tuple[float, str, str]] = []
        seen_norms: list[set[str]] = []

        for rank_idx, passage in enumerate(passages[:5], start=1):
            rank_bonus = 1.0 / (1.0 + 0.40 * (rank_idx - 1))
            for sent in _split_sentences(passage.chunk.text):
                if sent.lstrip().startswith("(Funded by") or sent.lstrip().startswith("Clinical Trial Registration"):
                    continue
                s_tokens = set(tokenize_biomedical(sent, include_subtokens=True, remove_stopwords=True))
                if not s_tokens:
                    continue
                s_ids = {i.lower() for i in extract_bio_identifiers(sent)}
                lex_overlap = len(q_tokens & s_tokens) / max(1, len(q_tokens))
                id_overlap = (len(q_ids & s_ids) / len(q_ids)) if q_ids else 0.0
                has_quant = 0.08 if re.search(r"\b\d+(?:\.\d+)?\s*(?:nm|um|mm|mg|ms|%|fold|a)\b", sent, re.I) else 0.0
                score = (0.45 * lex_overlap + 0.35 * id_overlap + has_quant + 0.25 * rank_bonus)
                scored_sentences.append((score, sent, passage.chunk.chunk_id))

        if not scored_sentences:
            top = passages[0].chunk
            return f"{top.text.strip()} [{top.chunk_id}]"

        scored_sentences.sort(key=lambda item: item[0], reverse=True)
        best_score = scored_sentences[0][0]
        score_floor = best_score * self.min_relative_score
        selected_lines: list[str] = []
        used_cids: set[str] = set()
        used_pmids: set[str] = set()

        # First pass: prefer distinct PMIDs & chunks above relative relevance floor for multi-study coverage.
        for sc, sent, cid in scored_sentences:
            if selected_lines and sc < score_floor:
                continue
            s_toks = set(tokenize_biomedical(sent, include_subtokens=False, remove_stopwords=True))
            if any(len(s_toks & prev) / max(1, len(s_toks | prev)) > 0.72 for prev in seen_norms):
                continue
            pmid = cid.replace("PMID:", "").split("#", 1)[0]
            if pmid in used_pmids and len(selected_lines) < min(self.max_claims, len(passages)):
                continue
            if cid in used_cids and len(selected_lines) < min(self.max_claims, len(passages)):
                continue
            seen_norms.append(s_toks)
            used_cids.add(cid)
            used_pmids.add(pmid)
            clean_sent = sent.rstrip(".") + "."
            selected_lines.append(f"{clean_sent} [{cid}]")
            if len(selected_lines) >= self.max_claims:
                break

        if len(selected_lines) < self.max_claims:
            for sc, sent, cid in scored_sentences:
                if selected_lines and sc < score_floor:
                    continue
                s_toks = set(tokenize_biomedical(sent, include_subtokens=False, remove_stopwords=True))
                if any(len(s_toks & prev) / max(1, len(s_toks | prev)) > 0.72 for prev in seen_norms):
                    continue
                seen_norms.append(s_toks)
                clean_sent = sent.rstrip(".") + "."
                selected_lines.append(f"{clean_sent} [{cid}]")
                if len(selected_lines) >= self.max_claims:
                    break

        return " ".join(selected_lines)


def _format_context_block(passages: Sequence[RetrievedPassage]) -> str:
    blocks = []
    for p in passages:
        blocks.append(f"[{p.chunk.chunk_id}] ({p.chunk.section}) {p.chunk.title}: {p.chunk.text}")
    return "\n".join(blocks)


class OpenAICompatibleProvider:
    """Optional citation-constrained generator calling an OpenAI-compatible Chat Completions endpoint."""

    def __init__(
        self,
        *,
        model: str = "gpt-4o-mini",
        api_key: str | None = None,
        base_url: str = "https://api.openai.com/v1",
        timeout_s: float = 30.0,
    ) -> None:
        self.model = model
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s

    def generate(self, query: str, passages: Sequence[RetrievedPassage]) -> str:
        if not self.api_key:
            raise RuntimeError("OPENAI_API_KEY is required for OpenAICompatibleProvider.")
        context = _format_context_block(passages)
        system_msg = (
            "You are a biomedical research assistant. Answer ONLY using the provided passages. "
            "Every claim sentence MUST end with an exact citation tag such as [PMID:123456#c_0]. "
            "If the passages do not contain enough evidence, reply exactly: INSUFFICIENT_EVIDENCE."
        )
        payload = {
            "model": self.model,
            "temperature": 0.0,
            "messages": [
                {"role": "system", "content": system_msg},
                {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {query}"},
            ],
        }
        with httpx.Client(timeout=self.timeout_s) as client:
            resp = client.post(
                f"{self.base_url}/chat/completions",
                headers={"Authorization": f"Bearer {self.api_key}"},
                json=payload,
            )
            resp.raise_for_status()
            data = resp.json()
        return data["choices"][0]["message"]["content"].strip()


class GeminiProvider:
    """Optional citation-constrained generator calling the Google Gemini REST API via httpx."""

    def __init__(
        self,
        *,
        model: str = "gemini-2.5-flash",
        api_key: str | None = None,
        timeout_s: float = 30.0,
    ) -> None:
        self.model = model
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY", "")
        self.timeout_s = timeout_s

    def generate(self, query: str, passages: Sequence[RetrievedPassage]) -> str:
        if not self.api_key:
            raise RuntimeError("GEMINI_API_KEY is required for GeminiProvider.")
        context = _format_context_block(passages)
        prompt = (
            "Answer ONLY using the provided biomedical passages. "
            "Every claim sentence MUST include an exact citation tag like [PMID:123456#c_0]. "
            "If the passages lack sufficient evidence, output INSUFFICIENT_EVIDENCE.\n\n"
            f"Passages:\n{context}\n\nQuestion: {query}"
        )
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
        with httpx.Client(timeout=self.timeout_s) as client:
            resp = client.post(
                url,
                params={"key": self.api_key},
                json={
                    "contents": [{"parts": [{"text": prompt}]}],
                    "generationConfig": {"temperature": 0.0},
                },
            )
            resp.raise_for_status()
            data = resp.json()
        return data["candidates"][0]["content"]["parts"][0]["text"].strip()
