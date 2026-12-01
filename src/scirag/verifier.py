"""Sentence-level citation entailment verifier and deterministic abstention gate."""

from __future__ import annotations

import re
from typing import Sequence

from scirag.schemas import CitedClaim, RetrievedPassage, VerificationVerdict
from scirag.tokenizer import extract_bio_identifiers, tokenize_biomedical

_CITATION_RE = re.compile(r"\[((?:PMID:)?[^\]#]+#c_\d+)\]")
_ANY_BRACKET_CITE_RE = re.compile(r"\[[^\]]*PMID:[^\]]*\]")
_NUM_UNIT_RE = re.compile(r"\b\d+(?:\.\d+)?(?:\s*(?:nm|um|mm|mg|kg|ms|%|fold))?\b", re.IGNORECASE)

# Generic question scaffolding words excluded when measuring query content coverage.
_QUERY_SCAFFOLD_WORDS: frozenset[str] = frozenset(
    {
        "what",
        "which",
        "who",
        "whom",
        "whose",
        "where",
        "when",
        "why",
        "how",
        "does",
        "did",
        "do",
        "is",
        "are",
        "was",
        "were",
        "can",
        "could",
        "would",
        "should",
        "will",
        "many",
        "much",
        "affect",
        "affects",
        "effect",
        "effects",
        "role",
        "compare",
        "compared",
        "contrast",
        "differ",
        "different",
        "difference",
        "explain",
        "explains",
        "describe",
        "show",
        "shows",
        "showed",
        "report",
        "reported",
        "achieve",
        "achieved",
        "cause",
        "causes",
        "alter",
        "alters",
        "overcome",
        "overcomes",
        "trigger",
        "triggers",
        "prevent",
        "prevents",
        "recommend",
        "recommended",
        "recommends",
        "versus",
        "vs",
        "between",
        "against",
        "relative",
        "across",
        "within",
        "into",
        "upon",
        "without",
        "among",
        "during",
        "using",
        "used",
        "bound",
        "binding",
        "state",
        "states",
        "value",
        "values",
        "level",
        "levels",
        "rate",
        "rates",
        "risk",
        "primary",
        "specific",
        "specifically",
        "selective",
        "selectivity",
        "active",
        "inactive",
        "mutant",
        "mutation",
        "mutations",
        "variant",
        "variants",
        "allele",
        "alleles",
        "genotype",
        "genotypes",
        "carrier",
        "carriers",
        "patient",
        "patients",
        "human",
        "clinical",
        "trial",
        "trials",
        "study",
        "studies",
        "assay",
        "assays",
        "drug",
        "compound",
        "inhibitor",
        "inhibitors",
        "activator",
        "activators",
        "mechanism",
        "mechanisms",
        "structure",
        "structures",
        "crystal",
        "residue",
        "residues",
        "domain",
        "domains",
        "motif",
        "pocket",
        "protein",
        "receptor",
        "enzyme",
        "kinase",
        "gene",
        "genes",
        "cell",
        "cells",
        "cellular",
        "therapy",
        "treatment",
        "dosing",
        "dose",
        "outcomes",
        "outcome",
        "observed",
        "revealed",
        "reveal",
        "mediated",
        "driven",
        "increase",
        "increases",
        "increased",
        "reduce",
        "reduces",
        "reduced",
        "reduction",
        "high",
        "higher",
        "lower",
        "short",
        "shorter",
        "long",
        "longer",
        "form",
        "forms",
        "play",
        "arises",
        "govern",
        "granted",
        "date",
    }
)


def split_claim_sentences(answer: str) -> list[str]:
    """Split generated answer into claim sentences while keeping trailing citation tags attached."""
    text = answer.strip()
    if not text:
        return []
    # Split after sentence punctuation + optional citation tags, followed by whitespace + sentence start.
    parts = re.split(r"(?<=[.!?\]])\s+(?=[A-Z0-9(\[])", text)
    merged: list[str] = []
    for part in parts:
        p = part.strip()
        if not p:
            continue
        # If a standalone citation tag got split into its own segment, attach to previous sentence.
        if merged and re.fullmatch(r"(?:\[[^\]]+\]\s*)+", p):
            merged[-1] = f"{merged[-1]} {p}"
        else:
            merged.append(p)
    return merged


def _normalize_id(val: str) -> str:
    return val.strip().lower()


def _extract_numbers(text: str) -> set[str]:
    """Extract normalized numeric tokens (preserving digits, ignoring trailing punctuation)."""
    nums: set[str] = set()
    for m in re.finditer(r"\b\d+(?:\.\d+)?\b", text):
        nums.add(m.group(0))
    return nums


class CitationVerifier:
    """Audits every claim sentence against cited passages and enforces deterministic abstention."""

    def __init__(
        self,
        *,
        entailment_threshold: float = 0.55,
        min_top_confidence: float = 0.24,
        min_query_content_coverage: float = 0.34,
    ) -> None:
        self.entailment_threshold = entailment_threshold
        self.min_top_confidence = min_top_confidence
        self.min_query_content_coverage = min_query_content_coverage

    def _check_abstention_gate(
        self,
        query: str,
        passages: Sequence[RetrievedPassage],
    ) -> tuple[bool, str | None, float]:
        """Evaluate whether retrieved evidence suffices to answer ``query`` safely."""
        if not passages:
            return True, "No candidate passages were retrieved from the corpus.", 0.0

        top = passages[0]
        top_conf = float(top.score)

        # Build aggregate token & identifier view over top-5 passages
        top_passages = passages[:5]
        ev_texts = [f"{p.chunk.title} {p.chunk.text}" for p in top_passages]
        combined_ev = " ".join(ev_texts)

        ev_tokens_all = set(tokenize_biomedical(combined_ev, include_subtokens=True, remove_stopwords=True))
        ev_tokens_exact = set(tokenize_biomedical(combined_ev, include_subtokens=False, remove_stopwords=True))
        ev_prefixes = {tok[:5] for tok in ev_tokens_all if len(tok) >= 6}
        ev_ids = {_normalize_id(i) for i in extract_bio_identifiers(combined_ev)}
        for p in top_passages:
            ev_ids.update(_normalize_id(i) for i in p.chunk.bio_entities)

        # 1) Query bio-identifier check: every structured identifier in the query must exist in evidence.
        q_ids = [_normalize_id(i) for i in extract_bio_identifiers(query)]
        missing_q_ids = [
            qid for qid in q_ids
            if qid not in ev_ids and qid not in ev_tokens_exact and qid not in ev_tokens_all
        ]
        if missing_q_ids:
            return (
                True,
                f"Query references out-of-corpus biomedical identifier(s): {', '.join(missing_q_ids)}.",
                top_conf,
            )

        # 2) Unpublished / fabricated trial / clinical endpoint premise check
        # Flag explicit trial/regulatory assertions that are absent from retrieved passages.
        q_lower = query.lower()
        for premise_kw in ("unpublished", "fda approval", "overall survival", "hazard ratio", "progression-free survival"):
            if premise_kw in q_lower and premise_kw not in combined_ev.lower():
                return (
                    True,
                    f"Corpus lacks evidence for requested clinical/regulatory premise '{premise_kw}'.",
                    top_conf,
                )

        # 3) Salient content-word coverage across top-5 passages
        q_tokens = tokenize_biomedical(query, include_subtokens=False, remove_stopwords=True)
        salient_q = [t for t in q_tokens if t not in _QUERY_SCAFFOLD_WORDS and len(t) >= 3]
        if salient_q:
            matched_salient = sum(
                1
                for t in salient_q
                if t in ev_tokens_all or (len(t) >= 7 and t[:5] in ev_prefixes)
            )
            coverage = matched_salient / len(salient_q)
            if coverage < self.min_query_content_coverage:
                return (
                    True,
                    f"Low query-to-evidence content coverage ({coverage:.2f} < {self.min_query_content_coverage:.2f}).",
                    top_conf,
                )

        # 5) Top passage score floor (meaningful for reranker / dense scores)
        if top_conf < self.min_top_confidence and "rerank" in top.channel_scores:
            return (
                True,
                f"Top passage confidence below abstention floor ({top_conf:.3f} < {self.min_top_confidence:.3f}).",
                top_conf,
            )

        return False, None, top_conf

    def verify(
        self,
        query: str,
        answer: str,
        passages: Sequence[RetrievedPassage],
        *,
        enable_gate: bool = True,
    ) -> VerificationVerdict:
        """Audit claim sentences in ``answer`` against ``passages`` and run abstention gate."""
        passage_map: dict[str, RetrievedPassage] = {p.chunk.chunk_id: p for p in passages}
        top_conf = float(passages[0].score) if passages else 0.0

        if enable_gate:
            should_abstain, reason, top_conf = self._check_abstention_gate(query, passages)
            if should_abstain:
                return VerificationVerdict(
                    status="INSUFFICIENT_EVIDENCE",
                    abstained=True,
                    abstention_reason=reason,
                    claim_verdicts=[],
                    citation_precision=0.0,
                    hallucination_rate=0.0,
                    top_passage_confidence=top_conf,
                )

        sentences = split_claim_sentences(answer)
        if not sentences or answer.strip().upper() == "INSUFFICIENT_EVIDENCE":
            return VerificationVerdict(
                status="INSUFFICIENT_EVIDENCE",
                abstained=True,
                abstention_reason="No verifiable claim sentences produced.",
                claim_verdicts=[],
                citation_precision=0.0,
                hallucination_rate=0.0 if not sentences else 1.0,
                top_passage_confidence=top_conf,
            )

        claim_verdicts: list[CitedClaim] = []
        for sent in sentences:
            cited_ids = _CITATION_RE.findall(sent)
            # Clean sentence text without citation tags for semantic/entity checking
            claim_body = _ANY_BRACKET_CITE_RE.sub("", sent).strip()
            claim_body = _CITATION_RE.sub("", claim_body).strip()

            valid_passages = [passage_map[cid] for cid in cited_ids if cid in passage_map]
            if not cited_ids or not valid_passages:
                claim_verdicts.append(
                    CitedClaim(
                        sentence=sent,
                        citation_ids=cited_ids,
                        supported=False,
                        entailment_score=0.0,
                        matched_identifiers=[],
                        missing_identifiers=extract_bio_identifiers(claim_body),
                        reason="Missing or invalid retrieved citation tag.",
                    )
                )
                continue

            cited_text = " ".join(f"{p.chunk.title} {p.chunk.text}" for p in valid_passages)
            cited_ids_set = {_normalize_id(i) for i in extract_bio_identifiers(cited_text)}
            for p in valid_passages:
                cited_ids_set.update(_normalize_id(i) for i in p.chunk.bio_entities)
            cited_toks_exact = set(tokenize_biomedical(cited_text, include_subtokens=False, remove_stopwords=True))
            cited_toks_all = set(tokenize_biomedical(cited_text, include_subtokens=True, remove_stopwords=True))

            # 1) Biomedical identifier verification
            claim_ids = extract_bio_identifiers(claim_body)
            matched_ids: list[str] = []
            missing_ids: list[str] = []
            for ident in claim_ids:
                low = _normalize_id(ident)
                if low in cited_ids_set or low in cited_toks_exact:
                    matched_ids.append(ident)
                else:
                    missing_ids.append(ident)

            # 2) Numeric value verification (strip citation IDs first, already done in claim_body)
            claim_nums = _extract_numbers(claim_body)
            cited_nums = _extract_numbers(cited_text)
            missing_nums = sorted(claim_nums - cited_nums)

            # 3) Lexical entailment ratio
            claim_toks = tokenize_biomedical(claim_body, include_subtokens=False, remove_stopwords=True)
            if claim_toks:
                overlap = sum(1 for tok in claim_toks if tok in cited_toks_all)
                lex_entailment = overlap / len(claim_toks)
            else:
                lex_entailment = 0.0

            supported = (
                len(missing_ids) == 0
                and len(missing_nums) == 0
                and lex_entailment >= self.entailment_threshold
            )

            reasons: list[str] = []
            if missing_ids:
                reasons.append(f"ungrounded identifiers: {', '.join(missing_ids)}")
            if missing_nums:
                reasons.append(f"ungrounded numbers: {', '.join(missing_nums)}")
            if lex_entailment < self.entailment_threshold:
                reasons.append(f"low entailment ({lex_entailment:.2f} < {self.entailment_threshold:.2f})")

            claim_verdicts.append(
                CitedClaim(
                    sentence=sent,
                    citation_ids=cited_ids,
                    supported=supported,
                    entailment_score=float(min(1.0, lex_entailment)),
                    matched_identifiers=matched_ids,
                    missing_identifiers=missing_ids + missing_nums,
                    reason="; ".join(reasons) if reasons else "Verified against cited passage.",
                )
            )

        n_claims = len(claim_verdicts)
        n_supported = sum(1 for c in claim_verdicts if c.supported)
        citation_precision = n_supported / n_claims if n_claims else 0.0
        hallucination_rate = (n_claims - n_supported) / n_claims if n_claims else 0.0

        if n_supported == n_claims and n_claims > 0:
            status = "GROUNDED"
            abstained = False
            abstention_reason = None
        elif n_supported > 0:
            status = "PARTIALLY_SUPPORTED"
            abstained = False
            abstention_reason = None
        else:
            status = "INSUFFICIENT_EVIDENCE"
            abstained = enable_gate
            abstention_reason = "No generated claims were supported by retrieved passages." if enable_gate else None

        return VerificationVerdict(
            status=status,
            abstained=abstained,
            abstention_reason=abstention_reason,
            claim_verdicts=claim_verdicts,
            citation_precision=float(citation_precision),
            hallucination_rate=float(hallucination_rate),
            top_passage_confidence=top_conf,
        )
