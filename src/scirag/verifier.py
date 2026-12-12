"""Sentence-level NLI claim verification, contradiction detection and threshold-based abstention."""

from __future__ import annotations

import re
from typing import Sequence

from scirag.nli_verifier import (
    DeBERTaNLIScorer,
    decompose_atomic_clauses,
    detect_inter_study_contradictions,
    get_deberta_nli_scorer,
    heuristic_nli_probs,
)
from scirag.schemas import CitedClaim, ContradictionPair, RetrievedPassage, VerificationVerdict
from scirag.tokenizer import extract_bio_identifiers, tokenize_biomedical

_CITATION_RE = re.compile(r"\[((?:PMID:)?[^\]#]+#c_\d+)\]")
_ANY_BRACKET_CITE_RE = re.compile(r"\[[^\]]*PMID:[^\]]*\]")
_SENT_WINDOW_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[])")
_DRUG_OR_ENTITY_SUFFIX_RE = re.compile(
    r"\b[a-z]{3,}(?:mab|nib|parib|glutide|ciclib|zomib|platin|rubicin|coplan|statin|grelor|flozin|desivir)\b",
    re.IGNORECASE,
)
_DISEASE_ANCHOR_RE = re.compile(
    r"\b(?:glioblastoma|myeloma|alzheimer|tauopathy|dementia|cirrhosis|melanoma|amyloidosis|sleep\s+apnea)\b",
    re.IGNORECASE,
)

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
        "confirm",
        "confirms",
        "conflicting",
        "evidence",
        "results",
        "findings",
    }
)


def split_claim_sentences(answer: str) -> list[str]:
    """Split generated answer into claim sentences while keeping trailing citation tags attached."""
    text = answer.strip()
    if not text:
        return []
    parts = re.split(r"(?<=[.!?\]])\s+(?=[A-Z0-9(\[])", text)
    merged: list[str] = []
    for part in parts:
        p = part.strip()
        if not p:
            continue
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


def _select_premise_window(cited_text: str, hypothesis: str, max_sents: int = 1) -> str:
    """Select the top-matching sentence(s) inside ``cited_text`` for focused NLI scoring."""
    sents = [s.strip() for s in _SENT_WINDOW_RE.split(cited_text.strip()) if len(s.strip()) >= 12]
    if len(sents) <= max_sents:
        return cited_text
    h_toks = set(tokenize_biomedical(hypothesis, include_subtokens=True, remove_stopwords=True))
    if not h_toks:
        return " ".join(sents[:max_sents])
    scored: list[tuple[float, int, str]] = []
    for idx, s in enumerate(sents):
        s_toks = set(tokenize_biomedical(s, include_subtokens=True, remove_stopwords=True))
        ov = len(h_toks & s_toks) / max(1, len(h_toks))
        scored.append((ov, -idx, s))
    scored.sort(reverse=True)
    chosen_indices = sorted(-neg_idx for _, neg_idx, _ in scored[:max_sents])
    return " ".join(sents[i] for i in chosen_indices)


class CitationVerifier:
    """Audit atomic claims using NLI, entity and numeric grounding, and evidence thresholds."""

    def __init__(
        self,
        *,
        entailment_threshold: float = 0.52,
        min_top_confidence: float = 0.24,
        min_query_content_coverage: float = 0.25,
        contradiction_threshold: float = 0.62,
        use_neural_nli: bool = True,
    ) -> None:
        self.entailment_threshold = entailment_threshold
        self.min_top_confidence = min_top_confidence
        self.min_query_content_coverage = min_query_content_coverage
        self.contradiction_threshold = contradiction_threshold
        self.use_neural_nli = use_neural_nli
        self._nli_scorer: DeBERTaNLIScorer | None = None

    def _get_nli_scorer(self) -> DeBERTaNLIScorer | None:
        if not self.use_neural_nli:
            return None
        if self._nli_scorer is None:
            self._nli_scorer = get_deberta_nli_scorer()
        return self._nli_scorer

    @property
    def nli_backend(self) -> str:
        """Report the scorer selected by this verifier, including explicit offline mode."""
        return "deberta-v3-small" if self._get_nli_scorer() is not None else "biomedical-nli-fallback"

    def _check_abstention_gate(
        self,
        query: str,
        passages: Sequence[RetrievedPassage],
    ) -> tuple[bool, str | None, float]:
        """Check evidence coverage and the top reranked passage against configured thresholds."""
        if not passages:
            return True, "No candidate passages were retrieved from the corpus.", 0.0

        top = passages[0]
        top_conf = float(top.score)

        top_passages = passages[:10]
        ev_texts = [f"{p.chunk.title} {p.chunk.text}" for p in top_passages]
        combined_ev = " ".join(ev_texts)

        ev_tokens_all = set(tokenize_biomedical(combined_ev, include_subtokens=True, remove_stopwords=True))
        ev_tokens_exact = set(tokenize_biomedical(combined_ev, include_subtokens=False, remove_stopwords=True))
        ev_prefixes = {tok[:5] for tok in ev_tokens_all if len(tok) >= 6}
        ev_ids = {_normalize_id(i) for i in extract_bio_identifiers(combined_ev)}
        for p in top_passages:
            ev_ids.update(_normalize_id(i) for i in p.chunk.bio_entities)

        # 1) Query bio-identifier check: every structured identifier in the query must exist in retrieved evidence.
        q_ids = [_normalize_id(i) for i in extract_bio_identifiers(query)]
        missing_q_ids = [
            qid
            for qid in q_ids
            if qid not in ev_ids and qid not in ev_tokens_exact and qid not in ev_tokens_all
        ]
        if missing_q_ids:
            return (
                True,
                f"Query references out-of-corpus biomedical identifier(s): {', '.join(missing_q_ids)}.",
                top_conf,
            )

        # 2) Check named drugs and disease anchors in the retrieved evidence.
        evidence_lower = combined_ev.lower()
        for rx in (_DRUG_OR_ENTITY_SUFFIX_RE, _DISEASE_ANCHOR_RE):
            for m in rx.finditer(query):
                term = m.group(0).lower()
                if term not in evidence_lower:
                    return (
                        True,
                        f"Query references out-of-corpus therapeutic/disease entity '{m.group(0)}'.",
                        top_conf,
                    )

        # 3) Explicit ungrounded/unpublished regulatory premise trap check
        q_lower = query.lower()
        for premise_kw in ("unpublished", "secret phase", "internal dossier", "fda approval date"):
            if premise_kw in q_lower and premise_kw not in evidence_lower:
                return (
                    True,
                    f"Corpus lacks evidence for requested clinical/regulatory premise '{premise_kw}'.",
                    top_conf,
                )

        # 4) Salient content-word coverage (relaxed when dense similarity is strong)
        q_tokens = tokenize_biomedical(query, include_subtokens=False, remove_stopwords=True)
        salient_q = [t for t in q_tokens if t not in _QUERY_SCAFFOLD_WORDS and len(t) >= 3]
        dense_sim = float(top.channel_scores.get("dense", 0.0))
        if salient_q:
            matched_salient = sum(
                1
                for t in salient_q
                if t in ev_tokens_all or (len(t) >= 7 and t[:5] in ev_prefixes)
            )
            coverage = matched_salient / len(salient_q)
            effective_floor = self.min_query_content_coverage if dense_sim < 0.65 else max(0.15, self.min_query_content_coverage - 0.10)
            if coverage < effective_floor:
                return (
                    True,
                    f"Low query-to-evidence content coverage ({coverage:.2f} < {effective_floor:.2f}).",
                    top_conf,
                )

        # 5) Apply the score floor only to reranked passages.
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
        check_contradictions: bool = True,
    ) -> VerificationVerdict:
        """Audit atomic claims in ``answer`` against ``passages``, detect contradictions, and gate abstention."""
        passage_map: dict[str, RetrievedPassage] = {p.chunk.chunk_id: p for p in passages}
        top_conf = float(passages[0].score) if passages else 0.0
        nli_scorer = self._get_nli_scorer()
        nli_backend = "deberta-v3-small" if nli_scorer is not None else "biomedical-nli-fallback"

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
                    contradictions=[],
                    nli_backend=nli_backend,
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
                contradictions=[],
                nli_backend=nli_backend,
            )

        # Pre-collect atomic NLI pairs for batched GPU evaluation
        parsed_claims: list[dict[str, object]] = []
        nli_batch_pairs: list[tuple[str, str]] = []
        nli_slice_map: list[tuple[int, int]] = []

        for sent in sentences:
            cited_ids = _CITATION_RE.findall(sent)
            claim_body = _ANY_BRACKET_CITE_RE.sub("", sent).strip()
            claim_body = _CITATION_RE.sub("", claim_body).strip()
            valid_passages = [passage_map[cid] for cid in cited_ids if cid in passage_map]

            if not cited_ids or not valid_passages:
                parsed_claims.append(
                    {
                        "sent": sent,
                        "cited_ids": cited_ids,
                        "claim_body": claim_body,
                        "valid_passages": [],
                    }
                )
                nli_slice_map.append((0, 0))
                continue

            cited_text = " ".join(f"{p.chunk.title}. {p.chunk.text}" for p in valid_passages)
            clauses = decompose_atomic_clauses(claim_body)
            start_idx = len(nli_batch_pairs)
            for cl in clauses:
                premise_win = _select_premise_window(cited_text, cl, max_sents=1)
                nli_batch_pairs.append((premise_win, cl))
            end_idx = len(nli_batch_pairs)
            nli_slice_map.append((start_idx, end_idx))

            parsed_claims.append(
                {
                    "sent": sent,
                    "cited_ids": cited_ids,
                    "claim_body": claim_body,
                    "valid_passages": valid_passages,
                    "cited_text": cited_text,
                }
            )

        nli_scores: list[tuple[float, float, float]] = []
        if nli_batch_pairs:
            if nli_scorer is not None:
                nli_scores = nli_scorer.score_pairs(nli_batch_pairs)
            else:
                nli_scores = [heuristic_nli_probs(p, h) for p, h in nli_batch_pairs]

        claim_verdicts: list[CitedClaim] = []
        for idx, info in enumerate(parsed_claims):
            sent = str(info["sent"])
            cited_ids = list(info["cited_ids"])  # type: ignore[arg-type]
            claim_body = str(info["claim_body"])
            valid_passages = list(info["valid_passages"])  # type: ignore[arg-type]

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
                        nli_entailment=0.0,
                        nli_neutral=1.0,
                        nli_contradiction=0.0,
                        nli_label="neutral",
                    )
                )
                continue

            cited_text = str(info["cited_text"])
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

            # 2) Numeric value verification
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

            # 4) Neural NLI atomic clause verification
            s_i, e_i = nli_slice_map[idx]
            clause_probs = nli_scores[s_i:e_i]
            if clause_probs:
                nli_entail = min(p[0] for p in clause_probs)
                nli_neutral = sum(p[1] for p in clause_probs) / len(clause_probs)
                nli_contra = max(p[2] for p in clause_probs)
            else:
                nli_entail, nli_neutral, nli_contra = 0.0, 1.0, 0.0

            if nli_contra >= 0.50:
                nli_label = "contradiction"
            elif nli_entail >= 0.50:
                nli_label = "entailment"
            else:
                nli_label = "neutral"

            effective_entail = max(nli_entail, lex_entailment) if nli_scorer is None else (0.72 * nli_entail + 0.28 * lex_entailment)
            effective_entail = float(min(1.0, max(0.0, effective_entail)))

            supported = (
                len(missing_ids) == 0
                and len(missing_nums) == 0
                and effective_entail >= self.entailment_threshold
                and nli_contra < 0.55
            )

            reasons: list[str] = []
            if missing_ids:
                reasons.append(f"ungrounded identifiers: {', '.join(missing_ids)}")
            if missing_nums:
                reasons.append(f"ungrounded numbers: {', '.join(missing_nums)}")
            if nli_contra >= 0.55:
                reasons.append(f"NLI contradiction ({nli_contra:.2f})")
            if effective_entail < self.entailment_threshold:
                reasons.append(f"low entailment ({effective_entail:.2f} < {self.entailment_threshold:.2f})")

            claim_verdicts.append(
                CitedClaim(
                    sentence=sent,
                    citation_ids=cited_ids,
                    supported=supported,
                    entailment_score=round(effective_entail, 4),
                    matched_identifiers=matched_ids,
                    missing_identifiers=missing_ids + missing_nums,
                    reason="; ".join(reasons) if reasons else f"Verified via {nli_backend} + bio-entity grounding.",
                    nli_entailment=round(float(nli_entail), 4),
                    nli_neutral=round(float(nli_neutral), 4),
                    nli_contradiction=round(float(nli_contra), 4),
                    nli_label=nli_label,
                )
            )

        n_claims = len(claim_verdicts)
        n_supported = sum(1 for c in claim_verdicts if c.supported)
        citation_precision = n_supported / n_claims if n_claims else 0.0
        hallucination_rate = (n_claims - n_supported) / n_claims if n_claims else 0.0

        contradictions: list[ContradictionPair] = []
        if check_contradictions and n_supported > 0 and len(passages) >= 2:
            contradictions = detect_inter_study_contradictions(
                passages,
                query=query,
                scorer=nli_scorer,
                contradiction_threshold=self.contradiction_threshold,
            )

        if n_supported == 0:
            status = "INSUFFICIENT_EVIDENCE"
            abstained = enable_gate
            abstention_reason = "No generated claims were supported by retrieved passages." if enable_gate else None
        elif contradictions:
            status = "CONFLICTING_EVIDENCE"
            abstained = False
            abstention_reason = None
        elif n_supported == n_claims:
            status = "GROUNDED"
            abstained = False
            abstention_reason = None
        else:
            status = "PARTIALLY_SUPPORTED"
            abstained = False
            abstention_reason = None

        return VerificationVerdict(
            status=status,
            abstained=abstained,
            abstention_reason=abstention_reason,
            claim_verdicts=claim_verdicts,
            citation_precision=round(float(citation_precision), 4),
            hallucination_rate=round(float(hallucination_rate), 4),
            top_passage_confidence=top_conf,
            contradictions=contradictions,
            nli_backend=nli_backend,
        )
