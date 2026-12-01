"""Neural NLI atomic claim verifier and inter-study clinical contradiction detector.

Uses ``cross-encoder/nli-deberta-v3-small`` when PyTorch/transformers are available
and provides a deterministic biomedical NLI fallback for CPU-only CI environments.
"""

from __future__ import annotations

import logging
import math
import re
from typing import Sequence

from scirag.neural_retrieval import _select_device, transformers_available
from scirag.schemas import ContradictionPair, RetrievedPassage
from scirag.tokenizer import extract_bio_identifiers, tokenize_biomedical

logger = logging.getLogger(__name__)

NLI_MODEL_ID = "cross-encoder/nli-deberta-v3-small"
_NLI_SINGLETON: "DeBERTaNLIScorer | None" = None

_CLAUSE_SPLIT_RE = re.compile(r"(?<=[.;!?])\s+(?=[A-Z0-9(\[])|,\s+(?:whereas|while|although|however|but)\s+", re.IGNORECASE)
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[])")

_POSITIVE_OUTCOME_RE = re.compile(
    r"\b(?:significant(?:ly)?\s+(?:improv|reduc|lower|increas|prolong|superior|benefit)|"
    r"met\s+(?:its\s+|the\s+)?primary\s+endpoint|superior(?:ity)?|effective|efficacy|"
    r"reduced\s+risk|hazard\s+ratio\s+(?:of\s+)?0\.\d+)\b",
    re.IGNORECASE,
)
_NEGATIVE_OUTCOME_RE = re.compile(
    r"\b(?:no\s+significant(?:ly)?|not\s+significant(?:ly)?|did\s+not\s+(?:significantly\s+)?(?:meet|improv|reduc|differ|achieve)|"
    r"failed\s+to\s+(?:meet|demonstrate|show|improve)|non-?significant|not\s+superior|"
    r"no\s+difference|lack\s+of\s+benefit|neutral\s+result|discontinued|black\s+box|"
    r"increased\s+risk\s+of\s+(?:mace|malignancy|thrombosis|death|adverse))\b",
    re.IGNORECASE,
)
_PHASE_DIVERGENCE_RE = re.compile(
    r"\b(?:phase\s*(?:ii|2)\b.*\bphase\s*(?:iii|3)|conflicting|discordant|inconsistent|non-?inferior|superiority)\b",
    re.IGNORECASE,
)


def decompose_atomic_clauses(sentence: str) -> list[str]:
    """Split a compound biomedical claim sentence into atomic verifiable clauses."""
    cleaned = sentence.strip()
    if not cleaned:
        return []
    parts = [p.strip() for p in _CLAUSE_SPLIT_RE.split(cleaned) if p and len(p.strip()) >= 12]
    return parts or [cleaned]


class DeBERTaNLIScorer:
    """Wrapper around ``cross-encoder/nli-deberta-v3-small`` returning (entailment, neutral, contradiction)."""

    def __init__(self, model_name: str = NLI_MODEL_ID, device: str | None = None) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.model_name = model_name
        self.device = device or _select_device()
        self._torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name).to(self.device).eval()

        id2label = {int(k): str(v).lower() for k, v in self.model.config.id2label.items()}
        self.idx_contra = next((i for i, lbl in id2label.items() if "contrad" in lbl), 0)
        self.idx_entail = next((i for i, lbl in id2label.items() if "entail" in lbl), 1)
        self.idx_neutral = next((i for i, lbl in id2label.items() if "neutral" in lbl), 2)

    def score_pairs(
        self,
        pairs: Sequence[tuple[str, str]],
        *,
        batch_size: int = 24,
        max_length: int = 384,
    ) -> list[tuple[float, float, float]]:
        """Score ``(premise, hypothesis)`` pairs -> list of ``(P_entailment, P_neutral, P_contradiction)``."""
        if not pairs:
            return []
        torch = self._torch
        results: list[tuple[float, float, float]] = []
        with torch.inference_mode():
            for start in range(0, len(pairs), batch_size):
                batch = pairs[start : start + batch_size]
                premises = [p for p, _ in batch]
                hypotheses = [h for _, h in batch]
                encoded = self.tokenizer(
                    premises,
                    hypotheses,
                    padding=True,
                    truncation=True,
                    max_length=max_length,
                    return_tensors="pt",
                ).to(self.device)
                logits = self.model(**encoded).logits
                probs = torch.softmax(logits, dim=-1).detach().cpu().tolist()
                for row in probs:
                    results.append(
                        (
                            float(row[self.idx_entail]),
                            float(row[self.idx_neutral]),
                            float(row[self.idx_contra]),
                        )
                    )
        return results


def get_deberta_nli_scorer() -> DeBERTaNLIScorer | None:
    """Return cached DeBERTaNLIScorer if torch/transformers are available, else None."""
    global _NLI_SINGLETON
    if not transformers_available():
        return None
    if _NLI_SINGLETON is None:
        try:
            _NLI_SINGLETON = DeBERTaNLIScorer()
        except Exception as exc:  # pragma: no cover - defensive fallback
            logger.warning("Failed to initialize DeBERTaNLIScorer: %s", exc)
            return None
    return _NLI_SINGLETON


def heuristic_nli_probs(premise: str, hypothesis: str) -> tuple[float, float, float]:
    """Deterministic biomedical NLI fallback returning ``(P_entailment, P_neutral, P_contradiction)``."""
    p_toks = set(tokenize_biomedical(premise, include_subtokens=True, remove_stopwords=True))
    h_toks = tokenize_biomedical(hypothesis, include_subtokens=False, remove_stopwords=True)
    if not h_toks or not p_toks:
        return 0.0, 1.0, 0.0

    overlap = sum(1 for t in h_toks if t in p_toks) / len(h_toks)

    p_pos = bool(_POSITIVE_OUTCOME_RE.search(premise))
    p_neg = bool(_NEGATIVE_OUTCOME_RE.search(premise))
    h_pos = bool(_POSITIVE_OUTCOME_RE.search(hypothesis))
    h_neg = bool(_NEGATIVE_OUTCOME_RE.search(hypothesis))

    # Check direct polarity flip on shared topic
    polarity_conflict = overlap >= 0.30 and ((p_pos and h_neg and not p_neg) or (p_neg and h_pos and not h_neg))
    if polarity_conflict:
        p_contra = min(0.92, 0.55 + 0.4 * overlap)
        p_entail = max(0.02, 0.15 * overlap)
        p_neutral = max(0.0, 1.0 - p_contra - p_entail)
        return float(p_entail), float(p_neutral), float(p_contra)

    # Smooth calibration matching DeBERTa probabilities
    p_entail = min(0.97, max(0.02, 1.0 / (1.0 + math.exp(-5.0 * (overlap - 0.42)))))
    p_contra = 0.03 if overlap >= 0.45 else 0.08
    p_neutral = max(0.0, 1.0 - p_entail - p_contra)
    total = p_entail + p_neutral + p_contra
    return float(p_entail / total), float(p_neutral / total), float(p_contra / total)


def score_nli_pair(
    premise: str,
    hypothesis: str,
    *,
    scorer: DeBERTaNLIScorer | None = None,
) -> tuple[float, float, float, str]:
    """Score `(premise, hypothesis)` with DeBERTa-v3 NLI (or CPU fallback) + backend tag."""
    active_scorer = scorer if scorer is not None else get_deberta_nli_scorer()
    if active_scorer is not None:
        p_ent, p_neu, p_con = active_scorer.score_pairs([(premise, hypothesis)])[0]
        return p_ent, p_neu, p_con, "deberta-v3-small"
    p_ent, p_neu, p_con = heuristic_nli_probs(premise, hypothesis)
    return p_ent, p_neu, p_con, "biomedical-nli-fallback"


def _extract_outcome_sentences(text: str) -> list[str]:
    sents = [s.strip() for s in _SENT_SPLIT_RE.split(text.strip()) if len(s.strip()) >= 25]
    prioritized = [
        s for s in sents if _POSITIVE_OUTCOME_RE.search(s) or _NEGATIVE_OUTCOME_RE.search(s)
    ]
    return (prioritized or sents)[:2]


def detect_inter_study_contradictions(
    passages: Sequence[RetrievedPassage],
    *,
    query: str = "",
    scorer: DeBERTaNLIScorer | None = None,
    contradiction_threshold: float = 0.62,
    max_passages: int = 6,
) -> list[ContradictionPair]:
    """Detect conflicting clinical/experimental claims across distinct PubMed PMIDs."""
    # Group best passage per unique PMID
    by_pmid: dict[str, RetrievedPassage] = {}
    for p in passages[:max_passages]:
        if p.chunk.pmid not in by_pmid:
            by_pmid[p.chunk.pmid] = p
    unique = list(by_pmid.values())
    if len(unique) < 2:
        return []

    active_scorer = scorer if scorer is not None else get_deberta_nli_scorer()
    q_ids = {i.lower() for i in extract_bio_identifiers(query)}
    q_toks = set(tokenize_biomedical(query, include_subtokens=True, remove_stopwords=True))

    candidate_pairs: list[tuple[RetrievedPassage, RetrievedPassage, str, str, float]] = []
    for i in range(len(unique)):
        pa = unique[i]
        ids_a = {x.lower() for x in pa.chunk.bio_entities} | {
            x.lower() for x in extract_bio_identifiers(f"{pa.chunk.title} {pa.chunk.text}")
        }
        toks_a = set(tokenize_biomedical(f"{pa.chunk.title} {pa.chunk.text}", include_subtokens=True, remove_stopwords=True))
        sents_a = _extract_outcome_sentences(pa.chunk.text)

        for j in range(i + 1, len(unique)):
            pb = unique[j]
            ids_b = {x.lower() for x in pb.chunk.bio_entities} | {
                x.lower() for x in extract_bio_identifiers(f"{pb.chunk.title} {pb.chunk.text}")
            }
            toks_b = set(tokenize_biomedical(f"{pb.chunk.title} {pb.chunk.text}", include_subtokens=True, remove_stopwords=True))

            shared_ids = ids_a & ids_b
            shared_toks = toks_a & toks_b
            # Require shared drug/gene/trial topic before comparing for contradiction
            topic_overlap = len(shared_toks) / max(1, min(len(toks_a), len(toks_b)))
            if not shared_ids and topic_overlap < 0.18:
                continue
            if q_ids and not ((ids_a & q_ids) or (ids_b & q_ids)) and len(shared_toks & q_toks) < 2:
                continue

            sents_b = _extract_outcome_sentences(pb.chunk.text)
            for sa in sents_a[:1]:
                for sb in sents_b[:1]:
                    # Quick lexical polarity check
                    a_pos, a_neg = bool(_POSITIVE_OUTCOME_RE.search(sa)), bool(_NEGATIVE_OUTCOME_RE.search(sa))
                    b_pos, b_neg = bool(_POSITIVE_OUTCOME_RE.search(sb)), bool(_NEGATIVE_OUTCOME_RE.search(sb))
                    lex_div = (
                        (a_pos and b_neg and not a_neg)
                        or (b_pos and a_neg and not b_neg)
                        or bool(_PHASE_DIVERGENCE_RE.search(f"{sa} {sb}"))
                    )
                    candidate_pairs.append((pa, pb, sa, sb, 0.25 if lex_div else 0.0))

    if not candidate_pairs:
        return []

    detected: list[ContradictionPair] = []
    if active_scorer is not None:
        nli_inputs: list[tuple[str, str]] = []
        for _, _, sa, sb, _ in candidate_pairs:
            nli_inputs.append((sa, sb))
            nli_inputs.append((sb, sa))
        nli_out = active_scorer.score_pairs(nli_inputs)
        for idx, (pa, pb, sa, sb, lex_bonus) in enumerate(candidate_pairs):
            _, _, c_ab = nli_out[2 * idx]
            _, _, c_ba = nli_out[2 * idx + 1]
            c_score = min(1.0, max(c_ab, c_ba) + 0.12 * (1.0 if lex_bonus > 0 else 0.0))
            if c_score >= contradiction_threshold or (lex_bonus > 0 and max(c_ab, c_ba) >= 0.40):
                detected.append(
                    ContradictionPair(
                        pmid_a=pa.chunk.pmid,
                        pmid_b=pb.chunk.pmid,
                        chunk_id_a=pa.chunk.chunk_id,
                        chunk_id_b=pb.chunk.chunk_id,
                        claim_a=sa,
                        claim_b=sb,
                        contradiction_score=round(float(c_score), 4),
                        summary=(
                            f"Divergent clinical/experimental findings between PMID:{pa.chunk.pmid} "
                            f"and PMID:{pb.chunk.pmid} (P_contradiction={c_score:.2f})."
                        ),
                    )
                )
    else:
        for pa, pb, sa, sb, lex_bonus in candidate_pairs:
            _, _, c_ab = heuristic_nli_probs(sa, sb)
            _, _, c_ba = heuristic_nli_probs(sb, sa)
            c_score = min(1.0, max(c_ab, c_ba) + (0.28 if lex_bonus > 0 else 0.0))
            if c_score >= contradiction_threshold:
                detected.append(
                    ContradictionPair(
                        pmid_a=pa.chunk.pmid,
                        pmid_b=pb.chunk.pmid,
                        chunk_id_a=pa.chunk.chunk_id,
                        chunk_id_b=pb.chunk.chunk_id,
                        claim_a=sa,
                        claim_b=sb,
                        contradiction_score=round(float(c_score), 4),
                        summary=(
                            f"Divergent clinical/experimental findings between PMID:{pa.chunk.pmid} "
                            f"and PMID:{pb.chunk.pmid} (contradiction={c_score:.2f})."
                        ),
                    )
                )

    detected.sort(key=lambda item: item.contradiction_score, reverse=True)
    return detected[:3]
