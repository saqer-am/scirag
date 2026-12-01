"""Biomedical identifier-preserving tokenizer and entity extractor."""

from __future__ import annotations

import re

STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "about",
        "above",
        "after",
        "again",
        "against",
        "all",
        "am",
        "an",
        "and",
        "any",
        "are",
        "as",
        "at",
        "be",
        "because",
        "been",
        "before",
        "being",
        "below",
        "between",
        "both",
        "but",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "doing",
        "down",
        "during",
        "each",
        "few",
        "for",
        "from",
        "further",
        "had",
        "has",
        "have",
        "having",
        "he",
        "her",
        "here",
        "hers",
        "herself",
        "him",
        "himself",
        "his",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "itself",
        "just",
        "me",
        "more",
        "most",
        "my",
        "myself",
        "no",
        "nor",
        "not",
        "now",
        "of",
        "off",
        "on",
        "once",
        "only",
        "or",
        "other",
        "our",
        "ours",
        "ourselves",
        "out",
        "over",
        "own",
        "same",
        "she",
        "should",
        "so",
        "some",
        "such",
        "than",
        "that",
        "the",
        "their",
        "theirs",
        "them",
        "themselves",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "through",
        "to",
        "too",
        "under",
        "until",
        "up",
        "very",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "while",
        "who",
        "whom",
        "why",
        "will",
        "with",
        "would",
        "you",
        "your",
        "yours",
        "yourself",
        "yourselves",
    }
)

# Order matters: longer structured biomedical identifiers are matched before plain words.
_BIO_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("hgvs", re.compile(r"\b(?:p\.[A-Z][a-z]{2}\d+[A-Z][a-z]{2}|c\.\d+[ACGT]>[ACGT])\b")),
    ("hla_allele", re.compile(r"\bHLA-[A-Z0-9]+\*\d+(?::\d+)+\b")),
    ("star_allele", re.compile(r"\b[A-Z][A-Z0-9]{1,10}\*\d+(?:[A-Za-z0-9:]*)\b")),
    ("compound_id", re.compile(r"\b[A-Z]{2,8}-\d{3,8}(?:-\d+)?\b")),
    ("rsid", re.compile(r"\brs\d{4,12}\b", re.IGNORECASE)),
    ("mutation", re.compile(r"\b[ACDEFGHIKLMNPQRSTVWY]\d{2,4}[ACDEFGHIKLMNPQRSTVWY]\b")),
    ("pdb_id", re.compile(r"\b[1-9][A-Za-z0-9]{3}\b")),
    ("gene_symbol", re.compile(r"\b(?:[A-Z][a-z]{1,2}[A-Z0-9]{2,8}|[A-Z]{2,}[0-9]+[A-Z0-9]*)\b")),
]

# Tokenization regex preserving bio identifiers as single atomic units alongside words/numbers.
_TOKEN_RE = re.compile(
    r"HLA-[A-Z0-9]+\*\d+(?::\d+)+"
    r"|(?:p\.[A-Z][a-z]{2}\d+[A-Z][a-z]{2}|c\.\d+[ACGT]>[ACGT])"
    r"|[A-Z][A-Z0-9]{1,10}\*\d+(?:[A-Za-z0-9:]*)?"
    r"|[A-Z]{2,8}-\d{3,8}(?:-\d+)?"
    r"|rs\d{4,12}"
    r"|[A-Za-z0-9]+(?:[._/*:-][A-Za-z0-9]+)*"
)


def _is_special_bio_token(raw: str) -> bool:
    """Return True if raw token matches an exact biomedical identifier pattern."""
    if any(ch in raw for ch in ("*", "-", ">")) and any(ch.isdigit() for ch in raw):
        return True
    if raw.startswith("p.") or raw.startswith("c."):
        return True
    if re.fullmatch(r"rs\d{4,12}", raw, re.IGNORECASE):
        return True
    if re.fullmatch(r"[1-9][A-Za-z0-9]{3}", raw) and any(ch.isalpha() for ch in raw):
        return True
    if re.fullmatch(r"[ACDEFGHIKLMNPQRSTVWY]\d{2,4}[ACDEFGHIKLMNPQRSTVWY]", raw):
        return True
    # Mixed-case or uppercase+digit gene/protein symbols like PfCLK3, JAK1, A2AR, CYP2C19
    if any(ch.isupper() for ch in raw) and any(ch.isdigit() for ch in raw):
        return True
    if re.fullmatch(r"[A-Z][a-z]{1,2}[A-Z]{2,}[A-Za-z0-9]*", raw):
        return True
    return False


def tokenize_biomedical(
    text: str,
    *,
    include_subtokens: bool = True,
    remove_stopwords: bool = True,
) -> list[str]:
    """Tokenize text while preserving exact biomedical identifiers and emitting sub-tokens.

    Examples preserved intact (lowercased):
    - ``TCMDC-135051`` -> ``tcmdc-135051`` (+ ``tcmdc``, ``135051``)
    - ``CYP2C19*2`` -> ``cyp2c19*2`` (+ ``cyp2c19``)
    - ``HLA-B*57:01`` -> ``hla-b*57:01`` (+ ``hla-b``, ``57:01``)
    - ``p.Val600Glu`` -> ``p.val600glu`` (+ ``val600glu``)
    - ``5N69``, ``3SN6``, ``JAK1``, ``JAK2``, ``PfCLK3``, ``rs4244285``
    """
    if not text:
        return []

    tokens: list[str] = []
    for match in _TOKEN_RE.finditer(text):
        raw = match.group(0)
        lowered = raw.lower()

        if _is_special_bio_token(raw):
            tokens.append(lowered)
            if include_subtokens and any(sep in raw for sep in ("-", "*", ".", ":", "/")):
                parts = re.split(r"[-*.:/]+", lowered)
                for part in parts:
                    if part and len(part) >= 2 and (not remove_stopwords or part not in STOPWORDS):
                        if part != lowered:
                            tokens.append(part)
            continue

        # Handle hyphenated/slashed regular terms
        if "-" in raw or "/" in raw:
            if not remove_stopwords or lowered not in STOPWORDS:
                tokens.append(lowered)
            if include_subtokens:
                for part in re.split(r"[-/]+", lowered):
                    if part and (not remove_stopwords or part not in STOPWORDS):
                        if part != lowered:
                            tokens.append(part)
            continue

        if remove_stopwords and lowered in STOPWORDS:
            continue
        if len(lowered) == 1 and not lowered.isalnum():
            continue
        tokens.append(lowered)

    return tokens


def extract_bio_identifiers(text: str) -> list[str]:
    """Extract canonicalized unique biomedical identifiers (genes, compounds, PDBs, alleles, variants).

    Preserves first-seen order and original casing for readability.
    """
    if not text:
        return []

    seen_lower: set[str] = set()
    found: list[tuple[int, str]] = []

    for kind, pattern in _BIO_PATTERNS:
        for m in pattern.finditer(text):
            val = m.group(0)
            # Filter false-positive 4-char PDB matches like "2023", "1998", or plain lowercase words.
            if kind == "pdb_id":
                if val.isdigit():
                    continue
                # Require uppercase letters in PDB codes (e.g. 5N69, 3SN6, 2RH1) to avoid units like "10mg", "24hr"
                if not any(ch.isupper() for ch in val):
                    continue
                if val.lower() in {"10mg", "20mg", "50mg", "10nm", "24hr", "48hr", "10um"}:
                    continue
                if re.fullmatch(r"\d+(?:mg|ug|ng|ml|ul|nm|um|mm|hr|wk|yr)", val, re.IGNORECASE):
                    continue
            # Filter pure unit abbreviations like IC50 / EC50 only if needed? Actually keeping IC50/ATP/DNA/RNA is fine or exclude common non-gene tokens
            if kind == "gene_symbol" and val in {"COVID19", "SARS2", "PHASE2", "PHASE3"}:
                continue
            low = val.lower()
            if low not in seen_lower:
                seen_lower.add(low)
                found.append((m.start(), val))

    # Also capture standard all-caps gene/kinase/receptor/trial acronyms (e.g., EGFR, BRAF, CDK2, ADRB2, DRY, NPxxY)
    for m in re.finditer(
        r"\b(?:NPxxY|EGFR|BRAF|VEGFR|MTOR|PI3K|STAT3|STAT5|ABL1|ALK|ROS1|HER2|KRAS|NRAS|TP53|"
        r"BRCA1|BRCA2|VKORC1|DRD2|HTR2A|MYH7|DPYD|MYBPC3|TNNI3|Kelch13|DRY|"
        r"TAILOR-PCI|GALACTIC-HF|EXPLORER-HCM|SEQUOIA-HCM|VALOR-HCM)\b",
        text,
    ):
        val = m.group(0)
        low = val.lower()
        if low not in seen_lower:
            seen_lower.add(low)
            found.append((m.start(), val))

    found.sort(key=lambda item: item[0])
    return [val for _, val in found]
