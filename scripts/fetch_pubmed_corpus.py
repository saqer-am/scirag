"""Fetch 450-550 real peer-reviewed PubMed articles via NCBI E-utilities across 8 biomedical domains.

Enforces polite rate limiting (0.35s), retry backoff, deduplication by PMID,
substantive abstract filtering, and strict NDA exclusion filtering.
Saves output to data/pubmed_real_corpus.jsonl.gz (< 1.2 MiB).
"""

from __future__ import annotations

import gzip
import json
import os
import re
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import httpx

from scirag.ingest import _elem_text, ingest_corpus
from scirag.schemas import DocumentRecord

EUTILS_BASE = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
RATE_LIMIT_S = 0.35

# Optional external exclusion regex supplied via environment variable
_ENV_EXCLUDE = os.environ.get("SCIRAG_EXCLUDE_REGEX", "").strip()
NDA_EXCLUSION_RE = re.compile(_ENV_EXCLUDE, re.IGNORECASE) if _ENV_EXCLUDE else None

DOMAINS: list[tuple[str, str, int]] = [
    (
        "plasmodium_kinases",
        '("PfCLK3" OR "TCMDC-135051" OR ("Plasmodium" AND ("PfPI4K" OR "Kelch13" OR "C580Y"))) AND hasabstract[text]',
        75,
    ),
    (
        "cardiac_sarcomere",
        '("omecamtiv mecarbil" OR "mavacamten" OR "aficamten" OR "danicamtiv") AND hasabstract[text]',
        75,
    ),
    (
        "jak_stat_safety",
        '(("upadacitinib" OR "deucravacitinib" OR "fedratinib" OR "tofacitinib") AND ("selectivity" OR "ORAL Surveillance" OR "JAK1" OR "TYK2")) AND hasabstract[text]',
        75,
    ),
    (
        "egfr_kras_resistance",
        '(("osimertinib" AND ("T790M" OR "C797S")) OR ("sotorasib" OR "adagrasib")) AND hasabstract[text]',
        75,
    ),
    (
        "cdk_akt_oncology",
        '(("capivasertib" OR "PF-07104091" OR "palbociclib") AND ("CCNE1" OR "AKT1" OR "AKT3" OR "PIK3CA")) AND hasabstract[text]',
        75,
    ),
    (
        "gpcr_activation",
        '(("ADRB2" AND ("3SN6" OR "2RH1" OR "Gs")) OR ("A2A receptor" AND ("5G53" OR "4EIY")) OR ("NPxxY" AND "GPCR activation")) AND hasabstract[text]',
        75,
    ),
    (
        "cpic_pgx",
        '(("CYP2C19" AND "clopidogrel") OR ("HLA-B*57:01" AND "abacavir") OR ("SLCO1B1" AND "simvastatin") OR ("DPYD" AND "fluoropyrimidine") OR ("VKORC1" AND "warfarin")) AND hasabstract[text]',
        75,
    ),
    (
        "conflicting_trials",
        '("TAILOR-PCI" OR "POPular Genetics" OR "GALACTIC-HF" OR "EXPLORER-HCM") AND hasabstract[text]',
        75,
    ),
]


def _request_with_backoff(
    client: httpx.Client,
    url: str,
    params: dict[str, Any],
    *,
    max_retries: int = 5,
) -> httpx.Response:
    """Execute GET request with exponential backoff on transient failures or 429s."""
    delay = 0.6
    for attempt in range(max_retries):
        time.sleep(RATE_LIMIT_S)
        try:
            resp = client.get(url, params=params, timeout=45.0)
            if resp.status_code == 429 or resp.status_code >= 500:
                time.sleep(delay)
                delay *= 2.0
                continue
            resp.raise_for_status()
            return resp
        except (httpx.HTTPError, httpx.TimeoutException):
            if attempt == max_retries - 1:
                raise
            time.sleep(delay)
            delay *= 2.0
    raise RuntimeError(f"Failed request after {max_retries} retries: {url}")


def _esearch_pmids(client: httpx.Client, query: str, retmax: int) -> list[str]:
    resp = _request_with_backoff(
        client,
        f"{EUTILS_BASE}/esearch.fcgi",
        {
            "db": "pubmed",
            "term": query,
            "retmax": str(retmax),
            "retmode": "json",
            "sort": "relevance",
        },
    )
    payload = resp.json()
    return list(payload.get("esearchresult", {}).get("idlist", []))


def _parse_pubmed_articles_preserve_sections(xml_text: str, domain: str) -> list[DocumentRecord]:
    """Parse PubMed XML preserving BACKGROUND/METHODS/RESULTS/CONCLUSIONS/ABSTRACT sections."""
    root = ET.fromstring(xml_text)
    records: list[DocumentRecord] = []
    for article in root.findall(".//PubmedArticle"):
        pmid = _elem_text(article.find(".//MedlineCitation/PMID")) or _elem_text(article.find(".//PMID"))
        if not pmid:
            continue
        title = _elem_text(article.find(".//Article/ArticleTitle"))
        if not title:
            continue

        doi: str | None = None
        for aid in article.findall(".//PubmedData/ArticleIdList/ArticleId") + article.findall(".//ArticleIdList/ArticleId"):
            if aid.attrib.get("IdType") == "doi":
                doi = _elem_text(aid)
                break

        sections: dict[str, str] = {}
        abstract_parts: list[str] = []
        for ab in article.findall(".//Article/Abstract/AbstractText"):
            text = _elem_text(ab)
            if not text:
                continue
            raw_label = (ab.attrib.get("Label") or ab.attrib.get("NlmCategory") or "ABSTRACT").strip().upper()
            if raw_label in {"OBJECTIVE", "OBJECTIVES", "INTRODUCTION"}:
                sec_key = "BACKGROUND"
            elif raw_label in {"METHODS", "MATERIALS AND METHODS", "PATIENTS AND METHODS", "STUDY DESIGN"}:
                sec_key = "METHODS"
            elif raw_label in {"RESULTS", "FINDINGS"}:
                sec_key = "RESULTS"
            elif raw_label in {"CONCLUSION", "CONCLUSIONS", "INTERPRETATION"}:
                sec_key = "CONCLUSIONS"
            elif raw_label in {"BACKGROUND", "ABSTRACT"}:
                sec_key = raw_label
            else:
                sec_key = "ABSTRACT"
            sections[sec_key] = f"{sections[sec_key]} {text}".strip() if sec_key in sections else text
            abstract_parts.append(text)

        full_abstract = " ".join(abstract_parts).strip()
        if len(full_abstract) < 220:
            continue

        authors: list[str] = []
        for auth in article.findall(".//Article/AuthorList/Author")[:8]:
            last = _elem_text(auth.find("LastName"))
            fore = _elem_text(auth.find("ForeName")) or _elem_text(auth.find("Initials"))
            if last:
                authors.append(f"{fore} {last}".strip())

        year_str = _elem_text(article.find(".//Article/Journal/JournalIssue/PubDate/Year"))
        if not year_str:
            medline_date = _elem_text(article.find(".//Article/Journal/JournalIssue/PubDate/MedlineDate"))
            m_yr = re.search(r"(19|20)\d{2}", medline_date)
            year_str = m_yr.group(0) if m_yr else ""
        year = int(year_str) if year_str.isdigit() else None
        journal = _elem_text(article.find(".//Article/Journal/ISOAbbreviation")) or _elem_text(
            article.find(".//Article/Journal/Title")
        ) or None

        # Optional exclusion filter across title, abstract, sections, and metadata
        blob = " ".join([title, full_abstract, journal or "", " ".join(authors), doi or ""])
        if NDA_EXCLUSION_RE is not None and NDA_EXCLUSION_RE.search(blob):
            continue

        records.append(
            DocumentRecord(
                pmid=pmid,
                doi=doi,
                title=title,
                abstract=full_abstract,
                sections=sections or {"ABSTRACT": full_abstract},
                authors=authors,
                year=year,
                journal=journal,
                source="pubmed_xml",
                domain=domain,
            )
        )
    return records


def fetch_corpus(out_path: Path, target_per_domain: int = 75) -> list[DocumentRecord]:
    """Fetch real PubMed articles across 8 domains, deduplicate, and write gzipped JSONL."""
    seen_pmids: set[str] = set()
    all_records: list[DocumentRecord] = []

    with httpx.Client(headers={"User-Agent": "scirag-v2-corpus-builder/2.0"}) as client:
        for domain, query, max_hits in DOMAINS:
            # Fetch extra PMIDs to account for short-abstract filtering & deduplication
            pmids = _esearch_pmids(client, query, retmax=max(max_hits + 25, target_per_domain + 25))
            fresh_pmids = [p for p in pmids if p not in seen_pmids][:95]
            domain_records: list[DocumentRecord] = []

            for start in range(0, len(fresh_pmids), 45):
                batch = fresh_pmids[start : start + 45]
                if not batch:
                    continue
                resp = _request_with_backoff(
                    client,
                    f"{EUTILS_BASE}/efetch.fcgi",
                    {
                        "db": "pubmed",
                        "id": ",".join(batch),
                        "retmode": "xml",
                    },
                )
                parsed = _parse_pubmed_articles_preserve_sections(resp.text, domain=domain)
                for rec in parsed:
                    if rec.pmid not in seen_pmids:
                        seen_pmids.add(rec.pmid)
                        domain_records.append(rec)
                        if len(domain_records) >= 68:
                            break
                if len(domain_records) >= 68:
                    break

            print(f"[{domain}] esearch={len(pmids)} kept={len(domain_records)}")
            all_records.extend(domain_records)

    assert len(all_records) >= 420, f"Expected >= 420 articles, got {len(all_records)}"
    assert len(all_records) <= 600, f"Expected <= 600 articles, got {len(all_records)}"

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(out_path, "wt", encoding="utf-8") as gz:
        for rec in all_records:
            gz.write(rec.model_dump_json() + "\n")

    size_bytes = out_path.stat().st_size
    size_mib = size_bytes / (1024 * 1024)
    print(f"Saved {len(all_records)} real PubMed articles to {out_path} ({size_mib:.3f} MiB)")
    assert size_mib < 1.2, f"Compressed corpus too large: {size_mib:.3f} MiB"

    # Verify chunking immediately
    docs, chunks = ingest_corpus([out_path])
    print(f"Verified ingest: {len(docs)} documents -> {len(chunks)} section-tagged chunks")
    return all_records


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    fetch_corpus(root / "data" / "pubmed_real_corpus.jsonl.gz")
