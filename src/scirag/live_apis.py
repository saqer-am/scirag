"""Live biomedical retrieval adapters (PubMed, Europe PMC, ClinicalTrials.gov) and optional LLM summarization.

Uses Python standard library HTTP/JSON/XML primitives with zero external dependencies.
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import OrderedDict
from typing import Any, Sequence

from scirag.ingest import parse_pubmed_xml
from scirag.schemas import DocumentRecord, RetrievedPassage

logger = logging.getLogger(__name__)

_USER_AGENT = "scirag/2.1"
_DEFAULT_TIMEOUT_S = 7.5
_LLM_TIMEOUT_S = 15.0
_CACHE_MAX_ENTRIES = 64
_CACHE_TTL_S = 600.0

_NCT_RE = re.compile(r"\bNCT\d{8}\b", re.IGNORECASE)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_TRIAL_STOPWORDS = frozenset(
    {
        "what",
        "which",
        "who",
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
        "the",
        "a",
        "an",
        "in",
        "on",
        "at",
        "of",
        "for",
        "to",
        "and",
        "or",
        "with",
        "without",
        "from",
        "by",
        "between",
        "versus",
        "vs",
        "into",
        "analysis",
        "frequencies",
        "occurred",
        "occur",
        "trial",
        "trials",
        "study",
        "studies",
        "patients",
        "patient",
    }
)


class _TTLCache:
    """Thread-safe bounded LRU + TTL cache."""

    def __init__(self, maxsize: int = _CACHE_MAX_ENTRIES, ttl_s: float = _CACHE_TTL_S) -> None:
        self._maxsize = maxsize
        self._ttl_s = ttl_s
        self._lock = threading.Lock()
        self._store: OrderedDict[Any, tuple[float, Any]] = OrderedDict()

    def get(self, key: Any) -> tuple[bool, Any]:
        now = time.monotonic()
        with self._lock:
            item = self._store.get(key)
            if item is None:
                return False, None
            expires_at, value = item
            if now >= expires_at:
                self._store.pop(key, None)
                return False, None
            self._store.move_to_end(key)
            return True, value

    def set(self, key: Any, value: Any) -> None:
        expires_at = time.monotonic() + self._ttl_s
        with self._lock:
            self._store[key] = (expires_at, value)
            self._store.move_to_end(key)
            while len(self._store) > self._maxsize:
                self._store.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._store.clear()


_PUBMED_CACHE = _TTLCache()
_PUBMED_SINGLE_CACHE = _TTLCache()
_EUROPEPMC_CACHE = _TTLCache()
_TRIALS_CACHE = _TTLCache()


def clear_live_caches() -> None:
    """Clear all live API in-memory TTL/LRU caches."""
    _PUBMED_CACHE.clear()
    _PUBMED_SINGLE_CACHE.clear()
    _EUROPEPMC_CACHE.clear()
    _TRIALS_CACHE.clear()


def _http_get_text(url: str, *, timeout_s: float = _DEFAULT_TIMEOUT_S) -> str:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": _USER_AGENT,
            "Accept": "application/json, application/xml, text/xml;q=0.9, */*;q=0.8",
        },
        method="GET",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        raw = resp.read()
    return raw.decode("utf-8", errors="replace")


def _http_get_text_with_retry(url: str, *, timeout_s: float = _DEFAULT_TIMEOUT_S) -> str:
    """Perform HTTP GET with a single 0.8s backoff retry on transient 429/503 responses."""
    try:
        return _http_get_text(url, timeout_s=timeout_s)
    except urllib.error.HTTPError as exc:
        if exc.code in {429, 503}:
            time.sleep(0.8)
            return _http_get_text(url, timeout_s=timeout_s)
        raise


def _http_post_json(
    url: str,
    payload: dict[str, Any],
    *,
    headers: dict[str, str] | None = None,
    timeout_s: float = _LLM_TIMEOUT_S,
) -> dict[str, Any]:
    req_headers = {
        "User-Agent": _USER_AGENT,
        "Content-Type": "application/json",
    }
    if headers:
        req_headers.update(headers)
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers=req_headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        raw = resp.read()
    return json.loads(raw.decode("utf-8", errors="replace"))


def _strip_tags(text: str) -> str:
    return re.sub(r"\s+", " ", _HTML_TAG_RE.sub("", text or "")).strip()


def fetch_live_pubmed_with_total(query: str, max_results: int = 25) -> tuple[list[DocumentRecord], int]:
    """Query NCBI PubMed E-utilities with WebEnv/query_key batch paging and return (docs, total_count)."""
    clean_q = (query or "").strip()
    if not clean_q or max_results <= 0:
        return [], 0

    req_limit = max(1, min(1000, int(max_results)))
    cache_key = (clean_q.lower(), req_limit)
    hit, cached = _PUBMED_CACHE.get(cache_key)
    if hit:
        docs_c, total_c = cached
        return list(docs_c), int(total_c)

    ncbi_api_key = os.environ.get("NCBI_API_KEY", "").strip()
    batch_sleep = 0.12 if ncbi_api_key else 0.36

    try:
        esearch_dict: dict[str, str] = {
            "db": "pubmed",
            "term": clean_q,
            "retmode": "json",
            "retmax": str(req_limit),
            "usehistory": "y",
            "sort": "relevance",
        }
        if ncbi_api_key:
            esearch_dict["api_key"] = ncbi_api_key
        esearch_params = urllib.parse.urlencode(esearch_dict)
        esearch_url = f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?{esearch_params}"
        esearch_data = json.loads(_http_get_text_with_retry(esearch_url, timeout_s=_DEFAULT_TIMEOUT_S))
        esr = esearch_data.get("esearchresult") or {}

        total_count = int(esr.get("count") or 0)
        idlist = [str(p).strip() for p in (esr.get("idlist") or []) if str(p).strip()]
        webenv = str(esr.get("webenv") or esr.get("WebEnv") or "").strip()
        querykey = str(esr.get("querykey") or esr.get("QueryKey") or "").strip()
        target = min(total_count if total_count > 0 else req_limit, req_limit)

        if not idlist and not (webenv and querykey and total_count > 0):
            _PUBMED_CACHE.set((clean_q.lower(), target), ([], total_count))
            if req_limit != target:
                _PUBMED_CACHE.set(cache_key, ([], total_count))
            return [], total_count

        all_records: list[DocumentRecord] = []
        if webenv and querykey:
            for retstart in range(0, target, 200):
                batch_size = min(200, target - retstart)
                if retstart > 0:
                    time.sleep(batch_sleep)
                efetch_dict: dict[str, str] = {
                    "db": "pubmed",
                    "retmode": "xml",
                    "WebEnv": webenv,
                    "query_key": querykey,
                    "retstart": str(retstart),
                    "retmax": str(batch_size),
                }
                if ncbi_api_key:
                    efetch_dict["api_key"] = ncbi_api_key
                efetch_url = (
                    f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?{urllib.parse.urlencode(efetch_dict)}"
                )
                try:
                    xml_text = _http_get_text_with_retry(efetch_url, timeout_s=18.0)
                    all_records.extend(parse_pubmed_xml(xml_text))
                except Exception as batch_exc:
                    logger.warning("PubMed efetch batch retstart=%d failed: %s", retstart, batch_exc)
                    break
        else:
            target_ids = idlist[:target]
            for start in range(0, len(target_ids), 200):
                if start > 0:
                    time.sleep(batch_sleep)
                batch_ids = target_ids[start : start + 200]
                efetch_dict = {
                    "db": "pubmed",
                    "id": ",".join(batch_ids),
                    "retmode": "xml",
                }
                if ncbi_api_key:
                    efetch_dict["api_key"] = ncbi_api_key
                efetch_url = (
                    f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?{urllib.parse.urlencode(efetch_dict)}"
                )
                try:
                    xml_text = _http_get_text_with_retry(efetch_url, timeout_s=18.0)
                    all_records.extend(parse_pubmed_xml(xml_text))
                except Exception as batch_exc:
                    logger.warning("PubMed efetch id-batch start=%d failed: %s", start, batch_exc)
                    break

        records: list[DocumentRecord] = []
        seen_pmids: set[str] = set()
        for rec in all_records:
            if rec.pmid and rec.pmid not in seen_pmids:
                seen_pmids.add(rec.pmid)
                records.append(rec)
                _PUBMED_SINGLE_CACHE.set(rec.pmid, rec)

        _PUBMED_CACHE.set((clean_q.lower(), target), (records, total_count))
        if req_limit != target:
            _PUBMED_CACHE.set(cache_key, (records, total_count))
        return list(records), total_count
    except Exception as exc:
        logger.warning("PubMed live fetch failed: %s", exc)
        return [], 0


def fetch_live_pubmed(query: str, max_results: int = 12) -> list[DocumentRecord]:
    """Query NCBI PubMed E-utilities (esearch + efetch XML) and return DocumentRecords."""
    docs, _ = fetch_live_pubmed_with_total(query, max_results=max_results)
    return docs


def fetch_live_pubmed_by_pmid(pmid: str) -> DocumentRecord | None:
    """Fetch a single PubMed record by PMID via E-utilities efetch."""
    clean_pmid = (pmid or "").strip()
    if clean_pmid.upper().startswith("PMID:"):
        clean_pmid = clean_pmid[5:].strip()
    if "#" in clean_pmid:
        clean_pmid = clean_pmid.split("#", 1)[0].strip()
    if not clean_pmid:
        return None

    hit, cached = _PUBMED_SINGLE_CACHE.get(clean_pmid)
    if hit:
        return cached

    try:
        params = urllib.parse.urlencode({"db": "pubmed", "id": clean_pmid, "retmode": "xml"})
        url = f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?{params}"
        xml_text = _http_get_text(url, timeout_s=_DEFAULT_TIMEOUT_S)
        records = parse_pubmed_xml(xml_text)
        if not records:
            return None
        _PUBMED_SINGLE_CACHE.set(clean_pmid, records[0])
        return records[0]
    except Exception as exc:
        logger.warning("PubMed single-PMID fetch failed for %s: %s", clean_pmid, exc)
        return None


def _extract_epmc_authors(row: dict[str, Any]) -> list[str]:
    authors: list[str] = []
    author_list = (row.get("authorList") or {}).get("author", [])
    if isinstance(author_list, list):
        for entry in author_list:
            if not isinstance(entry, dict):
                continue
            full = (entry.get("fullName") or "").strip()
            if not full:
                first = (entry.get("firstName") or "").strip()
                last = (entry.get("lastName") or "").strip()
                full = f"{first} {last}".strip()
            if full:
                authors.append(full)
    if not authors:
        author_str = str(row.get("authorString") or "").strip()
        if author_str:
            authors = [a.strip().rstrip(".") for a in author_str.split(",") if a.strip()]
    return authors


def _extract_epmc_pdf_url(row: dict[str, Any], pmcid: str | None, is_open_access: bool) -> str | None:
    ft_list = (row.get("fullTextUrlList") or {}).get("fullTextUrl", [])
    if isinstance(ft_list, list):
        oa_pdf: str | None = None
        any_pdf: str | None = None
        for entry in ft_list:
            if not isinstance(entry, dict):
                continue
            style = str(entry.get("documentStyle") or "").lower()
            url = str(entry.get("url") or "").strip()
            if style == "pdf" and url:
                if str(entry.get("availabilityCode") or "").upper() == "OA":
                    oa_pdf = url
                    break
                if any_pdf is None:
                    any_pdf = url
        if oa_pdf:
            return oa_pdf
        if any_pdf:
            return any_pdf
    if is_open_access and pmcid:
        return f"https://europepmc.org/backend/ptpmcrender.fcgi?accid={urllib.parse.quote(pmcid)}&blobtype=pdf"
    return None


def fetch_live_europepmc_enrichment(
    query: str,
    max_results: int = 25,
) -> tuple[list[DocumentRecord], dict[str, dict[str, Any]]]:
    """Query Europe PMC REST API for OA abstracts plus per-PMID citation/PDF metadata."""
    clean_q = (query or "").strip()
    if not clean_q or max_results <= 0:
        return [], {}

    page_size = min(200, max(12, int(max_results)))
    cache_key = (clean_q.lower(), page_size)
    hit, cached = _EUROPEPMC_CACHE.get(cache_key)
    if hit:
        docs_c, meta_c = cached
        return list(docs_c), dict(meta_c)

    try:
        params = urllib.parse.urlencode(
            {
                "query": clean_q,
                "resultType": "core",
                "format": "json",
                "pageSize": str(page_size),
            }
        )
        url = f"https://www.ebi.ac.uk/europepmc/webservices/rest/search?{params}"
        data = json.loads(_http_get_text(url, timeout_s=12.0))
        rows = data.get("resultList", {}).get("result", [])

        docs: list[DocumentRecord] = []
        metadata: dict[str, dict[str, Any]] = {}
        for row in rows:
            if not isinstance(row, dict):
                continue
            pmid = str(row.get("pmid") or "").strip()
            pmcid = str(row.get("pmcid") or "").strip() or None
            doc_id = pmid or pmcid or str(row.get("id") or "").strip()
            if not doc_id:
                continue

            title = _strip_tags(str(row.get("title") or ""))
            abstract = _strip_tags(str(row.get("abstractText") or ""))
            doi = str(row.get("doi") or "").strip() or None
            year_raw = str(row.get("pubYear") or "").strip()
            year = int(year_raw) if year_raw.isdigit() else None
            journal_info = row.get("journalInfo") or {}
            journal = (
                str(row.get("journalTitle") or "").strip()
                or str(((journal_info.get("journal") or {}).get("title")) or "").strip()
                or None
            )
            authors = _extract_epmc_authors(row)
            cited_by_raw = row.get("citedByCount")
            try:
                cited_by_count = int(cited_by_raw) if cited_by_raw is not None else 0
            except (TypeError, ValueError):
                cited_by_count = 0

            oa_raw = row.get("isOpenAccess")
            is_open_access = (oa_raw is True) or (str(oa_raw or "").strip().upper() == "Y")
            pdf_url = _extract_epmc_pdf_url(row, pmcid, is_open_access)

            meta_entry = {
                "cited_by_count": cited_by_count,
                "pmcid": pmcid,
                "is_open_access": is_open_access,
                "pdf_url": pdf_url,
                "journal": journal,
                "year": year,
                "authors": authors,
                "doi": doi,
            }
            metadata[doc_id] = meta_entry

            if abstract:
                docs.append(
                    DocumentRecord(
                        pmid=doc_id,
                        doi=doi,
                        title=title or f"Europe PMC {doc_id}",
                        abstract=abstract,
                        sections={"ABSTRACT": abstract},
                        authors=authors,
                        year=year,
                        journal=journal,
                        source="europepmc_live",
                    )
                )

        _EUROPEPMC_CACHE.set(cache_key, (docs, metadata))
        return list(docs), dict(metadata)
    except Exception as exc:
        logger.warning("Europe PMC live enrichment failed: %s", exc)
        return [], {}


def _parse_ctgov_study(study: dict[str, Any]) -> dict[str, Any] | None:
    proto = study.get("protocolSection") or {}
    ident = proto.get("identificationModule") or {}
    nct_id = str(ident.get("nctId") or "").strip().upper()
    if not nct_id:
        return None
    title = str(ident.get("briefTitle") or ident.get("officialTitle") or nct_id).strip()
    status_mod = proto.get("statusModule") or {}
    status = str(status_mod.get("overallStatus") or "UNKNOWN").strip()
    design_mod = proto.get("designModule") or {}
    phases = [str(p).strip() for p in (design_mod.get("phases") or []) if str(p).strip()]
    enrollment_info = design_mod.get("enrollmentInfo") or {}
    enrollment = enrollment_info.get("count")
    cond_mod = proto.get("conditionsModule") or {}
    conditions = [str(c).strip() for c in (cond_mod.get("conditions") or []) if str(c).strip()]
    arms_mod = proto.get("armsInterventionsModule") or {}
    interventions = [
        str(item.get("name")).strip()
        for item in (arms_mod.get("interventions") or [])
        if isinstance(item, dict) and item.get("name")
    ]
    sponsor_mod = proto.get("sponsorCollaboratorsModule") or {}
    lead_sponsor = str((sponsor_mod.get("leadSponsor") or {}).get("name") or "").strip()

    return {
        "nct_id": nct_id,
        "title": title,
        "status": status,
        "phases": phases,
        "enrollment": enrollment,
        "conditions": conditions,
        "interventions": interventions,
        "lead_sponsor": lead_sponsor,
        "url": f"https://clinicaltrials.gov/study/{nct_id}",
    }


def _condense_trial_query(query: str) -> str:
    without_ncts = _NCT_RE.sub(" ", query)
    words = re.findall(r"[A-Za-z0-9][A-Za-z0-9-]*", without_ncts)
    if len(words) <= 8:
        return " ".join(words).strip()
    filtered = [w for w in words if w.lower() not in _TRIAL_STOPWORDS]
    chosen = filtered[:8] if filtered else words[:8]
    return " ".join(chosen).strip()


def fetch_live_clinical_trials(
    query: str,
    extra_nct_ids: list[str] | None = None,
    max_studies: int = 5,
) -> list[dict[str, Any]]:
    """Query ClinicalTrials.gov API v2 for matching trials and explicit NCT IDs."""
    clean_q = (query or "").strip()
    mentioned_ncts: list[str] = []
    seen_ncts: set[str] = set()
    for raw in _NCT_RE.findall(clean_q) + list(extra_nct_ids or []):
        nct = str(raw).strip().upper()
        if _NCT_RE.fullmatch(nct) and nct not in seen_ncts:
            seen_ncts.add(nct)
            mentioned_ncts.append(nct)

    if (not clean_q and not mentioned_ncts) or max_studies <= 0:
        return []

    cache_key = (clean_q.lower(), tuple(mentioned_ncts), int(max_studies))
    hit, cached = _TRIALS_CACHE.get(cache_key)
    if hit:
        return list(cached)

    studies_out: list[dict[str, Any]] = []
    added_ids: set[str] = set()

    try:
        if mentioned_ncts:
            id_params = urllib.parse.urlencode(
                {
                    "filter.ids": ",".join(mentioned_ncts),
                    "pageSize": str(max(max_studies, len(mentioned_ncts))),
                    "format": "json",
                }
            )
            id_url = f"https://clinicaltrials.gov/api/v2/studies?{id_params}"
            id_data = json.loads(_http_get_text(id_url, timeout_s=_DEFAULT_TIMEOUT_S))
            for st in id_data.get("studies", []):
                parsed = _parse_ctgov_study(st)
                if parsed and parsed["nct_id"] not in added_ids:
                    added_ids.add(parsed["nct_id"])
                    studies_out.append(parsed)

        condensed_q = _condense_trial_query(clean_q)
        if condensed_q and len(studies_out) < max_studies:
            term_params = urllib.parse.urlencode(
                {
                    "query.term": condensed_q,
                    "pageSize": str(int(max_studies)),
                    "format": "json",
                }
            )
            term_url = f"https://clinicaltrials.gov/api/v2/studies?{term_params}"
            term_data = json.loads(_http_get_text(term_url, timeout_s=_DEFAULT_TIMEOUT_S))
            for st in term_data.get("studies", []):
                parsed = _parse_ctgov_study(st)
                if parsed and parsed["nct_id"] not in added_ids:
                    added_ids.add(parsed["nct_id"])
                    studies_out.append(parsed)
                if len(studies_out) >= max_studies:
                    break

        studies_out = studies_out[:max_studies]
        _TRIALS_CACHE.set(cache_key, studies_out)
        return list(studies_out)
    except Exception as exc:
        logger.warning("ClinicalTrials.gov live fetch failed: %s", exc)
        return studies_out[:max_studies]


def _bib_citekey(doc: DocumentRecord) -> str:
    last_name = ""
    if doc.authors:
        parts = re.findall(r"[A-Za-z]+", doc.authors[0])
        if parts:
            last_name = parts[-1].lower()
    year_str = str(doc.year) if doc.year else ""
    safe_pmid = re.sub(r"[^A-Za-z0-9]", "", doc.pmid)
    if last_name:
        return f"{last_name}{year_str}_{safe_pmid}"
    return f"pmid{safe_pmid}"


def format_bibtex(docs: Sequence[DocumentRecord]) -> str:
    """Format cited DocumentRecords into clean BibTeX @article entries."""
    seen: set[str] = set()
    entries: list[str] = []
    for doc in docs:
        if not doc.pmid or doc.pmid in seen:
            continue
        seen.add(doc.pmid)
        key = _bib_citekey(doc)
        authors = " and ".join(doc.authors) if doc.authors else "Unknown"
        title = (doc.title or "").strip().rstrip(".")
        lines = [
            f"@article{{{key},",
            f"  author = {{{authors}}},",
            f"  title = {{{{{title}}}}},",
        ]
        if doc.journal:
            lines.append(f"  journal = {{{doc.journal}}},")
        if doc.year:
            lines.append(f"  year = {{{doc.year}}},")
        if doc.doi:
            lines.append(f"  doi = {{{doc.doi}}},")
        lines.append(f"  pmid = {{{doc.pmid}}},")
        lines.append(f"  url = {{https://pubmed.ncbi.nlm.nih.gov/{doc.pmid}/}}")
        lines.append("}")
        entries.append("\n".join(lines))
    return "\n\n".join(entries)


def optional_llm_summarize(
    query: str,
    passages: list[RetrievedPassage],
    provider: str,
    api_key: str | None = None,
    model: str | None = None,
) -> str | None:
    """Optionally synthesize a cited summary using Gemini, OpenAI, or local Ollama.

    Returns None when provider is 'extractive', no credentials are available,
    or the upstream call fails. Never logs or persists API keys.
    """
    prov = (provider or "extractive").strip().lower()
    if prov in {"", "extractive", "none"} or not passages:
        return None

    context_lines = [
        f"[{p.chunk.chunk_id}] ({p.chunk.section}) {p.chunk.title}: {p.chunk.text}"
        for p in passages[:6]
    ]
    context_block = "\n".join(context_lines)
    system_prompt = (
        "You are a biomedical evidence summarizer. Answer ONLY using the provided passages. "
        "Write 1 to 3 concise, factual sentences. Every sentence MUST include a verbatim citation tag "
        "from the passages formatted exactly as [PMID:<pmid>#c_<idx>]. "
        "Do not invent numbers, genes, drugs, or clinical trial identifiers. "
        "If the passages do not contain sufficient evidence, reply exactly: INSUFFICIENT_EVIDENCE."
    )
    user_prompt = f"Passages:\n{context_block}\n\nQuestion: {query.strip()}"

    try:
        if prov == "gemini":
            key = (
                (api_key or "").strip()
                or os.environ.get("GEMINI_API_KEY", "").strip()
                or os.environ.get("GOOGLE_API_KEY", "").strip()
            )
            if not key:
                return None
            mdl = (model or "").strip() or "gemini-2.5-flash"
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{urllib.parse.quote(mdl)}:generateContent"
            data = _http_post_json(
                url,
                {
                    "systemInstruction": {"parts": [{"text": system_prompt}]},
                    "contents": [{"parts": [{"text": user_prompt}]}],
                    "generationConfig": {"temperature": 0.0},
                },
                headers={"x-goog-api-key": key},
            )
            text = (
                data.get("candidates", [{}])[0]
                .get("content", {})
                .get("parts", [{}])[0]
                .get("text", "")
            )
            return str(text).strip() or None

        if prov == "openai":
            key = (api_key or "").strip() or os.environ.get("OPENAI_API_KEY", "").strip()
            if not key:
                return None
            mdl = (model or "").strip() or "gpt-4o-mini"
            data = _http_post_json(
                "https://api.openai.com/v1/chat/completions",
                {
                    "model": mdl,
                    "temperature": 0.0,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                },
                headers={"Authorization": f"Bearer {key}"},
            )
            text = data.get("choices", [{}])[0].get("message", {}).get("content", "")
            return str(text).strip() or None

        if prov == "ollama":
            mdl = (model or "").strip() or os.environ.get("SCIRAG_OLLAMA_MODEL", "qwen2.5")
            data = _http_post_json(
                "http://127.0.0.1:11434/api/chat",
                {
                    "model": mdl,
                    "stream": False,
                    "options": {"temperature": 0},
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                },
            )
            text = (data.get("message") or {}).get("content", "")
            return str(text).strip() or None

        return None
    except Exception:
        logger.warning("Optional LLM summarization failed for provider=%s", prov)
        return None
