"""Document ingestion and section-aware overlapping chunking for biomedical literature."""

from __future__ import annotations

import gzip
import json
import re
import xml.etree.ElementTree as ET
from hashlib import sha256
from pathlib import Path
from typing import Iterable

from scirag.schemas import DocumentChunk, DocumentRecord
from scirag.tokenizer import extract_bio_identifiers, tokenize_biomedical

_SECTION_ALIASES: dict[str, str] = {
    "ABSTRACT": "ABSTRACT",
    "BACKGROUND": "ABSTRACT",
    "INTRODUCTION": "ABSTRACT",
    "OBJECTIVE": "ABSTRACT",
    "OBJECTIVES": "ABSTRACT",
    "METHODS": "METHODS",
    "MATERIALS AND METHODS": "METHODS",
    "EXPERIMENTAL": "METHODS",
    "PATIENTS AND METHODS": "METHODS",
    "STUDY DESIGN": "METHODS",
    "RESULTS": "RESULTS",
    "FINDINGS": "RESULTS",
    "DISCUSSION": "DISCUSSION",
    "CONCLUSION": "DISCUSSION",
    "CONCLUSIONS": "DISCUSSION",
    "INTERPRETATION": "DISCUSSION",
}

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[])")


def normalize_section_name(raw_label: str | None) -> str:
    """Map heterogeneous XML/Markdown section headings into canonical RAG section labels."""
    if not raw_label:
        return "ABSTRACT"
    cleaned = re.sub(r"[^A-Za-z\s]", " ", raw_label).strip().upper()
    cleaned = re.sub(r"\s+", " ", cleaned)
    if cleaned in _SECTION_ALIASES:
        return _SECTION_ALIASES[cleaned]
    for key, canonical in _SECTION_ALIASES.items():
        if key in cleaned:
            return canonical
    return cleaned or "ABSTRACT"


def _iter_sentence_spans(text: str) -> list[tuple[int, int]]:
    """Return exact (start, end) character spans for sentences in ``text``."""
    if not text.strip():
        return []
    spans: list[tuple[int, int]] = []
    pos = 0
    for match in _SENTENCE_SPLIT_RE.finditer(text):
        end = match.start()
        seg = text[pos:end]
        ltrim = len(seg) - len(seg.lstrip())
        rtrim = len(seg) - len(seg.rstrip())
        if pos + ltrim < end - rtrim:
            spans.append((pos + ltrim, end - rtrim))
        pos = match.end()
    if pos < len(text):
        seg = text[pos:]
        ltrim = len(seg) - len(seg.lstrip())
        rtrim = len(seg) - len(seg.rstrip())
        if pos + ltrim < len(text) - rtrim:
            spans.append((pos + ltrim, len(text) - rtrim))
    return spans


def chunk_document(
    doc: DocumentRecord,
    *,
    max_chars: int = 900,
    overlap_chars: int = 120,
) -> list[DocumentChunk]:
    """Split a DocumentRecord into section-aware overlapping chunks with exact char spans.

    Guarantees ``section_text[chunk.char_start:chunk.char_end] == chunk.text`` for every chunk.
    """
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")
    if overlap_chars < 0 or overlap_chars >= max_chars:
        raise ValueError("overlap_chars must satisfy 0 <= overlap_chars < max_chars")

    sections: dict[str, str] = {}
    if doc.sections:
        for raw_sec, sec_text in doc.sections.items():
            if sec_text and sec_text.strip():
                canon = normalize_section_name(raw_sec)
                if canon in sections:
                    sections[canon] = f"{sections[canon]}\n{sec_text.strip()}"
                else:
                    sections[canon] = sec_text.strip()
    elif doc.abstract.strip():
        sections["ABSTRACT"] = doc.abstract.strip()

    chunks: list[DocumentChunk] = []
    chunk_counter = 0

    for section_name, section_text in sections.items():
        sent_spans = _iter_sentence_spans(section_text)
        if not sent_spans:
            continue

        idx = 0
        n_sents = len(sent_spans)
        while idx < n_sents:
            start_char = sent_spans[idx][0]
            end_idx = idx
            end_char = sent_spans[idx][1]

            # Greedily pack sentences up to max_chars; split oversized single sentence if needed.
            if end_char - start_char > max_chars:
                # Hard slice within long sentence while keeping exact char offsets.
                cursor = start_char
                while cursor < end_char:
                    slice_end = min(cursor + max_chars, end_char)
                    if slice_end < end_char:
                        ws = section_text.rfind(" ", cursor, slice_end)
                        if ws > cursor + max_chars // 2:
                            slice_end = ws
                    raw_slice = section_text[cursor:slice_end]
                    ltrim = len(raw_slice) - len(raw_slice.lstrip())
                    rtrim = len(raw_slice) - len(raw_slice.rstrip())
                    c_start = cursor + ltrim
                    c_end = slice_end - rtrim
                    if c_start < c_end:
                        c_text = section_text[c_start:c_end]
                        chunks.append(
                            DocumentChunk(
                                chunk_id=f"PMID:{doc.pmid}#c_{chunk_counter}",
                                pmid=doc.pmid,
                                doi=doc.doi,
                                title=doc.title,
                                section=section_name,
                                text=c_text,
                                char_start=c_start,
                                char_end=c_end,
                                token_count=len(tokenize_biomedical(c_text)),
                                bio_entities=extract_bio_identifiers(c_text),
                            )
                        )
                        chunk_counter += 1
                    if slice_end >= end_char:
                        break
                    cursor = max(cursor + 1, slice_end - overlap_chars)
                idx += 1
                continue

            while end_idx + 1 < n_sents and (sent_spans[end_idx + 1][1] - start_char) <= max_chars:
                end_idx += 1
                end_char = sent_spans[end_idx][1]

            c_text = section_text[start_char:end_char]
            chunks.append(
                DocumentChunk(
                    chunk_id=f"PMID:{doc.pmid}#c_{chunk_counter}",
                    pmid=doc.pmid,
                    doi=doc.doi,
                    title=doc.title,
                    section=section_name,
                    text=c_text,
                    char_start=start_char,
                    char_end=end_char,
                    token_count=len(tokenize_biomedical(c_text)),
                    bio_entities=extract_bio_identifiers(c_text),
                )
            )
            chunk_counter += 1

            if end_idx >= n_sents - 1:
                break

            # Step back from end_idx to retain approximately overlap_chars of context.
            next_idx = end_idx + 1
            if overlap_chars > 0:
                overlap_start = end_idx
                while overlap_start > idx and (end_char - sent_spans[overlap_start][0]) < overlap_chars:
                    overlap_start -= 1
                if overlap_start > idx:
                    next_idx = overlap_start
            idx = next_idx

    return chunks


def _elem_text(elem: ET.Element | None) -> str:
    if elem is None:
        return ""
    return re.sub(r"\s+", " ", "".join(elem.itertext())).strip()


def parse_pubmed_xml(xml_text: str) -> list[DocumentRecord]:
    """Parse PubMed E-utilities XML (``PubmedArticleSet`` / ``PubmedArticle``) into DocumentRecords."""
    root = ET.fromstring(xml_text)
    articles = root.findall(".//PubmedArticle")
    if not articles and root.tag == "PubmedArticle":
        articles = [root]

    records: list[DocumentRecord] = []
    for article in articles:
        pmid = _elem_text(article.find(".//MedlineCitation/PMID")) or _elem_text(article.find(".//PMID"))
        if not pmid:
            continue
        title = _elem_text(article.find(".//Article/ArticleTitle"))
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
            label = normalize_section_name(ab.attrib.get("Label") or ab.attrib.get("NlmCategory"))
            sections[label] = f"{sections[label]} {text}".strip() if label in sections else text
            abstract_parts.append(text)

        authors: list[str] = []
        for auth in article.findall(".//Article/AuthorList/Author"):
            last = _elem_text(auth.find("LastName"))
            fore = _elem_text(auth.find("ForeName")) or _elem_text(auth.find("Initials"))
            if last:
                authors.append(f"{fore} {last}".strip())

        year_str = _elem_text(article.find(".//Article/Journal/JournalIssue/PubDate/Year"))
        year = int(year_str) if year_str.isdigit() else None
        journal = _elem_text(article.find(".//Article/Journal/Title")) or None

        records.append(
            DocumentRecord(
                pmid=pmid,
                doi=doi,
                title=title,
                abstract=" ".join(abstract_parts),
                sections=sections or ({"ABSTRACT": " ".join(abstract_parts)} if abstract_parts else {}),
                authors=authors,
                year=year,
                journal=journal,
                source="pubmed_xml",
            )
        )
    return records


def parse_europepmc_xml(xml_text: str) -> list[DocumentRecord]:
    """Parse Europe PMC search XML (``<result>``) or JATS full-text XML (``<article>``)."""
    root = ET.fromstring(xml_text)
    records: list[DocumentRecord] = []

    # 1) Europe PMC REST search result format
    results = root.findall(".//resultList/result")
    if results or root.tag == "result":
        if root.tag == "result":
            results = [root]
        for res in results:
            pmid = _elem_text(res.find("pmid")) or _elem_text(res.find("id"))
            if not pmid:
                continue
            title = _elem_text(res.find("title"))
            doi = _elem_text(res.find("doi")) or None
            abstract = _elem_text(res.find("abstractText"))
            year_str = _elem_text(res.find("pubYear"))
            year = int(year_str) if year_str.isdigit() else None
            journal = _elem_text(res.find("journalTitle")) or None
            author_str = _elem_text(res.find("authorString"))
            authors = [a.strip() for a in author_str.split(",") if a.strip()] if author_str else []
            records.append(
                DocumentRecord(
                    pmid=pmid,
                    doi=doi,
                    title=title,
                    abstract=abstract,
                    sections={"ABSTRACT": abstract} if abstract else {},
                    authors=authors,
                    year=year,
                    journal=journal,
                    source="europepmc_xml",
                )
            )
        return records

    # 2) JATS full-text XML format
    articles = root.findall(".//article")
    if root.tag == "article":
        articles = [root]
    for art in articles:
        pmid = ""
        doi: str | None = None
        for aid in art.findall(".//front//article-id"):
            pub_id_type = aid.attrib.get("pub-id-type")
            if pub_id_type == "pmid":
                pmid = _elem_text(aid)
            elif pub_id_type == "doi":
                doi = _elem_text(aid)
            elif not pmid and pub_id_type == "pmcid":
                pmid = _elem_text(aid)
        if not pmid:
            continue
        title = _elem_text(art.find(".//front//article-title"))
        abstract = _elem_text(art.find(".//front//abstract"))
        sections: dict[str, str] = {}
        if abstract:
            sections["ABSTRACT"] = abstract
        for sec in art.findall(".//body/sec"):
            sec_title = _elem_text(sec.find("title"))
            canon = normalize_section_name(sec_title)
            paragraphs = [_elem_text(p) for p in sec.findall(".//p") if _elem_text(p)]
            sec_body = " ".join(paragraphs)
            if sec_body:
                sections[canon] = f"{sections[canon]} {sec_body}".strip() if canon in sections else sec_body
        year_str = _elem_text(art.find(".//front//pub-date/year"))
        year = int(year_str) if year_str.isdigit() else None
        journal = _elem_text(art.find(".//front//journal-title")) or None
        records.append(
            DocumentRecord(
                pmid=pmid,
                doi=doi,
                title=title,
                abstract=abstract,
                sections=sections,
                year=year,
                journal=journal,
                source="europepmc_xml",
            )
        )
    return records


def parse_markdown(
    md_text: str, default_id: str | None = None, *, default_title: str | None = None
) -> DocumentRecord:
    """Use the Markdown PMID, an explicit fallback ID, or a stable hash of the document."""
    lines = md_text.splitlines()
    title = ""
    pmid = default_id
    doi: str | None = None
    sections: dict[str, str] = {}
    current_sec = "ABSTRACT"
    buf: list[str] = []

    def _flush() -> None:
        nonlocal buf
        text = " ".join(line.strip() for line in buf if line.strip()).strip()
        if text:
            sections[current_sec] = f"{sections[current_sec]} {text}".strip() if current_sec in sections else text
        buf = []

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("# ") and not title:
            title = stripped[2:].strip()
            continue
        if stripped.lower().startswith("pmid:"):
            pmid = stripped.split(":", 1)[1].strip() or pmid
            continue
        if stripped.lower().startswith("doi:"):
            doi = stripped.split(":", 1)[1].strip()
            continue
        if stripped.startswith("## "):
            _flush()
            current_sec = normalize_section_name(stripped[3:].strip())
            continue
        buf.append(line)
    _flush()

    if not pmid:
        # Match the universal newlines used when reading Markdown files from disk.
        content = md_text.replace("\r\n", "\n").replace("\r", "\n")
        pmid = f"DOC_{sha256(content.encode('utf-8')).hexdigest()[:8]}"
    abstract = sections.get("ABSTRACT", "")
    return DocumentRecord(
        pmid=pmid,
        doi=doi,
        title=title or default_title or default_id or pmid,
        abstract=abstract,
        sections=sections,
        source="markdown",
    )


def parse_jsonl(jsonl_text: str) -> list[DocumentRecord]:
    """Parse newline-delimited JSON records into DocumentRecords."""
    records: list[DocumentRecord] = []
    for raw_line in jsonl_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        payload = json.loads(line)
        if "sections" not in payload or not payload["sections"]:
            abstract = payload.get("abstract") or payload.get("text", "")
            if abstract:
                payload["sections"] = {"ABSTRACT": abstract}
        if "abstract" not in payload and "ABSTRACT" in payload.get("sections", {}):
            payload["abstract"] = payload["sections"]["ABSTRACT"]
        records.append(DocumentRecord(**payload))
    return records


def ingest_file(path: str | Path) -> list[DocumentRecord]:
    """Auto-detect file format (.xml, .md, .jsonl, .jsonl.gz, .json) and return parsed DocumentRecords."""
    file_path = Path(path)
    name_lower = file_path.name.lower()

    if name_lower.endswith(".gz"):
        with gzip.open(file_path, "rt", encoding="utf-8") as fh:
            content = fh.read()
        inner_name = name_lower[:-3]
        if inner_name.endswith(".jsonl"):
            return parse_jsonl(content)
        if inner_name.endswith(".xml"):
            if "<PubmedArticle" in content:
                return parse_pubmed_xml(content)
            return parse_europepmc_xml(content)
        if inner_name.endswith(".json"):
            data = json.loads(content)
            items = data if isinstance(data, list) else [data]
            return [DocumentRecord(**item) for item in items]
        raise ValueError(f"Unsupported compressed document format: {file_path.name}")

    content = file_path.read_text(encoding="utf-8")
    suffix = file_path.suffix.lower()

    if suffix == ".jsonl":
        return parse_jsonl(content)
    if suffix == ".md":
        return [parse_markdown(content, default_title=file_path.stem)]
    if suffix == ".xml":
        if "<PubmedArticle" in content:
            return parse_pubmed_xml(content)
        return parse_europepmc_xml(content)
    if suffix == ".json":
        data = json.loads(content)
        items = data if isinstance(data, list) else [data]
        return [DocumentRecord(**item) for item in items]
    raise ValueError(f"Unsupported document format: {file_path.suffix}")


def ingest_corpus(
    paths: Iterable[str | Path],
    *,
    max_chars: int = 900,
    overlap_chars: int = 120,
) -> tuple[list[DocumentRecord], list[DocumentChunk]]:
    """Ingest one or more files/directories and produce section-aware overlapping chunks."""
    docs: list[DocumentRecord] = []
    for raw_path in paths:
        p = Path(raw_path)
        if p.is_dir():
            for child in sorted(p.iterdir()):
                if child.is_file() and (
                    child.suffix.lower() in {".xml", ".md", ".jsonl", ".json"}
                    or child.name.lower().endswith((".jsonl.gz", ".xml.gz", ".json.gz"))
                ):
                    docs.extend(ingest_file(child))
        else:
            docs.extend(ingest_file(p))

    chunks: list[DocumentChunk] = []
    for doc in docs:
        chunks.extend(chunk_document(doc, max_chars=max_chars, overlap_chars=overlap_chars))
    return docs, chunks
