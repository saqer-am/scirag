"""Tests for biomedical identifier-preserving tokenization and multi-format ingestion."""

from __future__ import annotations

import gzip
import json
import re
from pathlib import Path

from scirag.ingest import (
    chunk_document,
    ingest_corpus,
    parse_europepmc_xml,
    parse_jsonl,
    parse_markdown,
    parse_pubmed_xml,
)
from scirag.schemas import DocumentRecord
from scirag.tokenizer import extract_bio_identifiers, tokenize_biomedical

ROOT = Path(__file__).resolve().parents[1]
CORPUS_PATH = ROOT / "data" / "pubmed_real_corpus.jsonl.gz"
QA_PATH = ROOT / "data" / "benchmark_qa_100.jsonl"
NDA_RE = re.compile(r"ox2r|orexin|hcrtr2|7l1u|suvorexant|daridorexant|nhaagiltm", re.IGNORECASE)


def test_tokenizer_preserves_bio_identifiers() -> None:
    text = (
        "TCMDC-135051 inhibits PfCLK3 G449P; JAK1 vs JAK2; "
        "CYP2C19*2 rs4244285 HLA-B*57:01 p.Val600Glu 5N69 3SN6 4EIY C797S T790M."
    )
    tokens = tokenize_biomedical(text)
    for expected in [
        "tcmdc-135051",
        "pfclk3",
        "g449p",
        "jak1",
        "jak2",
        "cyp2c19*2",
        "rs4244285",
        "hla-b*57:01",
        "p.val600glu",
        "5n69",
        "3sn6",
        "4eiy",
        "c797s",
        "t790m",
    ]:
        assert expected in tokens


def test_tokenizer_removes_stopwords_and_keeps_subtokens() -> None:
    tokens = tokenize_biomedical("The inhibitor TCMDC-135051 is active against the kinase in vitro.")
    assert "the" not in tokens
    assert "against" not in tokens
    assert "tcmdc-135051" in tokens
    assert "tcmdc" in tokens
    assert "135051" in tokens


def test_extract_bio_identifiers_filters_units_and_years() -> None:
    text = "In 2021, dosing 10mg over 24hr of TCMDC-135051 inhibited PfCLK3 (PDB 5N69) and CYP2C19*2."
    ids = extract_bio_identifiers(text)
    assert "TCMDC-135051" in ids
    assert "PfCLK3" in ids
    assert "5N69" in ids
    assert "CYP2C19*2" in ids
    assert "2021" not in ids
    assert "10mg" not in ids
    assert "24hr" not in ids


def test_parse_pubmed_xml_structured_sections() -> None:
    xml = """<?xml version="1.0"?>
    <PubmedArticleSet>
      <PubmedArticle>
        <MedlineCitation>
          <PMID>990001</PMID>
          <Article>
            <Journal><JournalIssue><PubDate><Year>2023</Year></PubDate></JournalIssue><Title>Nature</Title></Journal>
            <ArticleTitle>ADRB2 activation in PDB 3SN6</ArticleTitle>
            <Abstract>
              <AbstractText Label="METHODS">Cryo-EM and crystallography of ADRB2.</AbstractText>
              <AbstractText Label="RESULTS">TM6 swung outward by 14 A in 3SN6.</AbstractText>
            </Abstract>
            <AuthorList><Author><LastName>Kobilka</LastName><ForeName>BK</ForeName></Author></AuthorList>
          </Article>
        </MedlineCitation>
        <PubmedData><ArticleIdList><ArticleId IdType="doi">10.1038/test1</ArticleId></ArticleIdList></PubmedData>
      </PubmedArticle>
    </PubmedArticleSet>"""
    docs = parse_pubmed_xml(xml)
    assert len(docs) == 1
    doc = docs[0]
    assert doc.pmid == "990001"
    assert doc.doi == "10.1038/test1"
    assert doc.year == 2023
    assert doc.journal == "Nature"
    assert doc.authors == ["BK Kobilka"]
    assert "METHODS" in doc.sections
    assert "RESULTS" in doc.sections


def test_parse_europepmc_search_and_jats_xml() -> None:
    search_xml = """<responseWrapper><resultList><result>
      <pmid>880001</pmid><doi>10.1000/epmc</doi>
      <title>A2AR 5G53 active structure</title>
      <abstractText>A2AR bound to mini-Gs in 5G53.</abstractText>
      <journalTitle>Science</journalTitle><pubYear>2016</pubYear>
      <authorString>Carpenter B, Tate CG</authorString>
    </result></resultList></responseWrapper>"""
    docs = parse_europepmc_xml(search_xml)
    assert len(docs) == 1
    assert docs[0].pmid == "880001"
    assert docs[0].source == "europepmc_xml"

    jats_xml = """<article>
      <front><article-meta>
        <article-id pub-id-type="pmid">880002</article-id>
        <article-id pub-id-type="doi">10.1000/jats</article-id>
        <title-group><article-title>Omecamtiv mecarbil 5N69</article-title></title-group>
        <abstract><p>Beta-cardiac myosin activator.</p></abstract>
      </article-meta></front>
      <body><sec><title>Results</title><p>Omecamtiv binds PDB 5N69 converter pocket.</p></sec></body>
    </article>"""
    jats_docs = parse_europepmc_xml(jats_xml)
    assert len(jats_docs) == 1
    assert jats_docs[0].pmid == "880002"
    assert "RESULTS" in jats_docs[0].sections


def test_parse_markdown_jsonl_and_gzip_ingest(tmp_path: Path) -> None:
    md = "# Myosin Modulation\npmid: 770001\ndoi: 10.1/md\n## ABSTRACT\nMavacamten stabilizes SRX.\n## RESULTS\nLVOT gradient fell."
    doc = parse_markdown(md)
    assert doc.pmid == "770001"
    assert doc.doi == "10.1/md"
    assert "ABSTRACT" in doc.sections
    assert "RESULTS" in doc.sections

    line = json.dumps({"pmid": "770002", "title": "Test", "abstract": "JAK1 selectivity."})
    j_docs = parse_jsonl(line)
    assert len(j_docs) == 1
    assert j_docs[0].sections["ABSTRACT"] == "JAK1 selectivity."

    gz_path = tmp_path / "mini.jsonl.gz"
    with gzip.open(gz_path, "wt", encoding="utf-8") as fh:
        fh.write(line + "\n")
    gz_docs, gz_chunks = ingest_corpus([gz_path])
    assert len(gz_docs) == 1
    assert len(gz_chunks) == 1
    assert gz_docs[0].pmid == "770002"


def test_chunk_document_exact_character_spans() -> None:
    sec_text = (
        "First sentence describes TCMDC-135051 inhibition of PfCLK3 at 40 nM. "
        "Second sentence details G449P resistance selection in 3D7 parasites. "
        "Third sentence confirms splicing arrest across 412 transcripts. "
        "Fourth sentence measures transmission blocking in SMFA assays."
    )
    doc = DocumentRecord(
        pmid="123456",
        title="PfCLK3 Study",
        sections={"RESULTS": sec_text},
    )
    chunks = chunk_document(doc, max_chars=150, overlap_chars=40)
    assert len(chunks) >= 2
    for idx, ch in enumerate(chunks):
        assert ch.chunk_id == f"PMID:123456#c_{idx}"
        assert sec_text[ch.char_start:ch.char_end] == ch.text
        assert ch.token_count > 0


def test_real_pubmed_corpus_and_100_qa_integrity() -> None:
    docs, chunks = ingest_corpus([CORPUS_PATH])
    assert 420 <= len(docs) <= 600
    assert 1100 <= len(chunks) <= 1800
    valid_pmids = {d.pmid for d in docs}
    assert len(valid_pmids) == len(docs)

    with gzip.open(CORPUS_PATH, "rt", encoding="utf-8") as fh:
        raw_corpus = fh.read()
    assert not NDA_RE.search(raw_corpus)

    qa_raw = QA_PATH.read_text(encoding="utf-8")
    assert not NDA_RE.search(qa_raw)
    qa_lines = [json.loads(line) for line in qa_raw.splitlines() if line.strip()]
    assert len(qa_lines) == 100
    assert sum(1 for q in qa_lines if q["answerable"]) == 75
    assert sum(1 for q in qa_lines if not q["answerable"]) == 25
    for q in qa_lines:
        for pmid in q["gold_pmids"]:
            assert pmid in valid_pmids, f"Gold PMID {pmid} missing from corpus"
