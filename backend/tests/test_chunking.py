"""Tests for page-aware PDF extraction, academic tokenization, and non-crossing chunk boundaries."""

from pathlib import Path

from app.pdf_processor import chunk_page_text, extract_pdf_chunks, tokenize_academic
from app.seed import generate_sample_pdfs


def test_tokenize_academic_preserves_cs_terms():
    tokens = tokenize_academic("Explain B+ tree indexing vs BCNF and 2NF in DBMS.")
    assert "bplus_tree" in tokens
    assert "bcnf" in tokens
    assert "2nf" in tokens
    assert "dbms" in tokens


def test_chunk_page_text_overlap():
    text = ("Deadlock prevention eliminates one Coffman condition. " * 35).strip()
    chunks = chunk_page_text(text, chunk_size=300, chunk_overlap=70)
    assert len(chunks) >= 3
    for ch in chunks:
        assert len(ch) <= 320


def test_extract_pdf_chunks_exact_pages(tmp_path: Path):
    specs = generate_sample_pdfs(tmp_path)
    assert len(specs) == 3

    os_spec = specs[0]
    doc_id, page_count, chunks = extract_pdf_chunks(
        pdf_path=os_spec["path"],
        subject=os_spec["subject"],
        doc_type=os_spec["doc_type"],
        doc_id="test_os",
        chunk_size=720,
        chunk_overlap=140,
    )
    assert doc_id == "test_os"
    assert page_count == 5
    assert len(chunks) >= 5
    # Verify every chunk has valid 1-indexed page number within bounds
    assert all(1 <= c.page_number <= page_count for c in chunks)
    # Page 2 must contain Banker's Algorithm
    p2_text = " ".join(c.text for c in chunks if c.page_number == 2)
    assert "Banker" in p2_text
