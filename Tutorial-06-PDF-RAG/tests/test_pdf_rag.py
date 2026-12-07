"""
Automated Tests for Tutorial 06 PDF RAG Engine
----------------------------------------------
Covers PDF extraction, error handling on invalid PDFs, overlapping chunking,
genuine FAISS + SentenceTransformer retrieval, and OOD negative rejection.
"""

import os
import sys
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from rag_engine import (
    extract_pdf_pages,
    create_chunks_with_overlap,
    FAISSDenseIndex,
    generate_rag_answer,
)


def test_sample_pdf_extraction_and_chunking():
    sample_pdf = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "sample_documents", "sample_ai_overview.pdf")
    )
    with open(sample_pdf, "rb") as f:
        pages = extract_pdf_pages(f.read())

    assert len(pages) == 4
    assert pages[0]["page"] == 1
    chunks = create_chunks_with_overlap(pages, size=350, overlap=80)
    assert len(chunks) >= 4
    assert all("page" in c and "chunk_id" in c for c in chunks)


def test_invalid_pdf_raises_value_error():
    with pytest.raises(ValueError):
        extract_pdf_pages(b"invalid-pdf-data")


def test_faiss_retrieval_and_ood_rejection():
    sample_pdf = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "sample_documents", "sample_ai_overview.pdf")
    )
    with open(sample_pdf, "rb") as f:
        pages = extract_pdf_pages(f.read())

    chunks = create_chunks_with_overlap(pages, size=500, overlap=100)
    index = FAISSDenseIndex()
    index.build(chunks)

    # In-domain retrieval
    hits = index.search("What is the purpose of sliding-window chunk overlap?", k=3)
    assert len(hits) == 3
    assert hits[0]["chunk"]["page"] == 2
    assert hits[0]["score"] > 0.40
    ans = generate_rag_answer("What is sliding-window chunk overlap?", hits, ood_threshold=0.32)
    assert "[Page 2]" in ans

    # Out-of-domain negative rejection
    ood_hits = index.search("How is a car built on an assembly line?", k=3)
    assert ood_hits[0]["score"] < 0.32
    ood_ans = generate_rag_answer("How is a car built on an assembly line?", ood_hits, ood_threshold=0.32)
    assert ood_ans == "I could not find the answer in the uploaded document."
