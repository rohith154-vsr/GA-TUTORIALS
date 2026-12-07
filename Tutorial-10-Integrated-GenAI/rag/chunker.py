"""
Tutorial 10 Capstone: Document Extraction & Chunker
"""
from typing import List, Dict
import pymupdf


DEFAULT_SAMPLE_PAGES: List[Dict] = [
    {
        "page": 1,
        "text": (
            "Generative Artificial Intelligence combines foundation language models with dynamic external "
            "knowledge bases. Retrieval-Augmented Generation (RAG) resolves hallucinations and temporal "
            "staleness by retrieving grounded documentation."
        ),
    },
    {
        "page": 2,
        "text": (
            "Document chunking using sliding-window overlap (e.g. 150 characters) ensures boundary "
            "continuity. Vector databases like FAISS execute inner product similarity search over "
            "normalized dense embeddings."
        ),
    },
    {
        "page": 3,
        "text": (
            "Autonomous multi-agent workflows employ specialized roles: Coordinator agents decompose "
            "intent, RAG agents retrieve passages, Tool agents calculate arithmetic, and Fact-Checking "
            "agents verify claim groundedness."
        ),
    },
]


def extract_pdf_text(file_bytes: bytes) -> List[Dict]:
    """Extracts text from PDF bytes page by page. Raises ValueError on invalid or empty PDFs."""
    if not file_bytes:
        raise ValueError("Uploaded PDF file is empty.")

    pages: List[Dict] = []
    try:
        doc = pymupdf.open(stream=file_bytes, filetype="pdf")
    except Exception as e:
        raise ValueError(f"Invalid or unreadable PDF file: {e}") from e

    try:
        for page_num in range(len(doc)):
            text = doc[page_num].get_text()
            if text.strip():
                pages.append({"page": page_num + 1, "text": text.strip()})
    finally:
        doc.close()

    if not pages:
        raise ValueError("No extractable text was found in the uploaded PDF.")
    return pages


def chunk_pages(pages: List[Dict], chunk_size: int = 800, chunk_overlap: int = 150) -> List[Dict]:
    """Splits pages into overlapping chunks while tracking source page provenance."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and < chunk_size.")

    chunks: List[Dict] = []
    chunk_counter = 0
    for p in pages:
        page_num = p["page"]
        text = p["text"]
        start = 0
        while start < len(text):
            end = min(start + chunk_size, len(text))
            content = text[start:end].strip()
            if content:
                chunks.append({
                    "chunk_id": chunk_counter,
                    "page": page_num,
                    "text": content,
                })
                chunk_counter += 1
            if end >= len(text):
                break
            start += chunk_size - chunk_overlap
    return chunks


def build_default_chunks(chunk_size: int = 500, chunk_overlap: int = 100) -> List[Dict]:
    """Builds chunks for the default in-memory knowledge base shared by Streamlit and FastAPI."""
    return chunk_pages(DEFAULT_SAMPLE_PAGES, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
