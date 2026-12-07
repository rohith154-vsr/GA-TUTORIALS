"""
Tutorial 06: Core PDF RAG Engine
--------------------------------
Shared retrieval-augmented generation pipeline used by both app.py and tutorial_06.ipynb:
1. PyMuPDF text extraction and whitespace normalization
2. Sliding-window chunking with configurable chunk_size and chunk_overlap
3. SentenceTransformer ('all-MiniLM-L6-v2') dense embeddings
4. FAISS IndexFlatIP cosine-similarity indexing and retrieval
5. Grounded answer synthesis (live Gemini API or honest offline extractive fallback)
"""

import os
import re
from typing import List, Dict
import numpy as np
import faiss
import pymupdf
from sentence_transformers import SentenceTransformer


def clean_text(text: str) -> str:
    """Normalize whitespace while preserving paragraph and sentence boundaries."""
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_pdf_pages(file_bytes: bytes) -> List[Dict]:
    """Extract cleaned page text using PyMuPDF. Raises ValueError on invalid or empty PDFs."""
    if not file_bytes:
        raise ValueError("Uploaded PDF is empty.")
    try:
        doc = pymupdf.open(stream=file_bytes, filetype="pdf")
    except Exception as e:
        raise ValueError(f"Unable to parse PDF file: {e}") from e

    pages: List[Dict] = []
    try:
        for page_num in range(len(doc)):
            cleaned = clean_text(doc[page_num].get_text())
            if cleaned:
                pages.append({"page": page_num + 1, "text": cleaned})
    finally:
        doc.close()

    if not pages:
        raise ValueError("No extractable text found in the PDF document.")
    return pages


def create_chunks_with_overlap(pages: List[Dict], size: int = 1000, overlap: int = 150) -> List[Dict]:
    """Split extracted pages into overlapping chunks while preserving page provenance."""
    if size <= 0:
        raise ValueError("Chunk size must be positive.")
    if overlap < 0 or overlap >= size:
        raise ValueError("Chunk overlap must be >= 0 and strictly less than chunk size.")

    chunks: List[Dict] = []
    chunk_id = 0
    for page in pages:
        text = page["text"]
        start = 0
        while start < len(text):
            end = min(start + size, len(text))
            chunk_text = text[start:end].strip()
            if chunk_text:
                chunks.append({
                    "chunk_id": chunk_id,
                    "page": page["page"],
                    "text": chunk_text,
                    "char_start": start,
                    "char_end": end,
                })
                chunk_id += 1
            if end >= len(text):
                break
            start += size - overlap
    return chunks


class FAISSDenseIndex:
    """Genuine FAISS IndexFlatIP cosine-similarity index backed by SentenceTransformers."""

    def __init__(self, embedder: SentenceTransformer = None, model_name: str = "all-MiniLM-L6-v2"):
        self.embedder = embedder or SentenceTransformer(model_name)
        self.dim = getattr(self.embedder, "get_embedding_dimension", self.embedder.get_sentence_embedding_dimension)()
        self.index = faiss.IndexFlatIP(self.dim)
        self.chunks: List[Dict] = []

    def build(self, chunks: List[Dict]):
        self.chunks = list(chunks)
        self.index.reset()
        if not chunks:
            return
        texts = [c["text"] for c in chunks]
        vectors = self.embedder.encode(texts, convert_to_numpy=True, show_progress_bar=False).astype("float32")
        faiss.normalize_L2(vectors)
        self.index.add(vectors)

    def search(self, query: str, k: int = 4) -> List[Dict]:
        if self.index.ntotal == 0 or not self.chunks:
            return []
        q_vec = self.embedder.encode([query], convert_to_numpy=True, show_progress_bar=False).astype("float32")
        faiss.normalize_L2(q_vec)
        top_k = min(k, self.index.ntotal)
        scores, indices = self.index.search(q_vec, top_k)
        results: List[Dict] = []
        for score, idx in zip(scores[0], indices[0]):
            if 0 <= idx < len(self.chunks):
                results.append({"chunk": self.chunks[idx], "score": float(score)})
        return results


def _call_gemini(prompt: str, key: str, model_id: str) -> str:
    try:
        from google import genai
        client = genai.Client(api_key=key.strip())
        resp = client.models.generate_content(model=model_id, contents=prompt)
        return resp.text or ""
    except ImportError:
        import google.generativeai as genai_legacy
        genai_legacy.configure(api_key=key.strip())
        client = genai_legacy.GenerativeModel(model_id)
        return client.generate_content(prompt).text


def simulate_local_extractive_rag(retrieved: List[Dict], ood_threshold: float = 0.32) -> str:
    """
    Transparent offline extractive fallback: rejects out-of-domain queries below ood_threshold,
    otherwise quotes top retrieved context with page provenance.
    """
    if not retrieved or retrieved[0]["score"] < ood_threshold:
        return "I could not find the answer in the uploaded document."

    top_item = retrieved[0]
    best_chunk = top_item["chunk"]
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", best_chunk["text"]) if len(s.strip()) > 10]
    summary = " ".join(sentences[:3]) if sentences else best_chunk["text"][:300]
    return (
        f"Based on **[Page {best_chunk['page']}]**, {summary}\n\n"
        f"*(Offline Extractive Synthesis — Chunk #{best_chunk['chunk_id']}, "
        f"Cosine Similarity: `{top_item['score']:.4f}`)*"
    )


def generate_rag_answer(
    question: str,
    retrieved: List[Dict],
    key: str = "",
    model_id: str = "gemini-2.0-flash",
    ood_threshold: float = 0.32,
) -> str:
    if not retrieved or retrieved[0]["score"] < ood_threshold:
        return "I could not find the answer in the uploaded document."

    context_str = "\n".join(
        f"[Page {item['chunk']['page']} | Chunk #{item['chunk']['chunk_id']}]\n{item['chunk']['text']}"
        for item in retrieved
    )

    strict_prompt = f"""You are a verified academic question-answering assistant.
Answer the user's question using ONLY the provided document context below.
Strict Grounding Rules:
1. If the exact answer cannot be definitively found in the document context, output strictly:
   "I could not find the answer in the uploaded document."
2. Never invent details, assume facts, or bring in ungrounded outside knowledge.
3. Cite the relevant source page numbers (e.g., [Page X]) in your answer.

Document Context:
{context_str}

User Question:
{question}

Answer:"""

    if key and key.strip() and key != "your_gemini_api_key_here":
        try:
            return _call_gemini(strict_prompt, key, model_id)
        except Exception as e:
            return (
                f"⚠️ **Gemini API Error:** {str(e)}\n\n*(Falling back to offline extractive synthesis)*\n\n"
                + simulate_local_extractive_rag(retrieved, ood_threshold=ood_threshold)
            )
    return simulate_local_extractive_rag(retrieved, ood_threshold=ood_threshold)
