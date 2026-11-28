"""
Tutorial 10 Capstone: Vector Store Indexer (FAISS Engine + Sentence Transformers)
---------------------------------------------------------------------------------
High-performance semantic vector database indexer integrating:
- SentenceTransformer ('all-MiniLM-L6-v2') 384-dimensional dense embeddings.
- FAISS (Facebook AI Similarity Search) IndexFlatIP index.
- L2 vector normalization mapping inner products to exact cosine similarities [-1.0, 1.0].
- Document chunk storage with rich metadata (chunk_id, page_number, source_tag).
- Sub-millisecond top-K semantic nearest neighbor retrieval.
- Strict vector dimension validation ensuring supplied dimensions match model coordinates.
"""

import os
from typing import List, Dict, Optional, Any
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

class VectorIndexer:
    """
    Production FAISS Vector Indexer backed by SentenceTransformer dense embeddings.
    """
    def __init__(self, model_name: str = "all-MiniLM-L6-v2", dim: Optional[int] = None):
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)
        model_dim = getattr(self.model, "get_embedding_dimension", self.model.get_sentence_embedding_dimension)()

        # Strict validation: prevent silent dimension discrepancy
        if dim is not None and dim != model_dim:
            raise ValueError(
                f"Dimension mismatch: supplied dim={dim} does not match model '{model_name}' "
                f"native embedding dimension ({model_dim}). Omit dim or pass dim={model_dim}."
            )

        self.dim = model_dim
        self.chunks: List[Dict[str, Any]] = []
        self.index = faiss.IndexFlatIP(self.dim)

    def embed_texts(self, texts: List[str]) -> np.ndarray:
        """Generates L2-normalized dense vector coordinates using SentenceTransformer."""
        if not texts:
            return np.empty((0, self.dim), dtype="float32")
        embeddings = self.model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
        embeddings = embeddings.astype("float32")
        faiss.normalize_L2(embeddings)
        return embeddings

    def build_index(self, chunks: List[Dict[str, Any]]):
        """
        Embeds all text chunks and builds the FAISS IndexFlatIP index.
        Each chunk is expected to be a dictionary with at minimum:
        {'chunk_id': int, 'page': int, 'text': str, ...}
        """
        self.chunks = list(chunks)
        self.index.reset()

        if not chunks:
            return

        texts = [c["text"] for c in chunks]
        vectors = self.embed_texts(texts)
        self.index.add(vectors)

    def search(self, query: str, top_k: int = 4) -> List[Dict[str, Any]]:
        """
        Executes semantic nearest-neighbor retrieval on the FAISS index.
        Returns top-K matching chunks along with cosine similarity scores and page metadata.
        Returns empty list if the index has not been built or contains no chunks.
        """
        if self.index.ntotal == 0 or len(self.chunks) == 0:
            return []

        # Encode and normalize query
        q_vec = self.embed_texts([query])

        top_k = min(top_k, self.index.ntotal)
        distances, indices = self.index.search(q_vec, top_k)

        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx >= 0 and idx < len(self.chunks):
                chunk_meta = self.chunks[idx]
                results.append({
                    "chunk": chunk_meta,
                    "similarity": float(dist),
                    "page": chunk_meta.get("page", 1),
                    "chunk_id": chunk_meta.get("chunk_id", idx),
                    "text": chunk_meta.get("text", "")
                })
        return results

    def get_stats(self) -> Dict[str, Any]:
        """Returns diagnostic statistics of the vector index."""
        return {
            "model_name": self.model_name,
            "embedding_dimension": self.dim,
            "total_indexed_chunks": self.index.ntotal,
            "index_type": "faiss.IndexFlatIP (Cosine Similarity)"
        }
