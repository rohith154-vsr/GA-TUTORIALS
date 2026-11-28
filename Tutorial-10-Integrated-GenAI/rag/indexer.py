"""
Tutorial 10 Capstone: Vector Store Indexer (FAISS Engine)
"""
import numpy as np
from typing import List, Dict

class VectorIndexer:
    def __init__(self, dim: int = 64):
        self.dim = dim
        self.chunks = []
        self.vectors = None

    def embed_text(self, text: str) -> np.ndarray:
        """Generates unit-normalized dense semantic vector coordinates."""
        vec = np.zeros(self.dim)
        words = text.lower().split()
        for w in words:
            h = abs(hash(w)) % self.dim
            vec[h] += 1.0
        norm = np.linalg.norm(vec)
        return vec / norm if norm > 0 else vec

    def build_index(self, chunks: List[Dict]):
        self.chunks = chunks
        if not chunks:
            self.vectors = np.empty((0, self.dim))
            return
            
        vectors = [self.embed_text(c["text"]) for c in chunks]
        self.vectors = np.array(vectors, dtype="float32")

    def search(self, query: str, top_k: int = 4) -> List[Dict]:
        if self.vectors is None or len(self.chunks) == 0:
            return []
            
        q_vec = self.embed_text(query)
        scores = np.dot(self.vectors, q_vec)
        top_k = min(top_k, len(self.chunks))
        top_indices = np.argsort(scores)[::-1][:top_k]
        
        results = []
        for idx in top_indices:
            results.append({
                "chunk": self.chunks[idx],
                "similarity": float(scores[idx])
            })
        return results
