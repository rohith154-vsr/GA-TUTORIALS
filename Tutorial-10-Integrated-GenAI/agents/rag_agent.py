"""
Tutorial 10: RAG Retrieval Agent
"""
from typing import List, Dict

class RAGRetrievalAgent:
    def __init__(self, indexer):
        self.indexer = indexer

    def retrieve(self, query: str, top_k: int = 4) -> Dict:
        results = self.indexer.search(query, top_k=top_k)
        
        context_lines = []
        citations = []
        for r in results:
            c = r["chunk"]
            context_lines.append(f"[Page {c['page']} | Chunk #{c['chunk_id']}]: {c['text']}")
            citations.append({
                "page": c["page"],
                "chunk_id": c["chunk_id"],
                "similarity": r["similarity"],
                "text_snippet": c["text"][:100] + "..."
            })
            
        return {
            "agent": "rag_retrieval_agent",
            "query": query,
            "context": "\n\n".join(context_lines),
            "citations": citations,
            "num_retrieved": len(results)
        }
