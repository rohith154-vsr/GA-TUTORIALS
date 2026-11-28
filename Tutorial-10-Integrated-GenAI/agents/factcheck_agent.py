"""
Tutorial 10: Fact-Checking & Synthesis Agent
"""
import re
from typing import Dict, List

class FactCheckAgent:
    def verify_and_synthesize(self, query: str, context: str, draft_answer: str, citations: List[Dict]) -> Dict:
        """
        Decomposes draft answer into atomic factual sentences and checks
        grounding against retrieved context.
        """
        sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+', draft_answer) if len(s.strip()) > 8]
        if not sentences:
            sentences = [draft_answer]
            
        supported = 0
        context_lower = context.lower()
        for s in sentences:
            words = set(re.findall(r'\b\w+\b', s.lower())) - {"the", "is", "at", "which", "on", "and", "a", "an", "this", "that"}
            if not words:
                supported += 1
                continue
            # Check overlap with context
            match_count = sum(1 for w in words if w in context_lower)
            if match_count / len(words) >= 0.35:
                supported += 1
                
        faithfulness_pct = (supported / len(sentences)) * 100.0
        
        # Format verified response with page tags
        pages = sorted(list({c["page"] for c in citations}))
        page_str = ", ".join([f"[Page {p}]" for p in pages]) if pages else "Document"
        
        final_answer = draft_answer
        if page_str and "[Page" not in draft_answer:
            final_answer = f"According to {page_str}, {draft_answer}"
            
        return {
            "agent": "fact_check_agent",
            "faithfulness_score": round(faithfulness_pct, 1),
            "total_claims": len(sentences),
            "supported_claims": supported,
            "hallucination_detected": faithfulness_pct < 60.0,
            "final_answer": final_answer,
            "citations": citations
        }
