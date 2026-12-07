"""
Tutorial 10: Fact-Checking & Synthesis Agent (Lexical Grounding Verifier)
-----------------------------------------------------------------------
Evaluates response claims against retrieved context passages using a fast
lexical word overlap heuristic, while properly respecting deterministic tool
outputs and out-of-domain negative rejections.

IMPORTANT ACADEMIC NOTICE:
This component implements a lightweight LEXICAL WORD OVERLAP GROUNDING HEURISTIC.
It evaluates token-level presence in the retrieved context. It is NOT a formal
semantic Natural Language Inference (NLI) factual entailment model and does NOT
guarantee the complete elimination of subtle semantic hallucinations or logical
inconsistencies.
"""

import re
from typing import Dict, List, Any, Optional


class FactCheckAgent:
    def verify_and_synthesize(
        self,
        query: str,
        context: str,
        draft_answer: str,
        citations: List[Dict],
        tool_output: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Decomposes draft answer into atomic sentences and computes a lexical
        grounding estimate against retrieved context and verified tool outputs.
        """
        if "could not find the answer" in draft_answer.lower():
            return {
                "agent": "fact_check_agent",
                "grounding_method": "lexical_word_overlap_heuristic",
                "lexical_grounding_score": 100.0,
                "faithfulness_score": 100.0,
                "total_claims": 1,
                "supported_claims": 1,
                "unsupported_claims": 0,
                "hallucination_detected": False,
                "potential_hallucination_flag": False,
                "final_answer": draft_answer,
                "citations": citations,
                "methodology_notice": "Negative rejection grounded in context boundary enforcement.",
            }

        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", draft_answer) if len(s.strip()) > 8]
        if not sentences:
            sentences = [draft_answer]

        supported = 0
        context_lower = context.lower()
        tool_lower = (tool_output or "").lower().strip()
        stopwords = {"the", "is", "at", "which", "on", "and", "a", "an", "this", "that", "in", "to", "of", "for", "with"}

        for s in sentences:
            s_lower = s.lower()
            # Deterministic tool outputs (e.g. AST calculator results) are verified by tool execution
            if tool_lower and (tool_lower in s_lower or "calculated result:" in s_lower):
                supported += 1
                continue

            words = set(re.findall(r"\b\w+\b", s_lower)) - stopwords
            if not words:
                supported += 1
                continue
            match_count = sum(1 for w in words if w in context_lower)
            if match_count / len(words) >= 0.35:
                supported += 1

        unsupported = len(sentences) - supported
        grounding_pct = (supported / len(sentences)) * 100.0

        pages = sorted(list({c["page"] for c in citations if "page" in c}))
        page_str = ", ".join([f"[Page {p}]" for p in pages]) if pages else "Document"

        final_answer = draft_answer
        if page_str and "[Page" not in draft_answer and "could not find" not in draft_answer.lower():
            final_answer = f"According to {page_str}, {draft_answer}"

        return {
            "agent": "fact_check_agent",
            "grounding_method": "lexical_word_overlap_heuristic",
            "lexical_grounding_score": round(grounding_pct, 1),
            "faithfulness_score": round(grounding_pct, 1),
            "total_claims": len(sentences),
            "supported_claims": supported,
            "unsupported_claims": unsupported,
            "hallucination_detected": grounding_pct < 60.0,
            "potential_hallucination_flag": grounding_pct < 60.0,
            "final_answer": final_answer,
            "citations": citations,
            "methodology_notice": "Lexical word overlap heuristic; not a formal NLI factual entailment model.",
        }
