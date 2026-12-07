"""
Tutorial 10: Master Coordinator Agent (Orchestration Engine)
------------------------------------------------------------
Orchestrates the multi-agent workflow:
1. Intent Routing:
   - When GEMINI_API_KEY is configured: Dispatches LLM-assisted JSON task routing.
   - When offline/no key: Falls back to deterministic regex pattern routing (clearly logged).
2. RAG Retrieval Agent: Semantic search on FAISS vector database honoring top_k.
3. Tool Execution Agent: Safe AST-based arithmetic calculation for math sub-tasks.
4. Response Synthesis:
   - Live Gemini synthesis when API is configured.
   - Local deterministic grounded synthesis when offline or upon API error.
5. Fact-Checking Agent: Lexical claim grounding verification against retrieved context & tool output.
"""

import os
import re
import json
from pathlib import Path
from typing import Dict
from dotenv import load_dotenv
from .rag_agent import RAGRetrievalAgent
from .tool_agent import ToolExecutionAgent
from .factcheck_agent import FactCheckAgent

_APP_ROOT = Path(__file__).resolve().parent.parent
if (_APP_ROOT / ".env").exists():
    load_dotenv(_APP_ROOT / ".env")
elif (_APP_ROOT.parent / ".env").exists():
    load_dotenv(_APP_ROOT.parent / ".env")
else:
    load_dotenv()


def _generate_with_gemini(api_key: str, model_name: str, prompt: str) -> str:
    """Call Gemini using google-genai (preferred) or legacy google-generativeai."""
    try:
        from google import genai
        client = genai.Client(api_key=api_key)
        resp = client.models.generate_content(model=model_name, contents=prompt)
        return resp.text or ""
    except ImportError:
        import google.generativeai as genai_legacy
        genai_legacy.configure(api_key=api_key)
        client = genai_legacy.GenerativeModel(model_name)
        resp = client.generate_content(prompt)
        return resp.text


class CoordinatorAgent:
    def __init__(self, indexer):
        self.rag_agent = RAGRetrievalAgent(indexer)
        self.tool_agent = ToolExecutionAgent()
        self.factcheck_agent = FactCheckAgent()
        self.api_key = os.getenv("GEMINI_API_KEY", "").strip()
        self.model_name = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")

    def run_workflow(self, query: str, top_k: int = 3) -> Dict:
        """
        Orchestrates full user workflow with transparent mode recording:
        Intent Analysis -> RAG Retrieval -> Tool Execution (if needed) -> Synthesis -> Fact Checking
        """
        trace = []
        self.api_key = os.getenv("GEMINI_API_KEY", self.api_key).strip()

        # 1. Query Intent Analysis & Routing Mode Selection
        needs_math = False
        math_expr = ""
        routing_mode = "deterministic_fallback_routing"

        if self.api_key and self.api_key != "your_gemini_api_key_here":
            try:
                prompt = (
                    f'Analyze this user query: "{query}"\n'
                    f"Does this query require arithmetic calculation? If yes, extract the math expression.\n"
                    f'Respond in JSON format: {{"needs_math": true/false, "math_expression": "expression or empty"}}'
                )
                raw_text = _generate_with_gemini(self.api_key, self.model_name, prompt)
                raw_json = re.search(r"\{.*\}", raw_text, re.DOTALL)
                if raw_json:
                    parsed = json.loads(raw_json.group(0))
                    needs_math = bool(parsed.get("needs_math", False))
                    math_expr = parsed.get("math_expression", "")
                    routing_mode = "llm_assisted_json_routing"
            except Exception as router_err:
                routing_mode = f"deterministic_fallback_after_router_error ({type(router_err).__name__})"

        if routing_mode.startswith("deterministic"):
            q_lower = query.lower()
            has_math_ops = bool(
                re.search(
                    r"(\d+\s*(?:[\+\-\*\/\^\%]|x|×|÷)\s*[\(\d]|\bsqrt\b|\bcalculate\b|\bmultiply\b|\bdivide\b)",
                    q_lower,
                )
            )
            if has_math_ops:
                needs_math = True
                math_expr = query

        trace.append({
            "phase": "coordinator_routing",
            "action": f"Task intent analyzed ({routing_mode})",
            "routing_mode": routing_mode,
            "needs_math": needs_math,
            "math_expression": math_expr if needs_math else None,
        })

        # 2. RAG Retrieval Agent (honors top_k)
        trace.append({
            "phase": "rag_agent",
            "action": f"Querying FAISS vector index (top_k={top_k}) for relevant document chunks",
            "retrieval_model": "all-MiniLM-L6-v2 (FAISS IndexFlatIP)",
        })
        rag_res = self.rag_agent.retrieve(query, top_k=top_k)
        context = rag_res["context"]
        citations = rag_res["citations"]

        # 3. Tool Agent (if arithmetic required)
        tool_output = None
        if needs_math:
            trace.append({
                "phase": "tool_agent",
                "action": "Dispatching ToolExecutionAgent for AST-based arithmetic calculation",
                "expression": math_expr,
            })
            tool_res = self.tool_agent.execute(math_expr or query)
            tool_output = tool_res.get("output", "")

        # 4. Draft Generation (Gemini or Local Grounded Synthesizer)
        draft, synthesis_mode, synthesis_notes = self._generate_draft(query, context, tool_output)
        trace.append({
            "phase": "llm_synthesis",
            "action": f"Draft response synthesized via {synthesis_mode}",
            "synthesis_mode": synthesis_mode,
            "notes": synthesis_notes,
        })

        # 5. Fact-Checking Agent (Lexical Grounding Evaluation)
        trace.append({
            "phase": "factcheck_agent",
            "action": "Verifying claim grounding via lexical word overlap heuristic",
            "method": "lexical_word_overlap_heuristic",
        })
        verification = self.factcheck_agent.verify_and_synthesize(
            query, context, draft, citations, tool_output=tool_output
        )

        return {
            "query": query,
            "final_answer": verification["final_answer"],
            "faithfulness_score": verification["faithfulness_score"],
            "lexical_grounding_score": verification.get("lexical_grounding_score", verification["faithfulness_score"]),
            "citations": citations,
            "tool_output": tool_output,
            "routing_mode": routing_mode,
            "synthesis_mode": synthesis_mode,
            "trace": trace,
        }

    def _generate_draft(self, query: str, context: str, tool_output: str = None) -> tuple:
        """Synthesizes draft response and returns (draft_text, synthesis_mode, diagnostic_notes)."""
        if self.api_key and self.api_key != "your_gemini_api_key_here":
            try:
                prompt = (
                    f"Context:\n{context}\n\n"
                    f"{f'Tool Calculation: {tool_output}' if tool_output else ''}\n\n"
                    f"Question: {query}\n"
                    f"Answer using strictly the context above. Cite page numbers in brackets [Page X]. "
                    f"If not found in context, output: 'I could not find the answer in the uploaded document.'"
                )
                text = _generate_with_gemini(self.api_key, self.model_name, prompt).strip()
                return text, f"gemini_api ({self.model_name})", "Successfully synthesized via Google Gemini Foundation Model"
            except Exception as e:
                notes = f"Gemini API invocation failed ({type(e).__name__}: {str(e)}). Falling back to local grounded synthesis."
                draft_text = self._local_grounded_synthesis(query, context, tool_output)
                return draft_text, "local_fallback_after_api_error", notes

        draft_text = self._local_grounded_synthesis(query, context, tool_output)
        return draft_text, "local_deterministic_grounded_synthesis", "Offline mode: synthesized from top retrieved FAISS chunks"

    def _local_grounded_synthesis(self, query: str, context: str, tool_output: str = None) -> str:
        """Deterministic fallback synthesis from retrieved context and tool output."""
        if not context.strip() and not tool_output:
            return "I could not find the answer in the uploaded document."

        stopwords = {"what", "is", "how", "the", "in", "and", "to", "of", "a", "an", "for", "why"}
        q_words = set(re.findall(r"\b\w+\b", query.lower())) - stopwords
        ctx_words = set(re.findall(r"\b\w+\b", context.lower()))
        if not q_words.intersection(ctx_words):
            if tool_output:
                return f"{tool_output}."
            return "I could not find the answer in the uploaded document."

        first_chunk = context.split("\n\n")[0]
        text_body = first_chunk.split("]: ")[-1] if "]: " in first_chunk else first_chunk
        draft_text = text_body.strip()
        if not draft_text.endswith("."):
            draft_text += "."
        if tool_output:
            draft_text += f" Additionally, {tool_output}."
        return draft_text
