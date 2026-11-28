"""
Tutorial 10: Master Coordinator Agent (Orchestration Engine)
"""
import os
import re
from typing import Dict, List
from .rag_agent import RAGRetrievalAgent
from .tool_agent import ToolExecutionAgent
from .factcheck_agent import FactCheckAgent

class CoordinatorAgent:
    def __init__(self, indexer):
        self.rag_agent = RAGRetrievalAgent(indexer)
        self.tool_agent = ToolExecutionAgent()
        self.factcheck_agent = FactCheckAgent()
        self.api_key = os.getenv("GEMINI_API_KEY", "")
        self.model_name = os.getenv("GEMINI_MODEL", "gemini-1.5-flash")

    def run_workflow(self, query: str) -> Dict:
        """
        Orchestrates full user workflow:
        Query Analysis -> RAG Retrieval -> Tool Execution (if needed) -> Fact Checking & Synthesis
        """
        trace = []
        
        # 1. Query Intent Analysis
        trace.append({"phase": "coordinator", "action": "Analyzing user intent and routing task graph"})
        q_lower = query.lower()
        needs_math = bool(re.search(r'(\d+\s*[\+\-\*\/\^]\s*\d+|\bcalculate\b|\bmultiply\b)', q_lower))
        
        # 2. RAG Retrieval Agent
        trace.append({"phase": "rag_agent", "action": "Querying FAISS vector index for top relevant document chunks"})
        rag_res = self.rag_agent.retrieve(query, top_k=3)
        context = rag_res["context"]
        citations = rag_res["citations"]
        
        # 3. Tool Agent (if required)
        tool_output = None
        if needs_math:
            trace.append({"phase": "tool_agent", "action": "Dispatching ToolExecutionAgent for exact arithmetic calculation"})
            tool_res = self.tool_agent.execute(query)
            tool_output = tool_res.get("output", "")
            
        # 4. Draft Generation (Gemini or Local Grounded Synthesizer)
        trace.append({"phase": "llm_synthesis", "action": "Synthesizing draft response from retrieved context"})
        draft = self._generate_draft(query, context, tool_output)
        
        # 5. Fact-Checking Agent
        trace.append({"phase": "factcheck_agent", "action": "Verifying claim groundedness and computing faithfulness score"})
        verification = self.factcheck_agent.verify_and_synthesize(query, context, draft, citations)
        
        return {
            "query": query,
            "final_answer": verification["final_answer"],
            "faithfulness_score": verification["faithfulness_score"],
            "citations": citations,
            "tool_output": tool_output,
            "trace": trace
        }

    def _generate_draft(self, query: str, context: str, tool_output: str = None) -> str:
        # Check if live Gemini API is configured
        if self.api_key and self.api_key != "your_gemini_api_key_here":
            try:
                import google.generativeai as genai
                genai.configure(api_key=self.api_key)
                client = genai.GenerativeModel(self.model_name)
                prompt = (
                    f"Context:\n{context}\n\n"
                    f"{f'Tool Calculation: {tool_output}' if tool_output else ''}\n\n"
                    f"Question: {query}\n"
                    f"Answer using strictly the context above. Cite page numbers. If not found, say 'I could not find the answer in the uploaded document.'"
                )
                resp = client.generate_content(prompt)
                return resp.text.strip()
            except Exception:
                pass
                
        # Local deterministic synthesis
        if not context.strip():
            return "I could not find the answer in the uploaded document."
            
        q_words = set(re.findall(r'\b\w+\b', query.lower())) - {"what", "is", "how", "the", "in", "and", "to", "of"}
        ctx_words = set(re.findall(r'\b\w+\b', context.lower()))
        if not q_words.intersection(ctx_words) and not tool_output:
            return "I could not find the answer in the uploaded document."
            
        first_chunk = context.split("\n\n")[0]
        # Clean text
        text_body = first_chunk.split("]: ")[-1] if "]: " in first_chunk else first_chunk
        draft_text = text_body[:220].strip() + "."
        if tool_output:
            draft_text += f" Additionally, {tool_output}."
        return draft_text
