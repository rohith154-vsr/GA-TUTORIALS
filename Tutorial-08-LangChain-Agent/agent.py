"""
Tutorial 08: Autonomous AI Agent Using Modern LangChain Tool-Calling
--------------------------------------------------------------------
Implements an autonomous tool-calling AI agent:
1. Modern LangChain tool-calling workflow with ChatGoogleGenerativeAI (bind_tools, ToolMessage).
2. Autonomous LLM tool selection: Foundation model autonomously inspects tool schemas
   and decides whether to dispatch:
   - Calculator Tool (safe AST math execution)
   - Academic Search Tool (Sample Academic Knowledge Lookup: local CS concepts on Transformers, Attention, RAG)
   - Weather Tool (Sample Weather Data Tool: static demonstration weather data)
3. Multi-turn reasoning loops with observation feedback:
   User Message -> LLM Tool Call -> Tool Execution -> ToolMessage -> LLM Final Synthesis
4. Transparent execution trace recording thoughts, tool decisions, and observations.
5. Robust error handling and graceful degradation.
6. Clearly identified deterministic fallback mode when GEMINI_API_KEY is not configured.

Usage:
    python agent.py "What is the square root of 256 multiplied by 5?"
    python agent.py "Explain the self-attention mechanism in Transformers."
    python agent.py "What is the demonstration sample weather for Bangalore?"
"""

import os
import sys
import re
from typing import Dict, List, Any, Optional
from dotenv import load_dotenv

# LangChain Core & Tools
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage, AIMessage
from tools import ALL_TOOLS, calculate, academic_search, get_weather

load_dotenv()

SYSTEM_PROMPT = """You are an intelligent academic demonstration research assistant.
You have access to the following specialized tools:
1. calculate: Useful for evaluating exact mathematical and arithmetic expressions safely using Python AST.
2. academic_search: Useful for looking up concepts in a local sample academic AI/CS knowledge base (topics: Transformers, RAG, Attention, LangChain, Embeddings, FAISS).
3. get_weather: Useful for retrieving demonstration sample weather data for supported cities (returns static sample values, not live observations).

Instructions:
- When a user asks a question requiring calculations, sample academic concepts, or sample weather data, invoke the appropriate tool with structured arguments.
- When you receive the tool's observation output, synthesize a concise, accurate, and helpful final response explaining the result.
- Clearly identify sample demonstration data where applicable.
- If a query does not require any tool, answer directly using your conversational reasoning.
"""

def _extract_text_content(content: Any) -> str:
    """Normalize LangChain AIMessage.content across string and structured content-block lists."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
            else:
                parts.append(str(item))
        return "\n".join(parts).strip()
    return str(content).strip()


class AutonomousAgent:
    """
    Modern LangChain Tool-Calling Agent.
    Operates in live LLM tool-calling mode when GEMINI_API_KEY is available,
    or transparent deterministic heuristic fallback mode when offline.
    """
    def __init__(self, tools: Optional[List[Any]] = None):
        self.tools_list = tools or ALL_TOOLS
        self.tool_map = {t.name: t for t in self.tools_list}
        self.api_key = os.getenv("GEMINI_API_KEY", "").strip()
        self.model_name = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
        self.llm = None
        self.llm_with_tools = None

        self._initialize_llm()

    def _initialize_llm(self):
        """Initializes ChatGoogleGenerativeAI with bound tools if API key is present."""
        if self.api_key and self.api_key != "your_gemini_api_key_here":
            try:
                from langchain_google_genai import ChatGoogleGenerativeAI
                self.llm = ChatGoogleGenerativeAI(
                    model=self.model_name,
                    google_api_key=self.api_key,
                    temperature=0.0
                )
                self.llm_with_tools = self.llm.bind_tools(self.tools_list)
            except Exception as e:
                print(f"[Agent Warning] Failed to initialize live LLM: {e}")
                self.llm = None
                self.llm_with_tools = None

    def plan_and_execute(self, user_query: str) -> dict:
        """
        Processes user query through autonomous LLM tool selection or deterministic fallback.
        Returns execution dictionary containing final answer, execution trace, and metadata.
        """
        print(f"\n" + "=" * 75)
        print(f"USER GOAL: \"{user_query}\"")
        print("=" * 75)

        # Mode A: Live Autonomous LLM Tool-Calling Mode
        if self.llm_with_tools is not None:
            return self._execute_live_llm(user_query)

        # Mode B: Explicitly Identified Deterministic Heuristic Fallback Mode
        return self._execute_deterministic_fallback(user_query)

    def _execute_live_llm(self, user_query: str, max_iterations: int = 5) -> dict:
        """Executes genuine LLM-driven tool calling with a bounded multi-step loop."""
        print("[MODE: AUTONOMOUS LLM TOOL-CALLING]")
        print(f"Foundation Model: {self.model_name} (LangChain bind_tools)")

        trace = []
        messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=user_query)
        ]

        trace.append({
            "step": 1,
            "phase": "intent_analysis",
            "action": f"User query submitted to {self.model_name} with {len(self.tools_list)} bound tool schemas."
        })

        selected_tools: List[str] = []
        selected_args: List[Any] = []

        try:
            final_answer = ""
            for iteration in range(1, max_iterations + 1):
                ai_msg = self.llm_with_tools.invoke(messages)
                messages.append(ai_msg)

                tool_calls = getattr(ai_msg, "tool_calls", None) or []
                if not tool_calls:
                    final_answer = _extract_text_content(ai_msg.content)
                    phase_name = "final_synthesis" if selected_tools else "direct_answer"
                    action_msg = (
                        "Synthesized final grounded response incorporating tool observations."
                        if selected_tools
                        else "Model determined question can be answered directly without tool invocation."
                    )
                    print(f"\n💬 [LLM {'FINAL SYNTHESIS' if selected_tools else 'DIRECT ANSWER'}]:\n{final_answer}\n")
                    trace.append({
                        "step": len(trace) + 1,
                        "phase": phase_name,
                        "iteration": iteration,
                        "action": action_msg,
                    })
                    break

                for call in tool_calls:
                    tool_name = call["name"]
                    tool_args = call["args"]
                    call_id = call.get("id", f"call_{iteration}_{tool_name}")
                    selected_tools.append(tool_name)
                    selected_args.append(tool_args)

                    print(f"\n🤖 [LLM DECISION (Step {iteration})]: Autonomously selected tool '{tool_name}' with args {tool_args}")
                    trace.append({
                        "step": len(trace) + 1,
                        "phase": "tool_selection",
                        "iteration": iteration,
                        "tool": tool_name,
                        "arguments": tool_args,
                        "action": f"Model invoked '{tool_name}' with {tool_args}"
                    })

                    if tool_name in self.tool_map:
                        try:
                            tool_result = self.tool_map[tool_name].invoke(tool_args)
                        except Exception as tool_err:
                            tool_result = f"Tool Execution Error: {str(tool_err)}"
                    else:
                        tool_result = f"Error: Tool '{tool_name}' not registered."

                    print(f"⚙️  [TOOL OBSERVATION]: {tool_result}")
                    trace.append({
                        "step": len(trace) + 1,
                        "phase": "tool_observation",
                        "iteration": iteration,
                        "tool": tool_name,
                        "observation": tool_result
                    })

                    messages.append(ToolMessage(content=str(tool_result), tool_call_id=call_id))
            else:
                # Bounded fallback synthesis if max_iterations reached without final text answer
                summary_msg = self.llm.invoke(messages)
                final_answer = _extract_text_content(summary_msg.content)
                trace.append({
                    "step": len(trace) + 1,
                    "phase": "max_iterations_synthesis",
                    "action": f"Reached max_iterations={max_iterations}; synthesized final answer."
                })

            return {
                "mode": "autonomous_llm_tool_calling",
                "query": user_query,
                "tool_used": selected_tools if selected_tools else None,
                "tool_arguments": selected_args if selected_args else None,
                "final_answer": final_answer,
                "trace": trace
            }

        except Exception as e:
            print(f"[Error in LLM execution]: {e}. Falling back to deterministic dispatcher.")
            return self._execute_deterministic_fallback(user_query)

    def _execute_deterministic_fallback(self, user_query: str) -> dict:
        """
        Explicitly identified deterministic heuristic fallback mode.
        Used when GEMINI_API_KEY is not configured in environment.
        Clearly designated as pattern-matching rather than autonomous LLM reasoning.
        """
        print("[MODE: DETERMINISTIC HEURISTIC FALLBACK]")
        print("NOTE: GEMINI_API_KEY not configured. Running deterministic dispatcher.")
        print("(This mode is a verified offline fallback, NOT autonomous LLM reasoning.)")

        trace = []
        q_lower = user_query.lower()
        selected_tool = None
        tool_input = None
        heuristic_reason = ""

        # 1. Academic search keyword check
        if any(w in q_lower for w in ["transformer", "rag", "langchain", "attention", "embedding", "faiss"]):
            heuristic_reason = "Pattern matched academic/AI technical terminology."
            selected_tool = "academic_search"
            # Extract concept
            matched = "transformer"
            for k in ["self-attention", "attention", "transformer", "rag", "langchain", "embedding", "faiss"]:
                if k in q_lower:
                    matched = k
                    break
            tool_input = {"query": matched}

        # 2. Weather check
        elif any(w in q_lower for w in ["weather", "temperature", "forecast", "climate", "rain"]):
            heuristic_reason = "Pattern matched weather lookup terms (sample demonstration data)."
            selected_tool = "get_weather"
            city = ""
            for c in ["bangalore", "bengaluru", "hyderabad", "delhi", "mumbai", "london", "san francisco", "tokyo"]:
                if re.search(rf'\b{re.escape(c)}\b', q_lower):
                    city = c
                    break
            if not city:
                matches = re.findall(r'\b(?:in|for|at)\s+([a-zA-Z][a-zA-Z\s]{1,30}?)(?:\?|\.|$)', user_query, re.IGNORECASE)
                city = matches[-1].strip() if matches else user_query.strip()
            tool_input = {"city": city}

        # 3. Arithmetic calculation check
        elif re.search(r'(\d+\s*[\+\-\*\/\^]\s*\d+|\bsqrt\b|\bcalculate\b|\bmultiply\b|\bdivide\b|\bevaluate\b)', q_lower):
            heuristic_reason = "Pattern matched arithmetic operators / math keywords."
            selected_tool = "calculate"
            # Clean arithmetic expression
            expr = user_query
            for prefix in ["what is", "calculate", "compute", "evaluate", "please"]:
                expr = re.sub(rf'\b{prefix}\b', '', expr, flags=re.IGNORECASE)
            expr = expr.replace("?", "").replace("multiplied by", "*").replace("times", "*").replace("divided by", "/").replace("plus", "+").replace("minus", "-")
            tool_input = {"expression": expr.strip()}

        trace.append({
            "step": 1,
            "phase": "heuristic_classification",
            "reason": heuristic_reason,
            "selected_tool": selected_tool,
            "tool_input": tool_input
        })

        if selected_tool and selected_tool in self.tool_map:
            print(f"\n⚙️  [FALLBACK DISPATCH]: Invoking tool '{selected_tool}' with {tool_input}")
            tool_output = self.tool_map[selected_tool].invoke(tool_input)
            print(f"📊 [TOOL OBSERVATION]: {tool_output}")
            trace.append({
                "step": 2,
                "phase": "tool_observation",
                "tool": selected_tool,
                "output": tool_output
            })
            final_answer = f"According to the {selected_tool} tool observation:\n{tool_output}"
        else:
            final_answer = "This query does not match any specialized tool pattern and can be answered conversationally."

        print(f"\n💬 [FINAL OUTPUT]:\n{final_answer}\n")
        return {
            "mode": "deterministic_heuristic_fallback",
            "query": user_query,
            "tool_used": selected_tool,
            "tool_arguments": tool_input,
            "final_answer": final_answer,
            "trace": trace
        }

# -----------------------------------------------------------------------------
# Command Line Interface
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    test_queries = [
        "What is the square root of 256 multiplied by 5?",
        "Explain the self-attention mechanism in Transformers.",
        "What is the demonstration sample weather for Bangalore?"
    ]
    query = sys.argv[1] if len(sys.argv) > 1 else test_queries[0]

    agent = AutonomousAgent()
    agent.plan_and_execute(query)
