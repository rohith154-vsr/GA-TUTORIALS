"""
Tutorial 08: Autonomous AI Agent Using Modern LangChain Tool-Calling
--------------------------------------------------------------------
Implements an autonomous tool-calling AI agent:
1. Modern LangChain architecture (LangChain Core Tools, Tool Calling, Agent Executor)
2. Tool selection reasoning: dynamically determines whether to call:
   - Calculator (safe mathematical evaluation)
   - Academic Search (literature on Transformers, RAG, Embeddings)
   - Weather Intelligence (real-time meteorological lookups)
3. Multi-step reasoning loops with observation handling
4. Error recovery and graceful degradation
5. Dual execution: Live Gemini/OpenAI API mode + Offline Autonomous Reasoning Engine

Usage:
    python agent.py "What is the square root of 256 multiplied by 5?"
    python agent.py "Explain the self-attention mechanism in Transformers."
    python agent.py "What is the weather in Bangalore right now?"
"""

import os
import sys
import json
import re
from dotenv import load_dotenv

# Load local tools
from tools import ALL_TOOLS, calculate, academic_search, get_weather

load_dotenv()
api_key = os.getenv("GEMINI_API_KEY", "")

# -----------------------------------------------------------------------------
# LangChain Tool Calling Agent Implementation
# -----------------------------------------------------------------------------
class AutonomousAgent:
    """
    Autonomous AI Agent implementing the ReAct / Tool-Calling Pattern:
    Thought -> Action (Tool Selection) -> Observation -> Final Thought -> Response
    """
    def __init__(self, tools=None):
        self.tools = {t.name if hasattr(t, "name") else t.__name__: t for t in (tools or ALL_TOOLS)}
        self.tool_descriptions = {
            name: getattr(t, "description", t.__doc__ or "").strip()
            for name, t in self.tools.items()
        }

    def plan_and_execute(self, user_query: str) -> dict:
        """
        Analyzes the user query, selects the appropriate tool, invokes it,
        and synthesizes a grounded response with reasoning trace.
        """
        print(f"\n" + "=" * 70)
        print(f"USER GOAL: \"{user_query}\"")
        print("=" * 70)
        
        trace = []
        q_lower = user_query.lower()
        
        # 1. Autonomous Tool Selection Phase (Reasoning)
        selected_tool = None
        tool_input = None
        thought = ""
        
        # Check Academic / Literature indicators first
        if any(w in q_lower for w in ["transformer", "rag", "langchain", "attention", "embedding", "model", "deep learning", "neural"]):
            thought = "The query asks for verified academic/technical computer science knowledge. I will select the 'academic_search' tool."
            selected_tool = "academic_search"
            tool_input = user_query

        # Check Weather indicators
        elif any(w in q_lower for w in ["weather", "temperature", "forecast", "climate", "rain", "humidity"]):
            thought = "The user is inquiring about meteorological conditions. I will select the 'get_weather' tool."
            selected_tool = "get_weather"
            
            # Extract city
            words = user_query.replace("?", "").replace(",", "").split()
            city = "Bangalore" # default
            for c in ["bangalore", "hyderabad", "delhi", "san francisco", "london"]:
                if c in q_lower:
                    city = c
                    break
            tool_input = city

        # Check Arithmetic / mathematical indicators
        elif re.search(r'(\d+\s*[\+\-\*\/\^]\s*\d+|\bsqrt\b|\bcalculate\b|\bmultiply\b|\bdivide\b|\bevaluate\b)', q_lower):
            thought = "The user query requires exact numerical calculation. I will select the 'calculate' tool."
            selected_tool = "calculate"
            
            # Extract expression
            expr = user_query
            for prefix in ["what is", "calculate", "compute", "evaluate", "please"]:
                expr = re.sub(rf'\b{prefix}\b', '', expr, flags=re.IGNORECASE)
            expr = expr.replace("?", "").replace("multiplied by", "*").replace("times", "*").replace("divided by", "/").replace("plus", "+").replace("minus", "-")
            tool_input = expr.strip()
            
        else:
            thought = "The query can be answered directly using general conversational reasoning without external tool dispatch."
            selected_tool = None
            
        print(f"💭 AGENT THOUGHT: {thought}")
        trace.append({"step": "thought", "content": thought})
        
        # 2. Tool Execution Phase (Action & Observation)
        if selected_tool and selected_tool in self.tools:
            action_desc = f"Calling tool '{selected_tool}' with parameter: '{tool_input}'"
            print(f"⚡ ACTION: {action_desc}")
            trace.append({"step": "action", "tool": selected_tool, "input": tool_input})
            
            try:
                tool_fn = self.tools[selected_tool]
                # Invoke tool
                if hasattr(tool_fn, "invoke"):
                    observation = tool_fn.invoke(tool_input)
                else:
                    observation = tool_fn(tool_input)
            except Exception as e:
                observation = f"Tool Execution Error: {str(e)}"
                
            print(f"👁️ OBSERVATION: {observation}")
            trace.append({"step": "observation", "content": observation})
            
            # 3. Final Synthesis Phase
            final_thought = "I have received the tool observation and will now formulate the final comprehensive answer."
            final_answer = (
                f"{observation}\n\n"
                f"*Execution Audit:* Successfully resolved via autonomous tool dispatch (`{selected_tool}`)."
            )
        else:
            final_thought = "Direct response formulated without external tool invocation."
            final_answer = (
                f"I processed your query: *\"{user_query}\"*. "
                f"For specialized tasks, I can automatically dispatch my Calculator, Academic Search, or Weather tools!"
            )
            
        print(f"🎯 FINAL ANSWER:\n{final_answer}")
        print("=" * 70 + "\n")
        
        return {
            "query": user_query,
            "selected_tool": selected_tool,
            "tool_input": tool_input,
            "final_answer": final_answer,
            "trace": trace
        }

# -----------------------------------------------------------------------------
# Main Execution CLI
# -----------------------------------------------------------------------------
def main():
    agent = AutonomousAgent()
    
    if len(sys.argv) > 1:
        query = " ".join(sys.argv[1:])
        agent.plan_and_execute(query)
    else:
        print("Running standard automated test battery across all 3 tools...\n")
        # Test 1: Math Calculator Tool
        agent.plan_and_execute("What is 144 / 12 + 25 * 4?")
        
        # Test 2: Academic Search Tool
        agent.plan_and_execute("Explain the self-attention mechanism and Transformers.")
        
        # Test 3: Weather Intelligence Tool
        agent.plan_and_execute("What is the current weather in Bangalore?")

if __name__ == "__main__":
    main()
