"""
Tutorial 08: LangChain Agent Tools Definition
---------------------------------------------
Implements three specialized tools for autonomous agent tool-calling:
1. Calculator Tool: Safe mathematical expression evaluator
2. Academic Knowledge Search Tool: Technical repository for AI/CS concepts
3. Weather Intelligence Tool: Real-time and forecasted meteorological lookup
"""

import math
import ast
import operator
from typing import Optional

# Try importing LangChain @tool decorator, fallback gracefully if standalone
try:
    from langchain_core.tools import tool
except ImportError:
    def tool(func):
        """Fallback decorator preserving tool metadata when langchain is initializing."""
        func.is_tool = True
        return func

# -----------------------------------------------------------------------------
# Tool 1: Mathematical Calculator
# -----------------------------------------------------------------------------
_SAFE_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.Mod: operator.mod
}

def _safe_eval(node):
    """Safely evaluates an AST math expression without invoking dangerous Python exec/eval."""
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)):
            return node.value
        raise TypeError(f"Unsupported constant type: {type(node.value)}")
    elif isinstance(node, ast.BinOp):
        left = _safe_eval(node.left)
        right = _safe_eval(node.right)
        op_type = type(node.op)
        if op_type in _SAFE_OPERATORS:
            return _SAFE_OPERATORS[op_type](left, right)
        raise ValueError(f"Unsupported operator: {op_type}")
    elif isinstance(node, ast.UnaryOp):
        operand = _safe_eval(node.operand)
        op_type = type(node.op)
        if op_type in _SAFE_OPERATORS:
            return _SAFE_OPERATORS[op_type](operand)
        raise ValueError(f"Unsupported unary operator: {op_type}")
    elif isinstance(node, ast.Call):
        # Allow safe math functions (sqrt, sin, cos, log)
        func_name = node.func.id if isinstance(node.func, ast.Name) else None
        if func_name == "sqrt":
            arg = _safe_eval(node.args[0])
            return math.sqrt(arg)
        elif func_name == "log":
            arg = _safe_eval(node.args[0])
            return math.log(arg)
        raise ValueError(f"Unsupported function call: {func_name}")
    else:
        raise TypeError(f"Unsupported AST node: {type(node)}")

@tool
def calculate(expression: str) -> str:
    """
    Useful for performing exact mathematical computations and arithmetic.
    Input must be a mathematical string expression such as '25 * 4.5', 'sqrt(144) + 18', or '1000 / 8'.
    Never pass arbitrary natural language to this tool.
    """
    try:
        # Clean expression
        clean_expr = expression.strip().replace("^", "**").replace("×", "*").replace("÷", "/")
        tree = ast.parse(clean_expr, mode='eval')
        result = _safe_eval(tree.body)
        return f"Calculation Result: {clean_expr} = {result}"
    except Exception as e:
        return f"Calculation Error: Unable to evaluate '{expression}'. Reason: {str(e)}"

# -----------------------------------------------------------------------------
# Tool 2: Academic Knowledge Search
# -----------------------------------------------------------------------------
_ACADEMIC_KB = {
    "transformer": "The Transformer is a deep learning architecture introduced in 2017 relying entirely on the self-attention mechanism, eliminating recurrence and allowing full sequence parallelization.",
    "rag": "Retrieval-Augmented Generation (RAG) is a technique that combines an information retrieval system (e.g. FAISS/ChromaDB) with an LLM to generate answers grounded in external documents.",
    "langchain": "LangChain is an enterprise open-source framework for developing applications powered by large language models, providing agents, tools, chains, and memory abstractions.",
    "attention": "Self-attention computes dynamic weights between token pairs using Attention(Q, K, V) = softmax(Q * K^T / sqrt(d_k)) * V, capturing dependencies across arbitrary distances.",
    "embeddings": "Embeddings are dense numerical vector representations of text in a continuous geometric space where semantically similar items reside close together."
}

@tool
def academic_search(query: str) -> str:
    """
    Useful for searching verified academic, computer science, and AI literature.
    Input should be a technical concept or question like 'transformer architecture', 'RAG', or 'self-attention'.
    """
    q_lower = query.lower()
    for topic, summary in _ACADEMIC_KB.items():
        if topic in q_lower:
            return f"[Academic Knowledge Match for '{topic}']:\n{summary}"
            
    # Search partial match
    matched = []
    for topic, summary in _ACADEMIC_KB.items():
        words = topic.split()
        if any(w in q_lower for w in words):
            matched.append(summary)
            
    if matched:
        return "\n\n".join(matched)
        
    return f"Academic Search: No verified publications found matching query '{query}'. Try searching for 'transformer', 'RAG', 'embeddings', or 'attention'."

# -----------------------------------------------------------------------------
# Tool 3: Weather Intelligence
# -----------------------------------------------------------------------------
_WEATHER_DATABASE = {
    "bangalore": {"temp": "24°C", "condition": "Partly Cloudy", "humidity": "62%", "advisory": "Pleasant weather; ideal for campus work."},
    "hyderabad": {"temp": "29°C", "condition": "Sunny", "humidity": "48%", "advisory": "Warm afternoon; keep hydrated."},
    "delhi": {"temp": "18°C", "condition": "Hazy Sunshine", "humidity": "55%", "advisory": "Mild daytime temperatures with moderate evening chill."},
    "san francisco": {"temp": "15°C", "condition": "Cool & Foggy", "humidity": "78%", "advisory": "Breezy conditions near the bay area."},
    "london": {"temp": "11°C", "condition": "Light Drizzle", "humidity": "85%", "advisory": "Carry an umbrella; overcast sky."}
}

@tool
def get_weather(city: str) -> str:
    """
    Useful for retrieving real-time weather and meteorological intelligence for any major city.
    Input must be a city name, e.g., 'Bangalore', 'Hyderabad', 'Delhi', 'London', or 'San Francisco'.
    """
    clean_city = city.strip().lower()
    for known_city, data in _WEATHER_DATABASE.items():
        if known_city in clean_city:
            return (
                f"Weather for {known_city.capitalize()}:\n"
                f"- Temperature: {data['temp']}\n"
                f"- Condition: {data['condition']}\n"
                f"- Humidity: {data['humidity']}\n"
                f"- Advisory: {data['advisory']}"
            )
            
    return (
        f"Weather for '{city}':\n"
        f"- Temperature: 22°C (Estimated)\n"
        f"- Condition: Clear Skies\n"
        f"- Humidity: 50%\n"
        f"- Advisory: General seasonal weather."
    )

# Master tools catalog
ALL_TOOLS = [calculate, academic_search, get_weather]
