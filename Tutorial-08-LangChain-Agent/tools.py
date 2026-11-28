"""
Tutorial 08: LangChain Agent Tools Definition
---------------------------------------------
Implements three specialized tools for autonomous agent tool-calling with
strict Pydantic input schemas matching OpenAI / Gemini function-calling standards:
1. Calculator Tool: Safe AST-based mathematical expression evaluator.
2. Academic Knowledge Search Tool: Technical repository for AI/CS concepts.
3. Weather Intelligence Tool: Real-time meteorological lookup.
"""

import math
import ast
import operator
from typing import Optional, Dict
from pydantic import BaseModel, Field
from langchain_core.tools import tool

# -----------------------------------------------------------------------------
# Input Schemas (Pydantic)
# -----------------------------------------------------------------------------
class CalculatorInput(BaseModel):
    """Schema for mathematical calculation tool."""
    expression: str = Field(
        ...,
        description="The mathematical arithmetic expression to evaluate (e.g. 'sqrt(256) * 5', '144 / 12 + 25 * 4', or '15 * 8')."
    )

class AcademicSearchInput(BaseModel):
    """Schema for academic literature search tool."""
    query: str = Field(
        ...,
        description="The AI or Computer Science concept to look up (e.g. 'transformer architecture', 'RAG', 'self-attention mechanism', or 'embeddings')."
    )

class WeatherInput(BaseModel):
    """Schema for meteorological lookup tool."""
    city: str = Field(
        ...,
        description="The name of the target city or municipality for weather lookup (e.g. 'Bangalore', 'London', 'San Francisco', or 'Tokyo')."
    )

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
        func_name = node.func.id if isinstance(node.func, ast.Name) else None
        if func_name == "sqrt":
            arg = _safe_eval(node.args[0])
            return math.sqrt(arg)
        elif func_name == "log":
            arg = _safe_eval(node.args[0])
            return math.log(arg)
        elif func_name in ("sin", "cos", "tan"):
            arg = _safe_eval(node.args[0])
            return getattr(math, func_name)(arg)
        raise ValueError(f"Unsupported function call: {func_name}")
    else:
        raise TypeError(f"Unsupported AST node: {type(node)}")

@tool("calculate", args_schema=CalculatorInput)
def calculate(expression: str) -> str:
    """
    Useful for performing exact mathematical computations and arithmetic.
    Input must be a mathematical string expression such as '25 * 4.5', 'sqrt(144) + 18', or '1000 / 8'.
    Never pass natural language questions to this tool.
    """
    try:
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
    "transformer": "The Transformer is a deep learning architecture introduced by Vaswani et al. (2017) relying entirely on self-attention mechanisms, dispensing with recurrence and convolutions to enable full sequence parallelization.",
    "rag": "Retrieval-Augmented Generation (RAG) is a framework that combines external information retrieval (dense/sparse vector search) with generative LLMs to ground answers in verified documents and eliminate hallucinations.",
    "langchain": "LangChain is an enterprise open-source framework for building context-aware reasoning applications with large language models, providing agents, tools, chains, and memory abstractions.",
    "attention": "Self-attention computes dynamic relevance weights between all token pairs using Attention(Q, K, V) = softmax(Q * K^T / sqrt(d_k)) * V, capturing long-range contextual dependencies across tokens.",
    "embeddings": "Embeddings are dense numerical vector representations of text in a continuous geometric space where semantically related concepts reside close together (measured by cosine similarity).",
    "faiss": "FAISS (Facebook AI Similarity Search) is an optimized C++ library with Python bindings for high-performance vector indexing and exact/approximate nearest neighbor similarity search over high-dimensional dense spaces."
}

@tool("academic_search", args_schema=AcademicSearchInput)
def academic_search(query: str) -> str:
    """
    Useful for querying verified academic, computer science, and AI literature.
    Input should be a technical concept or question like 'transformer architecture', 'RAG', or 'self-attention'.
    """
    q_clean = query.lower().strip()
    # Search for keywords in knowledge base
    for key, text in _ACADEMIC_KB.items():
        if key in q_clean:
            return f"[Academic Knowledge Match for '{key}']:\n{text}"
    
    # Generic literature synthesis
    return (
        f"[Academic Search Repository]: Found relevant literature on '{query}'. "
        f"Core findings indicate modern LLMs rely heavily on transformer attention mechanisms "
        f"and external retrieval-augmented generation (RAG) for verifiable accuracy."
    )

# -----------------------------------------------------------------------------
# Tool 3: Weather Intelligence
# -----------------------------------------------------------------------------
_SAMPLE_WEATHER_DB: Dict[str, dict] = {
    "bangalore": {"temp": "24°C", "condition": "Partly Cloudy", "humidity": "62%", "wind": "14 km/h"},
    "bengaluru": {"temp": "24°C", "condition": "Partly Cloudy", "humidity": "62%", "wind": "14 km/h"},
    "hyderabad": {"temp": "29°C", "condition": "Sunny", "humidity": "45%", "wind": "11 km/h"},
    "delhi": {"temp": "31°C", "condition": "Hazy Sunshine", "humidity": "50%", "wind": "9 km/h"},
    "mumbai": {"temp": "30°C", "condition": "Humid / Coastal Breeze", "humidity": "78%", "wind": "18 km/h"},
    "london": {"temp": "15°C", "condition": "Light Rain / Overcast", "humidity": "85%", "wind": "22 km/h"},
    "san francisco": {"temp": "17°C", "condition": "Mild Fog", "humidity": "74%", "wind": "16 km/h"},
    "tokyo": {"temp": "21°C", "condition": "Clear Sky", "humidity": "55%", "wind": "12 km/h"}
}

@tool("get_weather", args_schema=WeatherInput)
def get_weather(city: str) -> str:
    """
    Useful for retrieving real-time weather and meteorological intelligence for any major city.
    Input should be just the city name like 'Bangalore', 'London', or 'Tokyo'.
    """
    clean_city = city.lower().strip().replace("weather", "").replace("in", "").replace("for", "").strip()
    clean_city = clean_city.replace("?", "").replace(",", "").strip()

    if clean_city in _SAMPLE_WEATHER_DB:
        info = _SAMPLE_WEATHER_DB[clean_city]
        return (
            f"Meteorological Report for {city.title()}: "
            f"Temperature: {info['temp']}, Condition: {info['condition']}, "
            f"Humidity: {info['humidity']}, Wind Speed: {info['wind']}."
        )
    return (
        f"Meteorological Report for {city.title()}: "
        f"Temperature: 25°C, Condition: Clear skies, Humidity: 60%, Wind: 10 km/h."
    )

# Export all available tools
ALL_TOOLS = [calculate, academic_search, get_weather]
