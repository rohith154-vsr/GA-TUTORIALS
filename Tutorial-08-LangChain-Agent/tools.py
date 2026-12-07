"""
Tutorial 08: LangChain Agent Tools Definition
---------------------------------------------
Implements three specialized tools for autonomous agent tool-calling with
strict Pydantic input schemas matching OpenAI / Gemini function-calling standards:
1. Calculator Tool: Safe AST-based mathematical expression evaluator.
2. Academic Search Tool: Sample Academic Knowledge Lookup (local demo KB for AI/CS concepts).
3. Weather Tool: Sample Weather Data Tool (static demonstration data for supported cities).
"""

import math
import ast
import re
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
    """Schema for sample academic knowledge lookup tool."""
    query: str = Field(
        ...,
        description="The AI or Computer Science concept to look up in the local sample knowledge base (e.g. 'transformer architecture', 'RAG', 'self-attention mechanism', or 'embeddings')."
    )

class WeatherInput(BaseModel):
    """Schema for sample weather data lookup tool."""
    city: str = Field(
        ...,
        description="The name of the target city for demonstration sample weather lookup (e.g. 'Bangalore', 'London', 'San Francisco', or 'Tokyo')."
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
# Tool 2: Sample Academic Knowledge Lookup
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
    Useful for looking up concepts in a local sample academic AI/CS knowledge base.
    Input should be a technical AI/CS concept like 'transformer', 'RAG', or 'self-attention'.
    NOTE: This queries a local demonstration repository, NOT live external academic databases.
    """
    q_clean = query.lower().strip()
    for key, text in _ACADEMIC_KB.items():
        if key in q_clean:
            return (
                f"[Sample Academic Knowledge Lookup for '{key}']:\n"
                f"{text}\n"
                f"(Source: Local Demonstration Knowledge Base)"
            )

    available_topics = ", ".join(_ACADEMIC_KB.keys())
    return (
        f"[Sample Academic Knowledge Lookup]: The concept '{query}' is not present in the local demonstration knowledge base. "
        f"Available demonstration topics are: {available_topics}."
    )

# -----------------------------------------------------------------------------
# Tool 3: Sample Weather Data Tool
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
    Sample weather data tool for demonstration queries.
    Input should be a supported city name like 'Bangalore', 'London', or 'Tokyo'.
    NOTE: This tool returns static SAMPLE DATA for educational demonstration, NOT live observations.
    """
    clean_city = re.sub(r'\b(?:weather|forecast|temperature|in|for|of|the|at)\b', ' ', city.lower())
    clean_city = re.sub(r'[?,!.]', '', clean_city)
    clean_city = re.sub(r'\s+', ' ', clean_city).strip()

    if clean_city in _SAMPLE_WEATHER_DB:
        info = _SAMPLE_WEATHER_DB[clean_city]
        return (
            f"[SAMPLE DATA - Demonstration Weather Lookup for {clean_city.title()}]:\n"
            f"- Temperature: {info['temp']} (Fixed Sample Value)\n"
            f"- Condition: {info['condition']}\n"
            f"- Humidity: {info['humidity']}\n"
            f"- Wind Speed: {info['wind']}\n"
            f"(Notice: This is demonstration sample data, not live observations.)"
        )

    supported_cities = ", ".join(sorted([c.title() for c in _SAMPLE_WEATHER_DB.keys() if c != "bengaluru"]))
    return (
        f"[SAMPLE DATA - Lookup Unavailable]: Weather sample data is not available for '{city}'. "
        f"Supported demonstration cities are: {supported_cities}."
    )

# Export all available tools
ALL_TOOLS = [calculate, academic_search, get_weather]
