"""
Tutorial 10: Specialized Tool Agent (Safe AST Calculation & Math)
"""
import ast
import operator
import re
from typing import Dict

_SAFE_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
    ast.Mod: operator.mod,
}


def _eval_ast(node):
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return node.value
        raise ValueError(f"Unsupported constant type: {type(node.value).__name__}")
    elif isinstance(node, ast.BinOp):
        op_type = type(node.op)
        if op_type not in _SAFE_OPS:
            raise ValueError(f"Unsupported binary operator: {op_type.__name__}")
        return _SAFE_OPS[op_type](_eval_ast(node.left), _eval_ast(node.right))
    elif isinstance(node, ast.UnaryOp):
        op_type = type(node.op)
        if op_type not in _SAFE_OPS:
            raise ValueError(f"Unsupported unary operator: {op_type.__name__}")
        return _SAFE_OPS[op_type](_eval_ast(node.operand))
    raise ValueError(f"Unsupported expression node: {type(node).__name__}")


def extract_math_expression(text: str) -> str:
    """
    Extract an arithmetic expression (supporting parentheses, exponents, unary signs,
    and numeric 'x' multiplication) from natural language without corrupting English words.
    """
    normalized = text.strip()
    normalized = re.sub(r"(?<=\d)\s*[x×]\s*(?=\d|\()", " * ", normalized, flags=re.IGNORECASE)
    normalized = normalized.replace("÷", "/").replace("^", "**")

    # Find candidate spans consisting of digits, operators, decimals, parentheses, and spaces
    candidates = re.findall(r"[\-\+\(\d][\d\.\s\+\-\*\/\%\(\)]*[\d\)]", normalized)
    # Prefer the longest candidate that actually contains an operator or multiple tokens
    valid_candidates = [
        c.strip() for c in candidates if re.search(r"[\+\-\*\/\%]", c) and re.search(r"\d", c)
    ]
    if valid_candidates:
        return max(valid_candidates, key=len)

    # Fallback: single standalone number
    single = re.search(r"-?\d+(?:\.\d+)?", normalized)
    return single.group(0) if single else ""


class ToolExecutionAgent:
    def execute(self, expression: str) -> Dict:
        try:
            expr_str = extract_math_expression(expression)
            if not expr_str:
                return {
                    "agent": "tool_execution_agent",
                    "status": "error",
                    "output": "No valid math expression found.",
                }
            tree = ast.parse(expr_str, mode="eval")
            val = _eval_ast(tree.body)
            return {
                "agent": "tool_execution_agent",
                "status": "success",
                "expression": expr_str,
                "result": val,
                "output": f"Calculated Result: {expr_str} = {val}",
            }
        except Exception as e:
            return {
                "agent": "tool_execution_agent",
                "status": "error",
                "output": f"Calculation error: {e}",
            }
