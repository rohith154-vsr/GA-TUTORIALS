"""
Tutorial 10: Specialized Tool Agent (Calculation & Math)
"""
import ast
import operator
import re
from typing import Dict

_SAFE_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub,
    ast.Mult: operator.mul, ast.Div: operator.truediv,
    ast.Pow: operator.pow, ast.USub: operator.neg
}

def _eval_ast(node):
    if isinstance(node, ast.Constant):
        return node.value
    elif isinstance(node, ast.BinOp):
        return _SAFE_OPS[type(node.op)](_eval_ast(node.left), _eval_ast(node.right))
    elif isinstance(node, ast.UnaryOp):
        return _SAFE_OPS[type(node.op)](_eval_ast(node.operand))
    raise ValueError("Unsupported operation")

class ToolExecutionAgent:
    def execute(self, expression: str) -> Dict:
        try:
            clean = expression.strip().replace("x", "*").replace("÷", "/")
            # Extract expression starting with a digit and ending with a digit
            match = re.search(r'(\d+[\d\.\s\+\-\*\/\(\)\^]*\d+)', clean)
            if match:
                expr_str = match.group(1).strip()
                tree = ast.parse(expr_str, mode='eval')
                val = _eval_ast(tree.body)
                return {
                    "agent": "tool_execution_agent",
                    "status": "success",
                    "expression": expr_str,
                    "result": val,
                    "output": f"Calculated Result: {expr_str} = {val}"
                }
            return {"agent": "tool_execution_agent", "status": "error", "output": "No valid math expression found."}
        except Exception as e:
            return {"agent": "tool_execution_agent", "status": "error", "output": f"Calculation error: {e}"}
