"""Exact arithmetic for the model, without evaluating Python code."""

import ast
import math
import operator
import re
from collections.abc import Callable
from typing import Any

from finqa_rag.tools.base import ToolResult

_BINARY: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
}
_FUNCTIONS: dict[str, Callable[[list[float]], float]] = {
    "min": min,
    "max": max,
    "sum": math.fsum,
}
_MAX_LENGTH = 300


class CalculationError(ValueError):
    """The expression is not plain arithmetic or has no finite result."""


def _evaluate(node: ast.expr) -> float:
    match node:
        case ast.Constant(value=int() | float() as value) if not isinstance(value, bool):
            return float(value)
        case ast.UnaryOp(op=ast.USub(), operand=operand):
            return -_evaluate(operand)
        case ast.UnaryOp(op=ast.UAdd(), operand=operand):
            return _evaluate(operand)
        case ast.BinOp(left=left, op=op, right=right) if type(op) in _BINARY:
            a, b = _evaluate(left), _evaluate(right)
            if isinstance(op, ast.Pow) and abs(b) > 100:
                raise CalculationError("exponents above 100 are not supported")
            return _BINARY[type(op)](a, b)
        case ast.Call(func=ast.Name(id="abs"), args=[argument], keywords=[]):
            return abs(_evaluate(argument))
        case ast.Call(func=ast.Name(id=name), args=args, keywords=[]) if (
            name in _FUNCTIONS and args
        ):
            return float(_FUNCTIONS[name]([_evaluate(argument) for argument in args]))
    raise CalculationError(
        "only numbers, + - * / **, parentheses, abs, min, max and sum are allowed"
    )


def calculate(expression: str) -> float:
    """Evaluate an arithmetic expression; ``$``, thousands separators and ``%`` are accepted."""
    if len(expression) > _MAX_LENGTH:
        raise CalculationError(f"the expression is longer than {_MAX_LENGTH} characters")
    text = expression.replace("$", "").replace("\u2212", "-").replace("\u00d7", "*")
    text = text.replace("\u00f7", "/").replace("^", "**")
    text = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", text)
    text = re.sub(r"(\d+(?:\.\d+)?|\.\d+)\s*%", r"(\1/100)", text)
    try:
        result = _evaluate(ast.parse(text.strip(), mode="eval").body)
    except CalculationError:
        raise
    except ZeroDivisionError as error:
        raise CalculationError("division by zero") from error
    except (SyntaxError, ValueError, OverflowError, RecursionError, TypeError) as error:
        raise CalculationError("the expression could not be read") from error
    if isinstance(result, complex) or not math.isfinite(result):
        raise CalculationError("the result is not a finite number")
    return result


def format_number(value: float) -> str:
    return f"{value:.10g}"


class CalculatorTool:
    name = "calculate"

    @property
    def schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": (
                    "Evaluate an arithmetic expression exactly. Use it for every sum, difference, "
                    "ratio or percentage instead of computing mentally."
                ),
                "parameters": {
                    "type": "object",
                    "required": ["expression"],
                    "properties": {
                        "expression": {
                            "type": "string",
                            "description": "For example (5829 - 5735) / 5735 * 100",
                        }
                    },
                },
            },
        }

    async def run(self, arguments: dict[str, Any]) -> ToolResult:
        expression = str(arguments.get("expression") or "")
        try:
            value = calculate(expression)
        except CalculationError as error:
            return ToolResult(False, f"Calculation rejected: {error}.")
        return ToolResult(True, f"{expression} = {format_number(value)}")
