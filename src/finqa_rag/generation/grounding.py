"""Check that the figures used in calculations are printed in the excerpts.

The prompt asks the model to use only figures from the excerpts, but nothing forces it to. This
check cannot tell whether the *right* figure was used; it detects figures that are not there.
"""

import math
import re
from collections.abc import Iterable, Sequence

from finqa_rag.generation.assistant import ToolUsed
from finqa_rag.tools.calculator import CalculatorTool

_NUMBER = re.compile(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+")


def numbers_in(text: str) -> list[float]:
    return [float(match.replace(",", "")) for match in _NUMBER.findall(text)]


def _is_constant(value: float) -> bool:
    """Counts of periods and unit conversions: 1 to 12 and powers of ten."""
    if value in range(13):
        return True
    return value > 0 and math.isclose(math.log10(value) % 1, 0, abs_tol=1e-12)


def _matches(value: float, known: Iterable[float]) -> bool:
    # 1e-3 accepts an earlier result that the model copied with fewer decimals.
    return any(math.isclose(value, other, rel_tol=1e-3) for other in known)


def _printed_forms(value: float) -> list[float]:
    """The value itself, a fraction as a percentage and an amount in thousands to billions."""
    return [value, round(value * 100, 10), *(round(value / unit, 10) for unit in (1e3, 1e6, 1e9))]


def unsupported_operands(calculations: Sequence[tuple[str, str]], context: str) -> list[float]:
    """Operands that are neither in ``context`` nor the result of an earlier calculation.

    ``calculations`` holds (expression, tool output) pairs in the order they were run.
    """
    printed = set(numbers_in(context))
    earlier: list[float] = []
    missing: list[float] = []
    for expression, output in calculations:
        for value in numbers_in(expression):
            supported = (
                _is_constant(value)
                or any(form in printed for form in _printed_forms(value))
                or _matches(value, earlier)
            )
            if not supported and value not in missing:
                missing.append(value)
        results = numbers_in(output.rsplit("=", 1)[-1])
        earlier += [scaled for result in results for scaled in (result, result / 100, result * 100)]
    return missing


def check_tools(tools: Sequence[ToolUsed], context: str) -> list[float]:
    calculations = [
        (str(used.call.arguments.get("expression", "")), used.result.content)
        for used in tools
        if used.call.name == CalculatorTool.name and used.result.ok
    ]
    return unsupported_operands(calculations, context)
