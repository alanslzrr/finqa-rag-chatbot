from typing import Any

import httpx
import pytest

from finqa_rag.tools.base import ToolRegistry, ToolResult
from finqa_rag.tools.calculator import CalculationError, CalculatorTool, calculate
from finqa_rag.tools.quotes import MISSING_KEY, StockQuoteTool

QUOTE = {"c": 255.92, "d": 0.29, "dp": 0.1134, "o": 254.1, "h": 256.2, "l": 253.9, "pc": 255.63}


@pytest.mark.parametrize(
    ("expression", "value"),
    [
        ("(5829 - 5735) / 5735 * 100", 1.6390584),
        ("$5,829 - $5,735", 94),
        ("1,234,567 + 1", 1234568),
        ("12% * 200", 24),
        ("-3 + 2^3", 5),
        ("sum(1, 2, 3) / 3", 2),
        ("max(1, 5) - min(4, 2)", 3),
        ("abs(-7)", 7),
        ("max(100, 200)", 200),
        ("sum(126, 111, 112)", 349),
        ("max(1016, 1135)", 1135),
        ("max(1,5)", 5),  # one digit after the comma cannot be a thousands group
        ("max(1234,5678)", 5678),
        ("1,016 + max(2, 3)", 1019),
        ("max((5,829 - 5,735), 3)", 94),  # the inner parentheses are not an argument list
        ("abs(5,735 - 5,829)", 94),  # abs takes a single argument
    ],
)
def test_calculate(expression: str, value: float) -> None:
    assert calculate(expression) == pytest.approx(value)


@pytest.mark.parametrize(
    "expression",
    [
        "__import__('os').system('true')",
        "revenue / 2",
        "1 / 0",
        "9 ** 9 ** 9",
        "(-8) ** 0.5",
        "True + 1",
        "",
        "1 +",
        "1" * 400,
        "abs(1, 2)",
    ],
)
def test_calculate_rejects(expression: str) -> None:
    with pytest.raises(CalculationError):
        calculate(expression)


@pytest.mark.parametrize(
    ("expression", "function"),
    [
        ("max(100,200)", "max"),
        ("sum(126,111,112)", "sum"),
        ("min(119,860)", "min"),
        ("max(1,016, 1,135)", "max"),
        ("max(1,016, 2)", "max"),
        ("2 * sum (1,016,200)", "sum"),
        ("max(abs(-3), 1,016)", "max"),
    ],
)
async def test_an_ambiguous_comma_is_rejected_with_an_explanation(
    expression: str, function: str
) -> None:
    result = await CalculatorTool().run({"expression": expression})
    assert not result.ok
    assert f"ambiguous inside {function}()" in result.content
    assert "put a space after each comma" in result.content


async def test_calculator_reports_a_rejected_expression() -> None:
    assert await CalculatorTool().run({"expression": "2 * 3"}) == ToolResult(True, "2 * 3 = 6")
    assert not (await CalculatorTool().run({})).ok


def quote_tool(handler: Any, key: str | None = "key") -> StockQuoteTool:
    return StockQuoteTool(key, transport=httpx.MockTransport(handler))


async def test_quote_is_formatted_and_the_key_stays_out_of_the_url() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=QUOTE)

    result = await quote_tool(handler, "secret-key").run({"symbol": "aapl"})
    assert result.ok
    assert "AAPL: price $255.92, change +0.29 (+0.11%)" in result.content
    assert seen[0].url.params["symbol"] == "AAPL"
    assert "secret-key" not in str(seen[0].url)


async def test_quote_without_key_makes_no_request() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        raise AssertionError("no request expected")

    tool = quote_tool(handler, key=None)
    assert not tool.enabled
    assert await tool.run({"symbol": "AAPL"}) == ToolResult(False, MISSING_KEY)


async def test_quote_timeout() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=request)

    result = await quote_tool(handler).run({"symbol": "AAPL"})
    assert not result.ok
    assert "within 5 seconds" in result.content


@pytest.mark.parametrize(
    ("status", "text"), [(401, "rejected the API key"), (429, "limit"), (500, "HTTP 500")]
)
async def test_quote_http_errors(status: int, text: str) -> None:
    result = await quote_tool(lambda _: httpx.Response(status)).run({"symbol": "AAPL"})
    assert not result.ok
    assert text in result.content


async def test_unknown_symbol_is_not_reported_as_a_zero_price() -> None:
    result = await quote_tool(lambda _: httpx.Response(200, json={"c": 0})).run({"symbol": "ZZZZ"})
    assert result == ToolResult(False, "Finnhub has no quote for ZZZZ.")


@pytest.mark.parametrize("symbol", ["", None, "../quote", "APPLE INC"])
async def test_invalid_symbol(symbol: object) -> None:
    result = await quote_tool(lambda _: httpx.Response(200, json=QUOTE)).run({"symbol": symbol})
    assert not result.ok


async def test_registry_contains_failures() -> None:
    class Broken:
        name = "broken"
        schema: dict[str, Any] = {}  # noqa: RUF012

        async def run(self, arguments: dict[str, Any]) -> ToolResult:
            raise RuntimeError("internal detail")

    registry = ToolRegistry([Broken()])
    failed = await registry.run("broken", {})
    assert not failed.ok
    assert "internal detail" not in failed.content
    assert not (await registry.run("missing", {})).ok
