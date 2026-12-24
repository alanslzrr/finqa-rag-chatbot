"""Live US stock quotes from Finnhub."""

import re
from typing import Any

import httpx

from finqa_rag.tools.base import ToolResult

FINNHUB_URL = "https://finnhub.io/api/v1"
_SYMBOL = re.compile(r"[A-Z][A-Z0-9]{0,5}(?:[.-][A-Z]{1,2})?")

MISSING_KEY = "Live quotes are disabled because FINNHUB_API_KEY is not set."


class StockQuoteTool:
    name = "get_live_stock_snapshot"

    def __init__(
        self,
        api_key: str | None,
        *,
        timeout: float = 5.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._api_key = api_key
        self._timeout = timeout
        self._transport = transport

    @property
    def enabled(self) -> bool:
        return self._api_key is not None

    @property
    def schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": (
                    "Current market quote of a US-listed stock: price, daily change, open, high, "
                    "low and previous close. Only for questions about today's market price, never "
                    "for figures reported in a filing."
                ),
                "parameters": {
                    "type": "object",
                    "required": ["symbol"],
                    "properties": {
                        "symbol": {"type": "string", "description": "Ticker symbol, e.g. AAPL"}
                    },
                },
            },
        }

    async def run(self, arguments: dict[str, Any]) -> ToolResult:
        symbol = str(arguments.get("symbol") or "").strip().upper()
        if not _SYMBOL.fullmatch(symbol):
            return ToolResult(False, f"{symbol or 'An empty value'} is not a valid ticker symbol.")
        if self._api_key is None:
            return ToolResult(False, MISSING_KEY)

        try:
            async with httpx.AsyncClient(
                base_url=FINNHUB_URL, timeout=self._timeout, transport=self._transport
            ) as client:
                # The key travels in a header so that it cannot end up in a logged URL.
                response = await client.get(
                    "/quote",
                    params={"symbol": symbol},
                    headers={"X-Finnhub-Token": self._api_key},
                )
                response.raise_for_status()
                quote = response.json()
        except httpx.TimeoutException:
            return ToolResult(False, f"Finnhub did not answer within {self._timeout:g} seconds.")
        except httpx.HTTPStatusError as error:
            return ToolResult(False, _explain_status(error.response.status_code))
        except (httpx.HTTPError, ValueError):
            return ToolResult(False, "Finnhub could not be reached.")
        return _format_quote(symbol, quote)


def _explain_status(status: int) -> str:
    if status in (httpx.codes.UNAUTHORIZED, httpx.codes.FORBIDDEN):
        return "Finnhub rejected the API key or the plan does not include this symbol."
    if status == httpx.codes.TOO_MANY_REQUESTS:
        return "The Finnhub request limit has been reached. Try again in a minute."
    return f"Finnhub returned HTTP {status}."


def _format_quote(symbol: str, quote: object) -> ToolResult:
    # Finnhub answers unknown symbols with zeros instead of an error.
    if not isinstance(quote, dict) or not quote.get("c"):
        return ToolResult(False, f"Finnhub has no quote for {symbol}.")

    def money(key: str) -> str:
        value = quote.get(key)
        return f"${value:,.2f}" if isinstance(value, int | float) else "n/a"

    change, percent = quote.get("d"), quote.get("dp")
    moved = (
        f"{change:+.2f} ({percent:+.2f}%)"
        if isinstance(change, int | float) and isinstance(percent, int | float)
        else "n/a"
    )
    return ToolResult(
        True,
        f"{symbol}: price {money('c')}, change {moved}, open {money('o')}, high {money('h')}, "
        f"low {money('l')}, previous close {money('pc')} (source: Finnhub)",
    )
