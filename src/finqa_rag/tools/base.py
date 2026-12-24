"""Tool contract and registry.

A tool never raises to the model: bad arguments, unknown names and failures of the tool itself
become a :class:`ToolResult` with ``ok=False``, which the model and the interface can both show.
"""

import logging
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, Protocol

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class ToolResult:
    ok: bool
    content: str


class Tool(Protocol):
    @property
    def name(self) -> str: ...

    @property
    def schema(self) -> dict[str, Any]: ...

    async def run(self, arguments: dict[str, Any]) -> ToolResult: ...


class ToolRegistry:
    def __init__(self, tools: Iterable[Tool] = ()) -> None:
        self._tools = {tool.name: tool for tool in tools}

    @property
    def schemas(self) -> list[dict[str, Any]]:
        return [tool.schema for tool in self._tools.values()]

    async def run(self, name: str, arguments: dict[str, Any]) -> ToolResult:
        tool = self._tools.get(name)
        if tool is None:
            return ToolResult(False, f"There is no tool called {name!r}.")
        try:
            return await tool.run(arguments)
        except Exception:
            logger.exception("tool %s failed", name)
            return ToolResult(False, f"The tool {name} failed unexpectedly.")
