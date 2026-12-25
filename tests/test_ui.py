import importlib
from collections.abc import AsyncIterator
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

from conftest import make_page
from finqa_rag.chunking import Unit
from finqa_rag.generation.assistant import Completed, TextDelta, ToolUsed
from finqa_rag.generation.ollama import ModelUnavailableError, ToolCall
from finqa_rag.retrieval.retriever import Hit
from finqa_rag.tools.base import ToolResult
from finqa_rag.tools.quotes import MISSING_KEY

HITS = [
    Hit(make_page(page_id), 1.0, Unit(f"{page_id}#table", page_id, "table", ""))
    for page_id in ("UNP/2008/page_77.pdf", "UNP/2009/page_83.pdf")
]
BEST, SECOND = (hit.page.title for hit in HITS)


@dataclass
class Screen:
    """What the browser would show: messages, attached pages and the side panel."""

    messages: list[str] = field(default_factory=list)
    attached: list[tuple[str, str, str]] = field(default_factory=list)
    panel: list[tuple[str, str]] = field(default_factory=list)
    title: str = ""


@pytest.fixture
def app(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    # Chainlit writes its default configuration to the application root when it is imported.
    monkeypatch.setenv("CHAINLIT_APP_ROOT", str(tmp_path))
    module = importlib.import_module("finqa_rag.ui.app")
    monkeypatch.setattr(module, "PANEL_DELAY_SECONDS", 0)
    return module


@pytest.fixture
def screen(app: ModuleType, monkeypatch: pytest.MonkeyPatch) -> Screen:
    shown = Screen()

    @dataclass
    class FakeText:
        name: str
        content: str
        display: str

        async def send(self, for_id: str) -> None:
            shown.attached.append((self.name, self.display, for_id))

    class FakePanel:
        @staticmethod
        async def set_elements(elements: list[FakeText], key: str | None = None) -> None:
            shown.panel = [(text.name, text.display) for text in elements]

        @staticmethod
        async def set_title(title: str) -> None:
            shown.title = title

    class FakeMessage:
        id = "answer"

        def __init__(self, content: str) -> None:
            self.content = content

        async def stream_token(self, token: str) -> None:
            self.content += token

        async def send(self) -> None:
            shown.messages.append(self.content)

    class FakeStep:
        def __init__(self, **_: Any) -> None: ...

        async def __aenter__(self) -> "FakeStep":
            return self

        async def __aexit__(self, *_: object) -> None: ...

    monkeypatch.setattr(app.cl, "Text", FakeText)
    monkeypatch.setattr(app.cl, "ElementSidebar", FakePanel)
    monkeypatch.setattr(app.cl, "Message", FakeMessage)
    monkeypatch.setattr(app.cl, "ErrorMessage", FakeMessage)
    monkeypatch.setattr(app.cl, "Step", FakeStep)
    return shown


async def reply(
    app: ModuleType, monkeypatch: pytest.MonkeyPatch, hits: list[Hit], *events: Any
) -> None:
    """Run the message handler with fixed pages and model events."""

    async def search(_: str) -> list[Hit]:
        return hits

    async def stream(*_: object) -> AsyncIterator[Any]:
        for event in events:
            if isinstance(event, Exception):
                raise event
            yield event

    monkeypatch.setattr(app, "search", search)
    monkeypatch.setattr(app, "build_client", lambda _: nullcontext())
    monkeypatch.setattr(app, "build_assistant", lambda *_: SimpleNamespace(stream=stream))
    await app.answer(SimpleNamespace(content="question"))


async def test_panel_opens_on_the_best_page_and_not_on_the_stack(
    app: ModuleType, screen: Screen, monkeypatch: pytest.MonkeyPatch
) -> None:
    await reply(app, monkeypatch, HITS, TextDelta("94"), Completed("94"))
    assert screen.messages == [f"94\n\n**Sources**\n\n1. {BEST}\n2. {SECOND}"]
    assert screen.attached == [(BEST, "side", "answer"), (SECOND, "side", "answer")]
    assert screen.title == BEST
    # Another "side" element would make Chainlit rebuild the full stack.
    assert screen.panel == [(BEST, "page")]


async def test_panel_of_the_previous_question_is_closed(
    app: ModuleType, screen: Screen, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def ask_about_a_filing() -> None:
        await reply(app, monkeypatch, HITS, TextDelta("94"), Completed("94"))
        assert screen.panel

    quote = ToolUsed(
        ToolCall("get_live_stock_snapshot", {"symbol": "AAPL"}), ToolResult(False, MISSING_KEY)
    )
    await ask_about_a_filing()
    await reply(app, monkeypatch, HITS, quote, TextDelta("No quote."), Completed("", [quote]))
    assert screen.messages[-1] == "No quote."
    assert screen.panel == []

    await ask_about_a_filing()
    await reply(app, monkeypatch, [], TextDelta("not found"), Completed("not found"))
    assert screen.messages[-1] == "not found"
    assert screen.panel == []

    await ask_about_a_filing()
    await reply(app, monkeypatch, HITS, ModelUnavailableError("No Ollama server answers."))
    assert screen.messages[-1] == "No Ollama server answers."
    assert screen.panel == []
