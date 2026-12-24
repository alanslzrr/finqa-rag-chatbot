import importlib
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

import pytest

from conftest import make_page
from finqa_rag.chunking import Unit
from finqa_rag.retrieval.retriever import Hit


@pytest.fixture
def app(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    # Chainlit writes its default configuration to the application root when it is imported.
    monkeypatch.setenv("CHAINLIT_APP_ROOT", str(tmp_path))
    module = importlib.import_module("finqa_rag.ui.app")
    monkeypatch.setattr(module, "PANEL_DELAY_SECONDS", 0)
    return module


def make_hit(page_id: str) -> Hit:
    return Hit(make_page(page_id), 1.0, Unit(f"{page_id}#table", page_id, "table", ""))


async def test_panel_opens_on_the_best_page_and_not_on_the_stack(
    app: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    attached: list[tuple[str, str, str]] = []

    @dataclass
    class FakeText:
        name: str
        content: str
        display: str

        async def send(self, for_id: str) -> None:
            attached.append((self.name, self.display, for_id))

    shown: list[FakeText] = []
    titles: list[str] = []

    class FakePanel:
        @staticmethod
        async def set_elements(elements: list[FakeText], key: str) -> None:
            shown.extend(elements)

        @staticmethod
        async def set_title(title: str) -> None:
            titles.append(title)

    monkeypatch.setattr(app.cl, "Text", FakeText)
    monkeypatch.setattr(app.cl, "ElementSidebar", FakePanel)

    hits = [make_hit("UNP/2008/page_77.pdf"), make_hit("UNP/2009/page_83.pdf")]
    await app.send_sources(hits, "answer")

    best, second = (hit.page.title for hit in hits)
    assert attached == [(best, "side", "answer"), (second, "side", "answer")]
    assert titles == [best]
    assert [text.name for text in shown] == [best]
    # Another "side" element would make Chainlit rebuild the full stack.
    assert shown[0].display != "side"
