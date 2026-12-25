import json
from collections.abc import Callable, Iterator
from functools import partial
from pathlib import Path

import httpx
import pytest

from finqa_rag.cli import _record_run, main
from finqa_rag.config import get_settings
from finqa_rag.data import download


@pytest.fixture(autouse=True)
def isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("FINQA_DATA_DIR", str(tmp_path / "data"))
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def unreachable(request: httpx.Request) -> httpx.Response:
    raise httpx.ConnectError("[Errno 61] Connection refused", request=request)


def silent(request: httpx.Request) -> httpx.Response:
    raise httpx.ReadTimeout("", request=request)


@pytest.mark.parametrize(
    ("handler", "reason"),
    [
        (unreachable, "Connection refused"),
        (silent, "ReadTimeout"),
        (lambda _: httpx.Response(503), "503 Service Unavailable"),
        (lambda _: httpx.Response(200, content=b"changed"), "expected"),
    ],
)
def test_a_failed_download_ends_with_one_line(
    handler: Callable[[httpx.Request], httpx.Response],
    reason: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    original = download.download_finqa
    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(download, "download_finqa", partial(original, transport=transport))
    assert main(["download"]) == 1
    output = capsys.readouterr()
    assert output.out == ""
    assert output.err.startswith("error: FinQA was not downloaded: ")
    assert reason in output.err
    assert output.err.count("\n") == 1


def test_a_missing_index_names_the_command(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["ask", "what was net revenue?"]) == 1
    assert "finqa-rag" in capsys.readouterr().err


def test_stored_answers_keep_the_description_of_their_run(tmp_path: Path) -> None:
    def run(digest: str = "aaa", machine: str = "M4") -> dict[str, object]:
        generation = {"model": "qwen", "digest": digest, "options": {"seed": 0}, "ollama": digest}
        environment = {"machine": machine}
        return {
            "seed": 1,
            "retrieved_pages": 3,
            "generation": generation,
            "environment": environment,
        }

    path = tmp_path / "answers_test_run.json"
    # Without answers there is nothing to protect, so the description follows the server.
    assert _record_run(tmp_path, "test", run("old")) is None
    assert _record_run(tmp_path, "test", run()) is None
    (tmp_path / "answers_test.jsonl").write_text("{}\n", encoding="utf-8")
    before = path.read_text(encoding="utf-8")

    assert _record_run(tmp_path, "test", run()) is None
    digest = _record_run(tmp_path, "test", run("bbb"))
    machine = _record_run(tmp_path, "test", run(machine="Xeon"))
    assert digest is not None
    assert "digest is bbb, not aaa" in digest
    assert machine is not None
    assert "machine is Xeon, not M4" in machine
    assert path.read_text(encoding="utf-8") == before
    assert json.loads(before)["generation"]["digest"] == "aaa"
