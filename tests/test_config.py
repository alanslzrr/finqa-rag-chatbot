from pathlib import Path

import pytest
from pydantic import ValidationError

from finqa_rag.config import Settings


@pytest.fixture(autouse=True)
def clean_environment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    for name in ("OLLAMA_URL", "OLLAMA_MODEL", "FINNHUB_API_KEY", "FINQA_RETRIEVED_PAGES"):
        monkeypatch.delenv(name, raising=False)


def test_the_example_file_is_a_valid_configuration(tmp_path: Path) -> None:
    example = Path(__file__).parents[1] / ".env.example"
    (tmp_path / ".env").write_text(example.read_text())
    settings = Settings()
    assert settings.finnhub_api_key is None
    assert settings.ollama_url == "http://127.0.0.1:11434"


def test_environment_overrides_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OLLAMA_URL", "http://model.test:1/")
    monkeypatch.setenv("FINNHUB_API_KEY", "value")
    settings = Settings()
    assert settings.ollama_url == "http://model.test:1"
    assert "value" not in repr(settings)


def test_out_of_range_values_are_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FINQA_RETRIEVED_PAGES", "0")
    with pytest.raises(ValidationError):
        Settings()
