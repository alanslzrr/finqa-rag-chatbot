from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from conftest import make_page, make_question
from finqa_rag.evaluation.answers import Prompt, PromptBuilder, ask
from finqa_rag.evaluation.conditions import CONDITIONS
from finqa_rag.generation.ollama import ModelUnavailableError, OllamaClient
from finqa_rag.generation.prompts import SYSTEM_PROMPT

PROMPT = Prompt("system", "Net revenue was 5829 and 5735.", ("ETR/2016/page_23.pdf",))


def client_failing_with(failure: type[httpx.TransportError]) -> OllamaClient:
    def handler(request: httpx.Request) -> httpx.Response:
        raise failure("failed", request=request)

    return OllamaClient("http://model.test", "m", transport=httpx.MockTransport(handler))


async def test_a_timeout_is_recorded_as_a_result() -> None:
    async with client_failing_with(httpx.ReadTimeout) as client:
        record = await ask(client, PROMPT, CONDITIONS["gold-page"])
    assert record["error"].startswith("ModelTimeoutError")


async def test_an_unreachable_server_stops_the_run() -> None:
    async with client_failing_with(httpx.ConnectError) as client:
        with pytest.raises(ModelUnavailableError):
            await ask(client, PROMPT, CONDITIONS["gold-page"])


async def test_a_response_is_stored_with_its_calls() -> None:
    calls = [{"function": {"name": "calculate", "arguments": {"expression": "5829 - 5700"}}}]
    bodies: list[dict[str, Any]] = [
        {"message": {"content": "", "tool_calls": calls}, "done": True, "eval_count": 4},
        {"message": {"content": "Final answer: 129"}, "done": True, "eval_count": 6},
    ]
    transport = httpx.MockTransport(lambda _: httpx.Response(200, json=bodies.pop(0)))
    async with OllamaClient("http://model.test", "m", transport=transport) as client:
        record = await ask(client, PROMPT, CONDITIONS["gold-page"])
    assert record["response"] == "Final answer: 129"
    assert record["tools"][0]["result"] == "5829 - 5700 = 129"
    assert record["unprinted_operands"] == [5700]
    assert (record["model_calls"], record["output_tokens"]) == (2, 10)


def test_the_calculator_is_named_only_when_the_condition_offers_it() -> None:
    lab: Any = SimpleNamespace(pages=[make_page()], raw_dir=Path())
    builder = PromptBuilder(lab, [make_question()])
    offered = builder.build(CONDITIONS["gold-page"])[0]
    withheld = builder.build(CONDITIONS["gold-page-no-calculator"])[0]
    assert offered.system == SYSTEM_PROMPT
    assert "calculate tool" in offered.system
    assert "calculat" not in withheld.system
    rule = set(offered.system.splitlines()) - set(withheld.system.splitlines())
    assert len(rule) == 1
    assert withheld.user == offered.user
