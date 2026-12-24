from typing import Any

import pytest

from conftest import ScriptedModel, make_page
from finqa_rag.generation.assistant import Assistant, Completed, TextDelta, ToolUsed
from finqa_rag.generation.context import format_context, format_page
from finqa_rag.generation.ollama import ChatChunk, ToolCall
from finqa_rag.tools.base import ToolRegistry
from finqa_rag.tools.calculator import CalculatorTool
from finqa_rag.tools.quotes import MISSING_KEY, StockQuoteTool

DONE = ChatChunk(done=True, prompt_tokens=10, output_tokens=5)


def calling(name: str, arguments: dict[str, Any]) -> list[ChatChunk]:
    return [ChatChunk(tool_calls=[ToolCall(name, arguments)]), DONE]


def saying(text: str) -> list[ChatChunk]:
    return [ChatChunk(text=text), DONE]


TOOLS = ToolRegistry([CalculatorTool(), StockQuoteTool(None)])


async def test_answer_without_tools() -> None:
    model = ScriptedModel(saying("Final answer: 94"))
    outcome = await Assistant(model, TOOLS).answer("what changed?", [make_page()])
    assert outcome.text == "Final answer: 94"
    assert (outcome.model_calls, outcome.prompt_tokens, outcome.tools) == (1, 10, [])
    messages, tools = model.requests[0]
    assert messages[1]["content"].endswith("Question: what changed?")
    assert {tool["function"]["name"] for tool in tools} == {"calculate", "get_live_stock_snapshot"}


async def test_tool_result_is_returned_to_the_model() -> None:
    model = ScriptedModel(
        calling("calculate", {"expression": "5829 - 5735"}), saying("Final answer: 94")
    )
    events = [event async for event in Assistant(model, TOOLS).stream("q", [make_page()])]
    assert [type(event) for event in events] == [ToolUsed, TextDelta, Completed]
    messages, _ = model.requests[1]
    assert messages[-2]["tool_calls"][0]["function"]["name"] == "calculate"
    assert messages[-1] == {
        "role": "tool",
        "tool_name": "calculate",
        "content": "5829 - 5735 = 94",
    }
    completed = events[-1]
    assert isinstance(completed, Completed)
    assert (completed.model_calls, completed.prompt_tokens, completed.output_tokens) == (2, 20, 10)


async def test_missing_quote_key_reaches_model_and_interface() -> None:
    model = ScriptedModel(calling("get_live_stock_snapshot", {"symbol": "AAPL"}), saying("off"))
    outcome = await Assistant(model, TOOLS).answer("price of AAPL?", [])
    assert outcome.tools[0].result.content == MISSING_KEY
    assert not outcome.tools[0].result.ok


async def test_unknown_tool_does_not_break_the_loop() -> None:
    model = ScriptedModel(calling("search_web", {}), saying("Final answer: not found"))
    outcome = await Assistant(model, TOOLS).answer("q", [])
    assert not outcome.tools[0].result.ok
    assert outcome.text == "Final answer: not found"


async def test_rounds_are_bounded_and_the_last_one_has_no_tools() -> None:
    call = calling("calculate", {"expression": "1 + 1"})
    model = ScriptedModel(call, call, saying("Final answer: 2"))
    outcome = await Assistant(model, TOOLS, max_rounds=2).answer("q", [])
    assert [bool(tools) for _, tools in model.requests] == [True, True, False]
    assert outcome.model_calls == 3


async def test_calls_in_the_last_round_are_not_executed() -> None:
    call = calling("calculate", {"expression": "1 + 1"})
    outcome = await Assistant(ScriptedModel(call, call), TOOLS, max_rounds=1).answer("q", [])
    assert len(outcome.tools) == 1


def test_context_never_cuts_the_table() -> None:
    long_text = ("word " * 5000,)
    rows = (("item", "2016"), *((f"row {n}", str(n)) for n in range(60)))
    text = format_page(make_page(before=long_text, table=rows), 1)
    assert all(f"| row {n} | {n} |" in text for n in range(60))


def test_context_numbers_pages_and_handles_none() -> None:
    text = format_context([make_page(), make_page("JPM/2010/page_7.pdf")])
    assert "### [1] ETR 2016 annual report, page 23" in text
    assert "### [2] JPM 2010 annual report, page 7" in text
    assert format_context([]) == "No excerpt was found."


async def test_model_errors_propagate() -> None:
    class Failing:
        async def chat(self, messages: Any, tools: Any = ()) -> Any:
            raise TimeoutError
            yield

    with pytest.raises(TimeoutError):
        await Assistant(Failing(), TOOLS).answer("q", [])
