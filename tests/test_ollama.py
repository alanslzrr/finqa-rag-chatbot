import json
from collections.abc import AsyncIterator
from typing import Any

import httpx
import pytest

from finqa_rag.generation.ollama import (
    ChatChunk,
    ModelNotFoundError,
    ModelResponseError,
    ModelTimeoutError,
    ModelUnavailableError,
    OllamaClient,
    ToolCall,
)

DONE = {
    "message": {"content": ""},
    "done": True,
    "prompt_eval_count": 7,
    "eval_count": 3,
    "prompt_eval_duration": 1_500_000_000,
    "eval_duration": 500_000_000,
}


def client_for(handler: Any) -> OllamaClient:
    return OllamaClient("http://model.test", "m", transport=httpx.MockTransport(handler))


def lines(*bodies: dict[str, Any]) -> httpx.Response:
    return httpx.Response(200, text="\n".join(json.dumps(body) for body in bodies))


async def collect(client: OllamaClient) -> list[ChatChunk]:
    async with client:
        return [chunk async for chunk in client.chat([{"role": "user", "content": "hi"}])]


async def test_stream_yields_text_and_counts() -> None:
    sent: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        return lines({"message": {"content": "a"}}, {"message": {"content": "b"}}, DONE)

    chunks = await collect(client_for(handler))
    assert "".join(chunk.text for chunk in chunks) == "ab"
    assert (chunks[-1].prompt_tokens, chunks[-1].output_tokens) == (7, 3)
    assert chunks[-1].model_seconds == 2.0
    assert sent[0]["think"] is False
    assert sent[0]["options"]["temperature"] == 0
    assert "tools" not in sent[0]


class RecordedStream(httpx.AsyncByteStream):
    """Sends one block per body and records whether the client read to the end."""

    def __init__(self, *bodies: dict[str, Any], failure: Exception | None = None) -> None:
        self._bodies = bodies
        self._failure = failure
        self.exhausted = False

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for body in self._bodies:
            yield json.dumps(body).encode() + b"\n"
        if self._failure:
            raise self._failure
        self.exhausted = True


async def test_the_stream_is_read_to_its_end_after_the_last_chunk() -> None:
    stream = RecordedStream({"message": {"content": "a"}}, DONE, {"message": {"content": "late"}})
    chunks = await collect(client_for(lambda _: httpx.Response(200, stream=stream)))
    assert [chunk.text for chunk in chunks] == ["a", ""]
    assert stream.exhausted


async def test_a_failure_after_the_last_chunk_keeps_the_answer() -> None:
    stream = RecordedStream(
        {"message": {"content": "a"}}, DONE, failure=httpx.RemoteProtocolError("closed")
    )
    chunks = await collect(client_for(lambda _: httpx.Response(200, stream=stream)))
    assert chunks[-1].done


async def test_a_failure_before_the_last_chunk_is_reported() -> None:
    stream = RecordedStream(
        {"message": {"content": "a"}}, failure=httpx.RemoteProtocolError("closed")
    )
    with pytest.raises(ModelUnavailableError, match="connection to Ollama was lost"):
        await collect(client_for(lambda _: httpx.Response(200, stream=stream)))


async def test_tool_calls_accept_objects_and_json_strings() -> None:
    calls = [
        {"function": {"name": "f", "arguments": {"x": 1}}},
        {"function": {"name": "g", "arguments": '{"y": 2}'}},
        {"function": {"name": "h", "arguments": "not json"}},
        {"function": {}},
    ]
    chunks = await collect(
        client_for(lambda _: lines({"message": {"content": "", "tool_calls": calls}}, DONE))
    )
    assert chunks[0].tool_calls == [
        ToolCall("f", {"x": 1}),
        ToolCall("g", {"y": 2}),
        ToolCall("h", {}),
    ]


@pytest.mark.parametrize(
    ("failure", "message"),
    [
        (httpx.ConnectError, "No Ollama server"),
        (httpx.ConnectTimeout, "No Ollama server"),
        (httpx.RemoteProtocolError, "connection to Ollama was lost"),
    ],
)
async def test_unavailable_server(failure: type[httpx.TransportError], message: str) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise failure("failed", request=request)

    with pytest.raises(ModelUnavailableError, match=message):
        await collect(client_for(handler))


async def test_read_timeout() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=request)

    with pytest.raises(ModelTimeoutError, match="120 seconds"):
        await collect(client_for(handler))


async def test_missing_model_names_the_pull_command() -> None:
    with pytest.raises(ModelNotFoundError, match="ollama pull m"):
        await collect(client_for(lambda _: httpx.Response(404, json={"error": "not found"})))


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(500, json={"error": "out of memory"}),
        httpx.Response(200, text="<html>"),
        httpx.Response(200, text='{"error": "broken"}'),
        httpx.Response(200, text='{"message": {"content": "half"}}'),
    ],
)
async def test_bad_responses(response: httpx.Response) -> None:
    with pytest.raises(ModelResponseError):
        await collect(client_for(lambda _: response))


async def test_describe_records_the_model_digest() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/version":
            return httpx.Response(200, json={"version": "1.2"})
        return httpx.Response(200, json={"models": [{"name": "m", "digest": "abc"}]})

    async with client_for(handler) as client:
        described = await client.describe()
    assert (described["digest"], described["ollama"]) == ("abc", "1.2")


async def test_describe_requires_the_model() -> None:
    async with client_for(lambda _: httpx.Response(200, json={"models": []})) as client:
        with pytest.raises(ModelNotFoundError):
            await client.describe()
