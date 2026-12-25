"""Asynchronous client for Ollama's ``/api/chat`` with streaming, timeouts and typed errors."""

import json
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass, field
from types import TracebackType
from typing import Any, Self

import httpx

Message = dict[str, Any]


class ModelError(RuntimeError):
    """Base class: the message is safe to show to the user."""


class ModelUnavailableError(ModelError):
    """The server cannot be reached or dropped the connection."""


class ModelNotFoundError(ModelError):
    """The server is up but the model has not been pulled."""


class ModelTimeoutError(ModelError):
    """The server stopped producing output within the read timeout."""


class ModelResponseError(ModelError):
    """The server answered with an error or an unreadable body."""


@dataclass(frozen=True, slots=True)
class ToolCall:
    name: str
    arguments: dict[str, Any]


@dataclass(slots=True)
class ChatChunk:
    """Text delta; the last chunk also carries tool calls and token counts."""

    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    done: bool = False
    prompt_tokens: int = 0
    output_tokens: int = 0
    #: Time the server spent on this call, without waiting for other requests.
    model_seconds: float = 0.0
    truncated: bool = False


def _parse_tool_calls(raw: object) -> list[ToolCall]:
    calls: list[ToolCall] = []
    if not isinstance(raw, list):
        return calls
    for item in raw:
        function = item.get("function") if isinstance(item, dict) else None
        if not isinstance(function, dict) or not isinstance(function.get("name"), str):
            continue
        arguments = function.get("arguments")
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except json.JSONDecodeError:
                arguments = {}
        calls.append(ToolCall(function["name"], arguments if isinstance(arguments, dict) else {}))
    return calls


class OllamaClient:
    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        connect_timeout: float = 5.0,
        read_timeout: float = 120.0,
        context_tokens: int = 16384,
        max_output_tokens: int = 1500,
        seed: int = 0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.model = model
        self.base_url = base_url
        self.read_timeout = read_timeout
        self._options = {
            "temperature": 0,
            "seed": seed,
            "num_ctx": context_tokens,
            "num_predict": max_output_tokens,
        }
        self._http = httpx.AsyncClient(
            base_url=base_url,
            timeout=httpx.Timeout(read_timeout, connect=connect_timeout),
            transport=transport,
        )

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        await self._http.aclose()

    async def _get(self, path: str) -> dict[str, Any]:
        try:
            response = await self._http.get(path)
            response.raise_for_status()
            body: dict[str, Any] = response.json()
        except (httpx.HTTPError, ValueError) as error:
            raise ModelUnavailableError(f"No Ollama server answers at {self.base_url}.") from error
        return body

    async def installed_models(self) -> list[str]:
        return [str(model["name"]) for model in (await self._get("/api/tags")).get("models", [])]

    async def describe(self) -> dict[str, Any]:
        """Server version, model digest and options, recorded with evaluation results."""
        models = (await self._get("/api/tags")).get("models", [])
        model = next((item for item in models if item["name"] == self.model), None)
        if model is None:
            raise ModelNotFoundError(
                f"Model {self.model} is not installed. Run `ollama pull {self.model}`."
            )
        details = model.get("details", {})
        return {
            "model": self.model,
            "digest": model.get("digest"),
            "format": details.get("format"),
            "runner": details.get("runner"),
            "ollama": (await self._get("/api/version")).get("version"),
            "thinking": False,
            "options": self._options,
        }

    async def chat(
        self, messages: Sequence[Message], tools: Sequence[dict[str, Any]] = ()
    ) -> AsyncIterator[ChatChunk]:
        """Stream one assistant turn. Reasoning output is disabled to bound latency."""
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": list(messages),
            "stream": True,
            "think": False,
            "options": self._options,
        }
        if tools:
            payload["tools"] = list(tools)
        finished = False
        try:
            async with self._http.stream("POST", "/api/chat", json=payload) as response:
                if response.status_code != httpx.codes.OK:
                    await self._raise_for_status(response)
                # The loop always reads to the end of the stream. Leaving it after the last chunk
                # abandons the generators of httpx, and asyncio logs an error when it closes them.
                async for line in response.aiter_lines():
                    if line.strip() and not finished:
                        chunk = self._parse_line(line)
                        finished = chunk.done
                        yield chunk
        except httpx.HTTPError as error:
            # A failure after the last chunk does not change the answer.
            if not finished:
                raise self._explain(error) from error
        if not finished:
            raise ModelResponseError("Ollama closed the stream before finishing the answer.")

    def _explain(self, error: httpx.HTTPError) -> ModelError:
        if isinstance(error, httpx.ConnectError | httpx.ConnectTimeout):
            return ModelUnavailableError(f"No Ollama server answers at {self.base_url}.")
        if isinstance(error, httpx.TimeoutException):
            return ModelTimeoutError(
                f"The model produced no output for {self.read_timeout:g} seconds."
            )
        return ModelUnavailableError(f"The connection to Ollama was lost: {error}")

    async def _raise_for_status(self, response: httpx.Response) -> None:
        body = (await response.aread()).decode("utf-8", errors="replace")
        try:
            detail = str(json.loads(body).get("error", body))
        except (json.JSONDecodeError, AttributeError):
            detail = body
        if response.status_code == httpx.codes.NOT_FOUND:
            raise ModelNotFoundError(
                f"Model {self.model} is not installed. Run `ollama pull {self.model}`."
            )
        raise ModelResponseError(f"Ollama returned HTTP {response.status_code}: {detail[:300]}")

    @staticmethod
    def _parse_line(line: str) -> ChatChunk:
        try:
            body = json.loads(line)
        except json.JSONDecodeError as error:
            raise ModelResponseError("Ollama sent a line that is not JSON.") from error
        if "error" in body:
            raise ModelResponseError(f"Ollama reported an error: {body['error']}")
        message = body.get("message") or {}
        return ChatChunk(
            text=str(message.get("content") or ""),
            tool_calls=_parse_tool_calls(message.get("tool_calls")),
            done=bool(body.get("done")),
            prompt_tokens=int(body.get("prompt_eval_count") or 0),
            output_tokens=int(body.get("eval_count") or 0),
            model_seconds=(
                int(body.get("prompt_eval_duration") or 0) + int(body.get("eval_duration") or 0)
            )
            / 1e9,
            truncated=body.get("done_reason") == "length",
        )
