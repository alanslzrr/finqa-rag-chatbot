"""Answer loop: excerpts in, streamed text and tool calls out."""

from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from finqa_rag.data.finqa import Page
from finqa_rag.generation.context import format_context
from finqa_rag.generation.ollama import ChatChunk, Message, ToolCall
from finqa_rag.generation.prompts import SYSTEM_PROMPT, user_prompt
from finqa_rag.tools.base import ToolRegistry, ToolResult

MAX_TOOL_ROUNDS = 4


class ChatModel(Protocol):
    def chat(
        self, messages: Sequence[Message], tools: Sequence[dict[str, Any]] = ()
    ) -> AsyncIterator[ChatChunk]: ...


@dataclass(frozen=True, slots=True)
class TextDelta:
    text: str


@dataclass(frozen=True, slots=True)
class ToolUsed:
    call: ToolCall
    result: ToolResult


@dataclass(slots=True)
class Completed:
    """Outcome of one question."""

    text: str
    tools: list[ToolUsed] = field(default_factory=list)
    model_calls: int = 0
    prompt_tokens: int = 0
    output_tokens: int = 0
    model_seconds: float = 0.0
    truncated: bool = False


Event = TextDelta | ToolUsed | Completed


class Assistant:
    """Runs the model until it answers, executing at most ``max_rounds`` rounds of tools."""

    def __init__(
        self,
        model: ChatModel,
        tools: ToolRegistry,
        *,
        system_prompt: str = SYSTEM_PROMPT,
        max_rounds: int = MAX_TOOL_ROUNDS,
    ) -> None:
        self._model = model
        self._tools = tools
        self._system_prompt = system_prompt
        self._max_rounds = max_rounds

    async def stream(self, question: str, pages: Sequence[Page]) -> AsyncIterator[Event]:
        async for event in self.stream_prompt(user_prompt(question, format_context(pages))):
            yield event

    async def stream_prompt(self, prompt: str) -> AsyncIterator[Event]:
        messages: list[Message] = [
            {"role": "system", "content": self._system_prompt},
            {"role": "user", "content": prompt},
        ]
        outcome = Completed(text="")
        for round_number in range(self._max_rounds + 1):
            # The last round offers no tools, so the model has to answer with what it has.
            schemas = self._tools.schemas if round_number < self._max_rounds else []
            text, calls = "", []
            async for chunk in self._model.chat(messages, schemas):
                if chunk.text:
                    text += chunk.text
                    yield TextDelta(chunk.text)
                calls.extend(chunk.tool_calls)
                if chunk.done:
                    outcome.prompt_tokens += chunk.prompt_tokens
                    outcome.output_tokens += chunk.output_tokens
                    outcome.model_seconds += chunk.model_seconds
                    outcome.truncated = chunk.truncated
            outcome.model_calls += 1
            outcome.text += text
            if not calls or not schemas:
                break

            messages.append(
                {
                    "role": "assistant",
                    "content": text,
                    "tool_calls": [
                        {"function": {"name": call.name, "arguments": call.arguments}}
                        for call in calls
                    ],
                }
            )
            for call in calls:
                used = ToolUsed(call, await self._tools.run(call.name, call.arguments))
                outcome.tools.append(used)
                yield used
                messages.append(
                    {"role": "tool", "tool_name": call.name, "content": used.result.content}
                )
            if text:
                outcome.text += "\n\n"
                yield TextDelta("\n\n")
        yield outcome

    async def answer(self, question: str, pages: Sequence[Page]) -> Completed:
        return await self.answer_prompt(user_prompt(question, format_context(pages)))

    async def answer_prompt(self, prompt: str) -> Completed:
        async for event in self.stream_prompt(prompt):
            if isinstance(event, Completed):
                return event
        raise RuntimeError("the answer loop ended without an outcome")
