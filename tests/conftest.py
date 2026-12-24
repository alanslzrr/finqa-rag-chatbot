from collections.abc import AsyncIterator, Sequence
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from finqa_rag.data.finqa import Page, Question
from finqa_rag.generation.ollama import ChatChunk, Message


def make_page(page_id: str = "ETR/2016/page_23.pdf", **overrides: Any) -> Page:
    values: dict[str, Any] = {
        "before": ("results of operations are discussed below.", "net revenue is shown below."),
        "table": (
            ("", "2016", "2015"),
            ("Net revenue", "$5,829", "$5,735"),
            ("Other", "(14)", "—"),
        ),
        "after": ("the change is due to retail electric prices.",),
        "split": "test",
    }
    return Page(page_id=page_id, **(values | overrides))


def make_question(executed: float | str = 0.12574, written: str = "12.6%", **kw: Any) -> Question:
    values: dict[str, Any] = {
        "question_id": "ETR/2016/page_23.pdf-2",
        "page_id": "ETR/2016/page_23.pdf",
        "split": "test",
        "text": "what was the percentage change in net revenue?",
        "program": "",
    }
    return Question(executed_answer=executed, written_answer=written, **(values | kw))


class HashEmbedder:
    """Bag-of-words vectors: deterministic and without a model."""

    model_name = "hash"
    dimensions = 64

    def _vector(self, text: str) -> NDArray[np.float32]:
        vector = np.zeros(self.dimensions, dtype=np.float32)
        for word in text.lower().split():
            vector[sum(map(ord, word)) % self.dimensions] += 1
        norm = float(np.linalg.norm(vector))
        return vector / norm if norm else vector

    def encode_documents(self, texts: Sequence[str]) -> NDArray[np.float32]:
        return np.stack([self._vector(text) for text in texts])

    encode_queries = encode_documents


class ScriptedModel:
    """Replays one list of chunks per call and records what it was sent."""

    def __init__(self, *turns: list[ChatChunk]) -> None:
        self._turns = list(turns)
        self.requests: list[tuple[list[Message], list[dict[str, Any]]]] = []

    async def chat(
        self, messages: Sequence[Message], tools: Sequence[dict[str, Any]] = ()
    ) -> AsyncIterator[ChatChunk]:
        self.requests.append(([dict(message) for message in messages], list(tools)))
        for chunk in self._turns.pop(0):
            yield chunk


@pytest.fixture
def embedder() -> HashEmbedder:
    return HashEmbedder()
