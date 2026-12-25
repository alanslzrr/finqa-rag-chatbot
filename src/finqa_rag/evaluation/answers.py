"""Answer evaluation with the local model.

Every condition asks the same seeded sample of questions and differs only in the context and the
pipeline. Results are appended to a JSONL file one by one, so a run can stop and resume.
"""

import json
import logging
import random
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from finqa_rag.data.finqa import Page, Question, load_questions
from finqa_rag.evaluation import original
from finqa_rag.evaluation.conditions import CONDITIONS, Condition
from finqa_rag.evaluation.numeric import STRICT_TOLERANCE, Outcome, score
from finqa_rag.evaluation.retrieval import SELECTED, RetrievalLab
from finqa_rag.generation.assistant import Assistant
from finqa_rag.generation.context import format_context
from finqa_rag.generation.grounding import check_tools
from finqa_rag.generation.ollama import ModelError, ModelUnavailableError, OllamaClient
from finqa_rag.generation.prompts import SYSTEM_PROMPT, system_prompt, user_prompt
from finqa_rag.retrieval.retriever import Hit, Scope
from finqa_rag.tools.base import Tool, ToolRegistry
from finqa_rag.tools.calculator import CalculatorTool
from finqa_rag.tools.quotes import StockQuoteTool

logger = logging.getLogger(__name__)

SEED = 2026
RETRIEVED_PAGES = 3

#: Appended to the original prompt so that its free text can be scored like the others.
FINAL_LINE_REQUEST = (
    'End with one line in this exact form: "Final answer: <value>", where <value> is a single '
    'number with its unit, a percentage with two decimals, yes or no, or "not found".'
)


def sample_questions(questions: Sequence[Question], size: int, seed: int = SEED) -> list[Question]:
    """Simple random sample; a smaller sample is a prefix of a larger one with the same seed."""
    shuffled = sorted(questions, key=lambda question: question.question_id)
    random.Random(seed).shuffle(shuffled)  # noqa: S311
    return shuffled[:size]


@dataclass(frozen=True, slots=True)
class Prompt:
    """What the model reads in one condition for one question."""

    system: str
    user: str
    page_ids: tuple[str, ...]


class PromptBuilder:
    def __init__(self, lab: RetrievalLab, questions: Sequence[Question]) -> None:
        self._questions = list(questions)
        self._pages: dict[str, Page] = {page.page_id: page for page in lab.pages}
        self._lab = lab

    def build(self, condition: Condition) -> list[Prompt]:
        if condition.key == "original":
            return self._original()
        if condition.key == "gold-page-cut":
            documents = {d.page_id: d for d in original.load_documents(self._lab.raw_dir)}
            return [
                Prompt(
                    SYSTEM_PROMPT,
                    user_prompt(q.text, self._cut(documents[q.page_id].text, q.page_id)),
                    (q.page_id,),
                )
                for q in self._questions
            ]
        if condition.gold_given:
            contexts = [[self._pages[question.page_id]] for question in self._questions]
        else:
            contexts = self._retrieved(condition.key)
        return [
            Prompt(
                system_prompt(calculator=condition.calculator),
                user_prompt(question.text, format_context(pages)),
                tuple(page.page_id for page in pages),
            )
            for question, pages in zip(self._questions, contexts, strict=True)
        ]

    def _cut(self, text: str, page_id: str) -> str:
        """The page as the original pipeline wrote it, under the title used by the new one."""
        cut = text[: original.CHARACTER_LIMIT]
        if len(text) > original.CHARACTER_LIMIT:
            cut += "\n[... document truncated]"
        return f"### [1] {self._pages[page_id].title}\n\n{cut}"

    def _original(self) -> list[Prompt]:
        texts = [question.text for question in self._questions]
        found = self._lab.original().search_many(texts, original.RETRIEVED_DOCUMENTS)
        return [
            Prompt(
                original.SYSTEM_PROMPT,
                f"{original.format_prompt(text, documents)}\n\n{FINAL_LINE_REQUEST}",
                tuple(document.page_id for document in documents),
            )
            for text, documents in zip(texts, found, strict=True)
        ]

    def _retrieved(self, key: str) -> list[list[Page]]:
        scopes = [
            Scope(ticker=question.page_id.split("/")[0]) if key == "retrieved-company" else None
            for question in self._questions
        ]
        texts = [question.text for question in self._questions]
        results: list[list[Hit]] = self._lab.retriever(SELECTED).search_many(
            texts, RETRIEVED_PAGES + 1, scopes
        )
        contexts = []
        for question, hits in zip(self._questions, results, strict=True):
            pages = [hit.page for hit in hits]
            if key == "absent":
                pages = [page for page in pages if page.page_id != question.page_id]
            contexts.append(pages[:RETRIEVED_PAGES])
        return contexts


def read_records(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


async def ask(client: OllamaClient, prompt: Prompt, condition: Condition) -> dict[str, Any]:
    """One model run.

    Timeouts and error responses are results of the system and are recorded. An unreachable
    server is not: the exception stops the run, which can be resumed.
    """
    # Quotes are never needed here, so the tool runs without a key: a call to it is a mistake
    # that the record keeps.
    tools: list[Tool] = [StockQuoteTool(None)]
    if condition.calculator:
        tools.insert(0, CalculatorTool())
    assistant = Assistant(client, ToolRegistry(tools), system_prompt=prompt.system)
    started = time.perf_counter()
    try:
        outcome = await assistant.answer_prompt(prompt.user)
    except ModelUnavailableError:
        raise
    except ModelError as error:
        return {"error": f"{type(error).__name__}: {error}", "seconds": _elapsed(started)}
    return {
        "response": outcome.text.strip(),
        "tools": [
            {
                "name": used.call.name,
                "arguments": used.call.arguments,
                "ok": used.result.ok,
                "result": used.result.content,
            }
            for used in outcome.tools
        ],
        "unprinted_operands": check_tools(outcome.tools, prompt.user),
        "model_calls": outcome.model_calls,
        "prompt_tokens": outcome.prompt_tokens,
        "output_tokens": outcome.output_tokens,
        "truncated": outcome.truncated,
        "model_seconds": round(outcome.model_seconds, 3),
        "seconds": _elapsed(started),
    }


def _elapsed(started: float) -> float:
    return round(time.perf_counter() - started, 3)


def judge(record: dict[str, Any], question: Question) -> dict[str, Any]:
    """Score a stored response. Kept apart from the run so that scoring can be repeated."""
    if "error" in record:
        return {"outcome": "error", "answer": None, "strict_correct": False}
    truncated = bool(record.get("truncated"))
    outcome, answer = score(record["response"], question, truncated=truncated)
    strict, _ = score(record["response"], question, STRICT_TOLERANCE, truncated=truncated)
    return {
        "outcome": str(outcome),
        "answer": answer,
        "strict_correct": strict is Outcome.CORRECT,
    }


async def run(
    client: OllamaClient,
    lab: RetrievalLab,
    split: str,
    conditions: Sequence[str],
    sample_size: int,
    output: Path,
    max_minutes: float,
) -> bool:
    """Run the missing (condition, question) pairs. Returns whether everything is complete."""
    questions = sample_questions(load_questions(lab.raw_dir, split), sample_size)
    done = {(record["condition"], record["question_id"]) for record in read_records(output)}
    builder = PromptBuilder(lab, questions)
    deadline = time.monotonic() + max_minutes * 60
    output.parent.mkdir(parents=True, exist_ok=True)

    warm = False
    for key in conditions:
        condition = CONDITIONS[key]
        if all((key, question.question_id) in done for question in questions):
            continue
        prompts = builder.build(condition)
        for number, (question, prompt) in enumerate(zip(questions, prompts, strict=True), start=1):
            if (key, question.question_id) in done:
                continue
            if time.monotonic() > deadline:
                logger.info("time limit reached; run the same command again to continue")
                return False
            if not warm:
                # The first call loads the model and would distort the latency figures.
                async for _ in client.chat([{"role": "user", "content": "Reply with OK."}]):
                    pass
                warm = True
            record = {
                "condition": key,
                "question_id": question.question_id,
                "question": question.text,
                "reference": question.executed_answer,
                "written_reference": question.written_answer,
                "pages": list(prompt.page_ids),
                "gold_in_context": question.page_id in prompt.page_ids,
                **await ask(client, prompt, condition),
            }
            record.update(judge(record, question))
            with output.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            logger.info(
                "%s %d/%d %s: %s (%s) %.1f s",
                key, number, len(questions), question.question_id, record["outcome"],
                record["answer"], record["seconds"],
            )  # fmt: skip
    return True
