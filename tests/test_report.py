import json
from pathlib import Path
from typing import Any

import pytest

from conftest import make_question
from finqa_rag.evaluation.answers import judge, sample_questions
from finqa_rag.evaluation.report import (
    answer_table,
    comparison_table,
    error_table,
    failure_table,
    replace_section,
    summarise_answers,
)

QUESTIONS = [make_question(94, "94", question_id=f"ETR/2016/page_{n}.pdf-1") for n in range(4)]


def record(condition: str, number: int, response: str, **overrides: Any) -> dict[str, Any]:
    return {
        "condition": condition,
        "question_id": QUESTIONS[number].question_id,
        "gold_in_context": True,
        "response": response,
        "tools": [],
        "model_seconds": float(number),
        "prompt_tokens": 100,
        # A stale score must be replaced by the current rules.
        "outcome": "wrong",
        **overrides,
    }


def write(path: Path, records: list[dict[str, Any]]) -> Path:
    path.write_text("".join(json.dumps(item) + "\n" for item in records))
    return path


def test_summary_rescores_and_separates_missing_evidence(tmp_path: Path) -> None:
    records = [
        record("retrieved", 0, "Final answer: 94"),
        record("retrieved", 1, "Final answer: 12"),
        record("retrieved", 2, "Final answer: not found", gold_in_context=False),
        record("retrieved", 3, "Final answer: 7", gold_in_context=False),
        record("original", 0, "Final answer: 1"),
        record("original", 1, "Final answer: 1"),
    ]
    summary = summarise_answers(write(tmp_path / "a.jsonl", records), QUESTIONS)
    row = summary["conditions"]["retrieved"]
    assert row["outcomes"] == {"abstained": 1, "correct": 1, "wrong": 2}
    assert row["accuracy"]["mean"] == 0.25
    assert row["gold_page_in_context"] == {"questions": 2, "accuracy": 0.5, "abstention": 0.0}
    assert row["gold_page_missing"] == {"questions": 2, "accuracy": 0.0, "abstention": 0.5}
    assert [item["mean"] for item in summary["comparisons"]] == [0.5]
    assert summary["comparisons"][0]["questions"] == 2
    assert "Hybrid top 3" in answer_table(summary)
    assert "+50.0" in comparison_table(summary)


def test_failed_calls_count_as_not_correct(tmp_path: Path) -> None:
    failed = record("retrieved", 1, "")
    failed.pop("response")
    records = [record("retrieved", 0, "Final answer: 94"), {**failed, "error": "ModelTimeoutError"}]
    row = summarise_answers(write(tmp_path / "a.jsonl", records), QUESTIONS)["conditions"]
    assert row["retrieved"]["accuracy"]["mean"] == 0.5
    assert row["retrieved"]["outcomes"] == {"correct": 1, "error": 1}


def test_judge_reads_the_response_only() -> None:
    assert judge({"response": "Final answer: 94"}, QUESTIONS[0])["outcome"] == "correct"


def test_sample_is_seeded_and_nested() -> None:
    assert sample_questions(QUESTIONS, 3, seed=1) == sample_questions(QUESTIONS[::-1], 3, seed=1)
    assert sample_questions(QUESTIONS, 2, seed=1) == sample_questions(QUESTIONS, 3, seed=1)[:2]


def test_error_table_orders_by_count() -> None:
    analysis = {
        "categories": {"a": "Cause A", "b": "Cause B"},
        "cases": [
            {"question_id": question_id, "category": category}
            for question_id, category in (("q1", "b"), ("q2", "a"), ("q3", "b"))
        ],
    }
    rows = error_table("Cause", analysis, ["q3", "q2", "q1"]).splitlines()
    assert rows[2:] == ["| Cause B | 2 |", "| Cause A | 1 |"]
    with pytest.raises(ValueError, match="q4"):
        error_table("Cause", analysis, ["q1", "q2", "q3", "q4"])


def test_failures_are_attributed_to_the_stage_that_caused_them(tmp_path: Path) -> None:
    records = [
        *(record("gold-page", number, "Final answer: 94") for number in (0, 1, 3)),
        record("gold-page", 2, "Final answer: 5"),
        record("retrieved", 0, "Final answer: not found", gold_in_context=False),
        record("retrieved", 1, "Final answer: 12"),
        record("retrieved", 2, "Final answer: 5"),
        record("retrieved", 3, "Final answer: 94"),
    ]
    summary = summarise_answers(write(tmp_path / "a.jsonl", records), QUESTIONS)
    assert summary["gold_page_failures"] == [QUESTIONS[2].question_id]
    assert summary["retrieved_failures"] == {
        "page_missing": {"abstained": [QUESTIONS[0].question_id], "wrong": []},
        "fails_with_gold_page": {"abstained": [], "wrong": [QUESTIONS[2].question_id]},
        "lost_among_pages": {"abstained": [], "wrong": [QUESTIONS[1].question_id]},
    }
    assert failure_table(summary).count("\n") == 4


def test_replace_section() -> None:
    text = "x\n<!-- t:start -->\nold\n<!-- t:end -->\ny"
    filled = "x\n<!-- t:start -->\nnew\n<!-- t:end -->\ny"
    assert replace_section(text, "t", "new") == filled
    assert replace_section(filled, "t", "new") == filled
    assert replace_section("x\n<!-- t:start -->\n<!-- t:end -->\ny", "t", "new") == filled
    with pytest.raises(ValueError, match="missing"):
        replace_section(text, "missing", "new")
