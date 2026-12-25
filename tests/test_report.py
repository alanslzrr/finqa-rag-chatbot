import json
from pathlib import Path
from typing import Any

import pytest

from conftest import make_question
from finqa_rag.evaluation.answers import judge, read_records, sample_questions
from finqa_rag.evaluation.report import (
    answer_table,
    comparison_table,
    error_table,
    failure_table,
    rescore_answers,
    rescore_retrieval,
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


def summarise(path: Path, records: list[dict[str, Any]]) -> dict[str, Any]:
    return summarise_answers(rescore_answers(write(path, records), QUESTIONS))


def test_summary_rescores_and_separates_missing_evidence(tmp_path: Path) -> None:
    records = [
        record("retrieved", 0, "Final answer: 94"),
        record("retrieved", 1, "Final answer: 12"),
        record("retrieved", 2, "Final answer: not found", gold_in_context=False),
        record("retrieved", 3, "Final answer: 7", gold_in_context=False),
        record("original", 0, "Final answer: 1"),
        record("original", 1, "Final answer: 1"),
    ]
    summary = summarise(tmp_path / "a.jsonl", records)
    row = summary["conditions"]["retrieved"]
    assert row["outcomes"] == {"abstained": 1, "correct": 1, "wrong": 2}
    assert row["accuracy"]["mean"] == 0.25
    assert row["gold_page_in_context"] == {"questions": 2, "accuracy": 0.5, "abstention": 0.0}
    assert row["gold_page_missing"] == {"questions": 2, "accuracy": 0.0, "abstention": 0.5}
    assert [item["mean"] for item in summary["comparisons"]] == [0.5]
    assert summary["comparisons"][0]["questions"] == 2
    assert summary["comparisons"][0]["correct_only_in_condition"] == 1
    assert summary["comparisons"][0]["correct_only_in_reference"] == 0
    assert "Hybrid top 3" in answer_table(summary)
    assert "+50.0" in comparison_table(summary)


def test_rescoring_updates_the_stored_outcome_and_keeps_the_response(tmp_path: Path) -> None:
    path = write(tmp_path / "a.jsonl", [record("retrieved", 0, "Final answer: 94 — ok")])
    rescore_answers(path, QUESTIONS)
    stored = read_records(path)[0]
    assert (stored["outcome"], stored["strict_correct"]) == ("correct", True)
    assert stored["response"] == "Final answer: 94 — ok"
    first = path.read_bytes()
    rescore_answers(path, QUESTIONS)
    assert path.read_bytes() == first


def test_quoted_counts_come_from_the_records(tmp_path: Path) -> None:
    flagged = {"unprinted_operands": [5.0]}
    records = [
        record("absent", 0, "Final answer: 94", gold_in_context=False, **flagged),
        record("absent", 1, "Final answer: 7", gold_in_context=False, **flagged),
        record("absent", 2, "Final answer: 8", gold_in_context=False),
        record("absent", 3, "no final line", gold_in_context=False, **flagged),
    ]
    summary = summarise(tmp_path / "a.jsonl", records)
    assert summary["correct_without_gold_page"] == [QUESTIONS[0].question_id]
    # An answer without a final figure is not an answer with a wrong figure.
    assert summary["conditions"]["absent"]["wrong_figures"] == {
        "questions": 2,
        "with_unprinted_operand": 1,
    }


def test_retrieval_is_computed_from_the_stored_ranks(tmp_path: Path) -> None:
    ranks = [1, None, 4, 2]
    records = [
        {"question_id": question.question_id, "ranks": {"bm25": rank}}
        for question, rank in zip(QUESTIONS, ranks, strict=True)
    ]
    stale = {"questions": 9, "corpus_pages": 5, "rows": [{"key": "bm25", "mrr": {"mean": 0.9}}]}
    summary = rescore_retrieval(stale, write(tmp_path / "ranks.jsonl", records))
    assert (summary["questions"], summary["corpus_pages"]) == (4, 5)
    assert summary["rows"][0]["mrr"]["mean"] == 0.4375
    assert summary["rows"][0]["recall@3"]["mean"] == 0.5


def test_failed_calls_count_as_not_correct(tmp_path: Path) -> None:
    failed = record("retrieved", 1, "")
    failed.pop("response")
    records = [record("retrieved", 0, "Final answer: 94"), {**failed, "error": "ModelTimeoutError"}]
    row = summarise(tmp_path / "a.jsonl", records)["conditions"]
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
    summary = summarise(tmp_path / "a.jsonl", records)
    assert summary["gold_page_failures"] == [QUESTIONS[2].question_id]
    assert summary["retrieved_failures"] == {
        "page_missing": {"abstained": [QUESTIONS[0].question_id], "wrong": []},
        "fails_with_gold_page": {"abstained": [], "wrong": [QUESTIONS[2].question_id]},
        "lost_among_pages": {"abstained": [], "wrong": [QUESTIONS[1].question_id]},
    }
    assert failure_table(summary).count("\n") == 4
