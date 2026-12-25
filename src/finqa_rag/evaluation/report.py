"""Turn stored results into summaries, tables and the chart.

Ranks and responses are scored again from the stored files, so the summaries always reflect the
current rules.
"""

import json
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from finqa_rag.data.finqa import Question, page_id_of
from finqa_rag.evaluation.answers import judge, read_records
from finqa_rag.evaluation.conditions import CONDITIONS, TEST_CONDITIONS
from finqa_rag.evaluation.metrics import DECIMALS, RECALL_CUTOFFS, bootstrap, summarise_ranks

#: (label, condition, reference condition): differences on the same questions.
COMPARISONS = (
    (
        "Whole page instead of the 1,500-character cut, gold page given",
        "gold-page",
        "gold-page-cut",
    ),
    ("New pipeline instead of the original", "retrieved", "original"),
    ("Company given instead of open search", "retrieved-company", "retrieved"),
    ("Calculator offered instead of withheld", "gold-page", "gold-page-no-calculator"),
)

#: Where the retrieved condition loses a question, told apart by the gold-page condition.
FAILURE_STAGES = {
    "page_missing": "Gold page not among the three retrieved",
    "fails_with_gold_page": "Gold page retrieved, also failed when it is the only page",
    "lost_among_pages": "Gold page retrieved, correct when it is the only page",
}


def _share(flags: Sequence[bool]) -> float | None:
    return round(sum(flags) / len(flags), DECIMALS) if flags else None


def rescore_retrieval(summary: dict[str, Any], ranks: Path) -> dict[str, Any]:
    """Compute recall and MRR of every row again from the stored rank of each question."""
    records = read_records(ranks)
    pages = [page_id_of(record["question_id"]) for record in records]
    rows = [
        {**row, **summarise_ranks([record["ranks"][row["key"]] for record in records], pages)}
        for row in summary["rows"]
    ]
    return {**summary, "questions": len(records), "rows": rows}


def summarise_condition(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    outcomes = Counter(record["outcome"] for record in records)
    groups = [page_id_of(record["question_id"]) for record in records]
    correct = [record["outcome"] == "correct" for record in records]
    abstained = [record["outcome"] == "abstained" for record in records]
    with_gold = [record for record in records if record["gold_in_context"]]
    without_gold = [record for record in records if not record["gold_in_context"]]
    seconds = [record["model_seconds"] for record in records if "error" not in record]
    wrong = [record for record in records if record["outcome"] == "wrong"]
    return {
        "questions": len(records),
        "outcomes": dict(sorted(outcomes.items())),
        "accuracy": bootstrap(correct, groups=groups).as_dict(),
        "strict_accuracy": _share([bool(record["strict_correct"]) for record in records]),
        "abstention": bootstrap(abstained, groups=groups).as_dict(),
        "gold_page_in_context": {
            "questions": len(with_gold),
            "accuracy": _share([record["outcome"] == "correct" for record in with_gold]),
            "abstention": _share([record["outcome"] == "abstained" for record in with_gold]),
        },
        "gold_page_missing": {
            "questions": len(without_gold),
            "accuracy": _share([record["outcome"] == "correct" for record in without_gold]),
            "abstention": _share([record["outcome"] == "abstained" for record in without_gold]),
        },
        "latency_seconds": {
            "median": round(float(np.median(seconds)), 1),
            "p95": round(float(np.percentile(seconds, 95)), 1),
        },
        "median_prompt_tokens": int(
            np.median([record.get("prompt_tokens", 0) for record in records])
        ),
        "used_calculator": _share([_used(record, "calculate") for record in records]),
        "called_quote_tool": _share(
            [_used(record, "get_live_stock_snapshot") for record in records]
        ),
        "calculation_with_unprinted_operand": _share(
            [
                bool(record.get("unprinted_operands"))
                for record in records
                if _used(record, "calculate")
            ]
        ),
        "wrong_figures": {
            "questions": len(wrong),
            "with_unprinted_operand": sum(bool(r.get("unprinted_operands")) for r in wrong),
        },
    }


def _used(record: dict[str, Any], tool: str) -> bool:
    return any(call["name"] == tool for call in record.get("tools", []))


def compare(
    records: dict[str, dict[str, dict[str, Any]]], condition: str, reference: str
) -> dict[str, Any]:
    """Paired difference in accuracy with a bootstrap interval over pages."""
    shared = sorted(records[condition].keys() & records[reference].keys())
    differences = [
        float(records[condition][key]["outcome"] == "correct")
        - float(records[reference][key]["outcome"] == "correct")
        for key in shared
    ]
    return {
        "condition": condition,
        "reference": reference,
        "questions": len(shared),
        "correct_only_in_condition": differences.count(1.0),
        "correct_only_in_reference": differences.count(-1.0),
        **bootstrap(differences, groups=[page_id_of(key) for key in shared]).as_dict(),
    }


def _failed(records: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    return [record for _, record in sorted(records.items()) if record["outcome"] != "correct"]


def _correct(records: dict[str, dict[str, Any]]) -> list[str]:
    return [key for key, record in sorted(records.items()) if record["outcome"] == "correct"]


def attribute_failures(
    records: dict[str, dict[str, dict[str, Any]]],
) -> dict[str, dict[str, list[str]]]:
    """List abstentions and other failures of ``retrieved`` by the stage that caused them."""
    alone = {record["question_id"] for record in _failed(records["gold-page"])}
    stages: dict[str, dict[str, list[str]]] = {
        stage: {"abstained": [], "wrong": []} for stage in FAILURE_STAGES
    }
    for record in _failed(records["retrieved"]):
        if not record["gold_in_context"]:
            stage = "page_missing"
        elif record["question_id"] in alone:
            stage = "fails_with_gold_page"
        else:
            stage = "lost_among_pages"
        outcome = "abstained" if record["outcome"] == "abstained" else "wrong"
        stages[stage][outcome].append(record["question_id"])
    return stages


def rescore_answers(path: Path, questions: Sequence[Question]) -> list[dict[str, Any]]:
    """Score every stored response again and update the outcome stored beside it."""
    by_id = {question.question_id: question for question in questions}
    records = read_records(path)
    for record in records:
        record.update(judge(record, by_id[record["question_id"]]))
    lines = (json.dumps(record, ensure_ascii=False) + "\n" for record in records)
    path.write_text("".join(lines), encoding="utf-8")
    return records


def summarise_answers(scored: Sequence[dict[str, Any]]) -> dict[str, Any]:
    records: dict[str, dict[str, dict[str, Any]]] = {}
    for record in scored:
        records.setdefault(record["condition"], {})[record["question_id"]] = record
    present = [key for key in CONDITIONS if key in records]
    both = "gold-page" in records and "retrieved" in records
    return {
        "conditions": {
            key: {
                "description": CONDITIONS[key].description,
                **summarise_condition(list(records[key].values())),
            }
            for key in present
        },
        "comparisons": [
            {"description": label, **compare(records, condition, reference)}
            for label, condition, reference in COMPARISONS
            if condition in records and reference in records
        ],
        "retrieved_failures": attribute_failures(records) if both else {},
        "gold_page_failures": [
            record["question_id"] for record in _failed(records.get("gold-page", {}))
        ],
        "correct_without_gold_page": _correct(records.get("absent", {})),
    }


def _percent(value: float | None) -> str:
    return "n/a" if value is None else f"{100 * value:.1f}"


def _interval(estimate: dict[str, float]) -> str:
    return (
        f"{100 * estimate['mean']:.1f} ({100 * estimate['low']:.1f}-{100 * estimate['high']:.1f})"
    )


def _table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    alignment = ["---", *["---:"] * (len(header) - 1)]
    return "\n".join("| " + " | ".join(cells) + " |" for cells in (header, alignment, *rows))


def retrieval_table(summary: dict[str, Any]) -> str:
    header = ("Retrieval", "Recall@1", "Recall@3", "Recall@5", "Recall@10", "MRR")
    rows = []
    for row in summary["rows"]:
        recalls = [_interval(row[f"recall@{cutoff}"]) for cutoff in RECALL_CUTOFFS]
        mrr = row["mrr"]
        rows.append(
            [
                row["description"],
                *recalls,
                f"{mrr['mean']:.3f} ({mrr['low']:.3f}-{mrr['high']:.3f})",
            ]
        )
    return _table(header, rows)


def answer_table(summary: dict[str, Any]) -> str:
    header = (
        "Context",
        "Accuracy",
        "Abstained",
        "Wrong",
        "Gold page in context",
        "Latency, median / p95",
    )
    rows = []
    for key in TEST_CONDITIONS:
        row = summary["conditions"].get(key)
        if row is None:
            continue
        other = 1 - row["accuracy"]["mean"] - row["abstention"]["mean"]
        latency = row["latency_seconds"]
        share = row["gold_page_in_context"]["questions"] / row["questions"]
        rows.append(
            [
                row["description"],
                _interval(row["accuracy"]),
                _percent(row["abstention"]["mean"]),
                _percent(other),
                f"{100 * share:.0f} %",
                f"{latency['median']:.1f} s / {latency['p95']:.1f} s",
            ]
        )
    return _table(header, rows)


def comparison_table(summary: dict[str, Any]) -> str:
    rows = [
        [
            row["description"],
            f"{100 * row['mean']:+.1f} ({100 * row['low']:+.1f} to {100 * row['high']:+.1f})",
        ]
        for row in summary["comparisons"]
    ]
    return _table(("Paired comparison, same questions", "Difference in accuracy, points"), rows)


def failure_table(summary: dict[str, Any]) -> str:
    rows = [
        [FAILURE_STAGES[stage], str(len(failed["abstained"])), str(len(failed["wrong"]))]
        for stage, failed in summary["retrieved_failures"].items()
    ]
    return _table(("Three retrieved pages, questions not answered", "Abstained", "Wrong"), rows)


def count_causes(analysis: dict[str, Any], questions: Sequence[str]) -> Counter[str]:
    """Cases of each category, after checking that exactly ``questions`` were classified."""
    classified = [case["question_id"] for case in analysis["cases"]]
    if sorted(classified) != sorted(questions):
        differing = sorted(set(classified) ^ set(questions))
        raise ValueError(f"error analysis does not match the stored answers: {differing}")
    return Counter(case["category"] for case in analysis["cases"])


def error_table(title: str, analysis: dict[str, Any], failures: Sequence[str]) -> str:
    """Count the causes assigned by reading each of the failures."""
    counts = count_causes(analysis, failures)
    order = {name: position for position, name in enumerate(analysis["categories"])}
    rows = [
        [analysis["categories"][name], str(count)]
        for name, count in sorted(counts.items(), key=lambda item: (-item[1], order[item[0]]))
    ]
    return _table((title, "Cases"), rows)


def draw_answers(summary: dict[str, Any], path: Path) -> None:
    """Share of correct, abstained and wrong answers in each condition."""
    import matplotlib as mpl

    mpl.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted, surface = "#191919", "#666666", "#ffffff"
    series = (
        ("Correct", "#257de0", surface),
        ("Abstained", "#d4d4d4", ink),
        ("Wrong", "#f47230", ink),
    )
    keys = [key for key in TEST_CONDITIONS if key in summary["conditions"]]
    figure, axis = plt.subplots(figsize=(9.6, 0.62 * len(keys) + 1.5), dpi=200)
    figure.patch.set_facecolor(surface)
    for position, key in enumerate(keys):
        row = summary["conditions"][key]
        correct, abstained = row["accuracy"]["mean"], row["abstention"]["mean"]
        left = 0.0
        shares = (correct, abstained, max(0.0, 1 - correct - abstained))
        for (_, color, text_color), share in zip(series, shares, strict=True):
            axis.barh(
                position, 100 * share, left=left, height=0.56,
                color=color, edgecolor=surface, linewidth=2,
            )  # fmt: skip
            if share >= 0.04:
                axis.text(
                    left + 50 * share, position, f"{100 * share:.1f}",
                    ha="center", va="center", fontsize=9.5, color=text_color,
                )  # fmt: skip
            left += 100 * share
    axis.set_yticks(range(len(keys)), [CONDITIONS[key].description for key in keys])
    axis.invert_yaxis()
    axis.set_xlim(0, 100)
    axis.set_xticks([])
    axis.tick_params(length=0, labelsize=10, labelcolor=ink)
    for spine in axis.spines.values():
        spine.set_visible(False)
    questions = summary["conditions"][keys[0]]["questions"]
    figure.suptitle(
        f"Answers of the local model on {questions} FinQA test questions, %",
        x=0.012, ha="left", fontsize=12.5, fontweight="bold", color=ink,
    )  # fmt: skip
    handles = [mpl.patches.Patch(color=color, label=label) for label, color, _ in series]
    legend = axis.legend(
        handles=handles, loc="lower left", bbox_to_anchor=(0, 1.0), ncols=3, frameon=False,
        fontsize=9.5, handlelength=1, handleheight=1, borderaxespad=0.2,
    )  # fmt: skip
    for text in legend.get_texts():
        text.set_color(muted)
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, facecolor=surface)
    plt.close(figure)
