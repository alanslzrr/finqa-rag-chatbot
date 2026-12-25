"""Fill the generated sections of the README from the files in ``results``.

Every measured figure of the README is in one of these sections, so none is typed by hand.
"""

import json
import re
from pathlib import Path
from typing import Any

from finqa_rag.evaluation.conditions import TEST_CONDITIONS
from finqa_rag.evaluation.report import (
    answer_table,
    comparison_table,
    count_causes,
    error_table,
    failure_table,
    retrieval_table,
)


def _percent(share: float) -> str:
    return f"{100 * share:.1f}"


def _corpus(corpus: dict[str, Any]) -> str:
    first, last = corpus["report_years"]
    return (
        f"The corpus has {corpus['pages']:,} distinct pages from {corpus['annual_reports']} annual "
        f"reports of {corpus['companies']} US public companies, from {first} to {last}."
    )


def _retrieval(summary: dict[str, Any]) -> str:
    recall = {row["key"]: _percent(row["recall@3"]["mean"]) for row in summary["rows"]}
    return f"""\
All {summary["questions"]:,} test questions, searched against the \
{summary["corpus_pages"]:,} pages of the three splits. Values are percentages (MRR is a fraction) \
with 95 % bootstrap intervals over pages.

{retrieval_table(summary)}

The hybrid index places the source page among the first three for {recall["hybrid"]} % of the \
questions, against {recall["original"]} % for the index of the original version. Many FinQA \
questions do not name the company they refer to. When it is given, the figure is \
{recall["hybrid-company"]} %."""


def _answers(summary: dict[str, Any]) -> str:
    conditions = [key for key in TEST_CONDITIONS if key in summary["conditions"]]
    questions = summary["conditions"][conditions[0]]["questions"]
    generation, machine = summary["generation"], summary["environment"]
    # The server does not always name its runner, and memory is only recorded on macOS.
    build = f"its {generation['runner'].upper()} build" if generation.get("runner") else "the model"
    memory = f" with {machine['memory']} of memory" if machine.get("memory") else ""
    return f"""\
The same {questions} test questions, chosen at random with a fixed seed, were asked in \
{len(conditions)} conditions to `{generation["model"]}`. Ollama served \
{build}, digest `{generation["digest"][:12]}`. An answer is correct when it is within 1 % of the \
FinQA reference or equals it after rounding. *Wrong* includes answers that neither give a final \
figure nor decline to answer. The *gold page* is the page from which the question was written. \
Latency is the time the model needed on an {machine["machine"]}{memory}.

{answer_table(summary)}"""


def _findings(
    test: dict[str, Any], dev: dict[str, Any], corpus: dict[str, Any], analysis: dict[str, Any]
) -> str:
    correct, abstained, wrong = {}, {}, {}
    for key, row in test["conditions"].items():
        accuracy, abstention = row["accuracy"]["mean"], row["abstention"]["mean"]
        correct[key], abstained[key] = _percent(accuracy), _percent(abstention)
        wrong[key] = _percent(1 - accuracy - abstention)
    cut = corpus["original_cut"]
    without_page = test["correct_without_gold_page"]
    causes = count_causes(analysis["correct_without_gold_page"], without_page)
    same = causes["same_figures"]
    calculator = next(row for row in dev["comparisons"] if row["condition"] == "gold-page")
    offered, withheld = (
        dev["conditions"][calculator[side]]["outcomes"]["correct"]
        for side in ("condition", "reference")
    )
    gained = calculator["correct_only_in_condition"]
    lost = calculator["correct_only_in_reference"]
    return f"""\
- **Cutting the page is the largest loss.** With the same gold page, accuracy is \
{correct["gold-page"]} % when the model reads it whole and {correct["gold-page-cut"]} % when it \
reads the 1,500-character extract used by the original version. In the whole test split that cut \
removes the table completely in {cut["table_removed_completely"]} of the \
{cut["test_questions_with_table_evidence"]} questions whose evidence is in a table \
([`results/corpus.json`](results/corpus.json)).
- **The new pipeline answers more questions, and also gives more wrong answers.** It is correct in \
{correct["retrieved"]} % of the cases against {correct["original"]} %. The original abstains in \
{abstained["original"]} %, so its share of wrong answers is lower: {wrong["original"]} % against \
{wrong["retrieved"]} %.
- **Abstention is unreliable.** When the gold page is removed from the search, the assistant \
reports that the answer is not found in {abstained["absent"]} % of the cases and gives a wrong one \
in {wrong["absent"]} %. The other {correct["absent"]} % are correct. In {same} of those \
{len(without_page)} cases another page prints the same figures; in the other \
{len(without_page) - same} the result agrees although the figures are different \
([`results/error_analysis.json`](results/error_analysis.json)).
- **The calculator made little difference to accuracy.** On {calculator["questions"]} dev \
questions with the gold page, {offered} answers were correct with it and {withheld} without it, \
using a prompt that does not mention it. The outcome changed in {gained + lost} questions, too few \
to separate the two: {gained} were correct only with the calculator and {lost} only without it \
([`results/answers_dev.json`](results/answers_dev.json)). It is kept because it shows the operands \
of each result."""


def _operand_check(test: dict[str, Any]) -> str:
    wrong = test["conditions"]["retrieved"]["wrong_figures"]
    return (
        "The operand check of the interface is a weak signal of these errors: in the three-page "
        f"condition it flagged {wrong['with_unprinted_operand']} of the {wrong['questions']} "
        "answers with a wrong figure."
    )


def load_json(path: Path) -> dict[str, Any]:
    value: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return value


def sections(results: Path) -> dict[str, str]:
    """Text of every generated section, from the stored summaries."""
    corpus, retrieval, test, dev, analysis = (
        load_json(results / f"{name}.json")
        for name in ("corpus", "retrieval_test", "answers_test", "answers_dev", "error_analysis")
    )
    lost = test["retrieved_failures"]["lost_among_pages"]
    return {
        "corpus": _corpus(corpus),
        "retrieval": _retrieval(retrieval),
        "answers": _answers(test),
        "comparisons": comparison_table(test),
        "findings": _findings(test, dev, corpus, analysis),
        "failures": failure_table(test),
        "lost": error_table(
            "Correct with the gold page alone, not answered with three pages",
            analysis["lost_among_pages"],
            [*lost["abstained"], *lost["wrong"]],
        ),
        "errors": error_table(
            "Gold page given, cause of the failure",
            analysis["gold_page"],
            test["gold_page_failures"],
        ),
        "operand-check": _operand_check(test),
    }


def replace_section(text: str, name: str, content: str) -> str:
    """Replace what is between ``<!-- name:start -->`` and ``<!-- name:end -->``."""
    pattern = re.compile(rf"(<!-- {name}:start -->\n).*?(<!-- {name}:end -->)", re.DOTALL)
    updated, count = pattern.subn(lambda match: f"{match[1]}{content}\n{match[2]}", text)
    if count != 1:
        raise ValueError(f"expected one section called {name}, found {count}")
    return updated


def fill(text: str, contents: dict[str, str]) -> str:
    for name, content in contents.items():
        text = replace_section(text, name, content)
    return text
