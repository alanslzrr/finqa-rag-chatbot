"""The documents must quote the figures of the stored results."""

import re
from pathlib import Path

import pytest

from finqa_rag.evaluation.readme import (
    _answers,
    fill,
    load_json,
    replace_section,
    sections,
)

ROOT = Path(__file__).parents[1]
RESULTS = ROOT / "results"


def test_the_readme_matches_the_stored_results() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert fill(readme, sections(RESULTS)) == readme, "run `finqa-rag report`"


def test_the_readme_quotes_no_result_outside_the_generated_sections() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    written = re.sub(r"<!-- (\S+):start -->.*?<!-- \1:end -->", "", readme, flags=re.DOTALL)
    assert not re.findall(r"\d+(?:\.\d+)? %|\d of the \d", written)


def test_other_documents_quote_the_corpus_counts() -> None:
    corpus = load_json(RESULTS / "corpus.json")
    questions = corpus["questions"]
    method = (ROOT / "docs" / "evaluation.md").read_text(encoding="utf-8")
    assert f"{sum(questions.values()):,} questions" in method
    assert f"{corpus['pages']:,} distinct pages" in method
    assert (
        f"{questions['train']:,} in train, {questions['dev']} in dev and {questions['test']:,} "
        "in test"
    ) in method
    welcome = (ROOT / "src" / "finqa_rag" / "ui" / "chainlit.md").read_text(encoding="utf-8")
    first, last = corpus["report_years"]
    assert f"{corpus['pages']:,} pages from {corpus['companies']} US public companies" in welcome
    assert f"{first} to {last}" in welcome


def test_replace_section() -> None:
    text = "x\n<!-- t:start -->\nold\n<!-- t:end -->\ny"
    filled = "x\n<!-- t:start -->\nnew\n<!-- t:end -->\ny"
    assert replace_section(text, "t", "new") == filled
    assert replace_section(filled, "t", "new") == filled
    assert replace_section("x\n<!-- t:start -->\n<!-- t:end -->\ny", "t", "new") == filled
    with pytest.raises(ValueError, match="missing"):
        replace_section(text, "missing", "new")


def test_the_report_accepts_a_run_without_runner_or_memory() -> None:
    summary = load_json(RESULTS / "answers_test.json")
    del summary["environment"]["memory"]
    summary["generation"]["runner"] = None
    text = _answers(summary)
    assert "Ollama served the model, digest" in text
    assert f"on an {summary['environment']['machine']}." in text
