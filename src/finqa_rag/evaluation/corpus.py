"""Facts about the corpus that explain the design: duplicates, cut tables and label noise."""

from collections import Counter
from pathlib import Path
from typing import Any

from finqa_rag.data.finqa import SPLITS, Question, load_pages, load_questions
from finqa_rag.evaluation.numeric import matches, parse_quantity
from finqa_rag.evaluation.original import CHARACTER_LIMIT, load_documents


def references_agree(question: Question) -> bool:
    """Whether the annotator's answer matches the result of the annotated program."""
    if isinstance(question.executed_answer, str):
        return question.written_answer.lower() == question.executed_answer.lower()
    written = parse_quantity(question.written_answer)
    return written is not None and matches(
        written,
        question.executed_answer,
        units=question.units,
        percentage=True,
        ignore_sign=False,
    )


def describe_corpus(raw_dir: Path) -> dict[str, Any]:
    pages = load_pages(raw_dir)
    questions = {split: load_questions(raw_dir, split) for split in SPLITS}
    documents = load_documents(raw_dir)
    table_starts, table_ends = {}, {}
    for document in documents:
        table_starts[document.page_id] = document.text.index("Financial table:")
        table_ends[document.page_id] = document.text.index("\n\nAdditional report context:")

    test = questions["test"]
    need_table = [q for q in test if any(item.startswith("table") for item in q.evidence)]
    return {
        "pages": len(pages),
        "companies": len({page.ticker for page in pages}),
        "annual_reports": len({(page.ticker, page.year) for page in pages}),
        "report_years": [min(page.year for page in pages), max(page.year for page in pages)],
        "questions": {split: len(items) for split, items in questions.items()},
        "pages_per_split": dict(Counter(page.split for page in pages)),
        "original_cut": {
            "characters": CHARACTER_LIMIT,
            "test_questions_with_table_evidence": len(need_table),
            "table_removed_completely": sum(
                table_starts[q.page_id] >= CHARACTER_LIMIT for q in need_table
            ),
            "table_not_whole": sum(table_ends[q.page_id] > CHARACTER_LIMIT for q in need_table),
        },
        "test_questions_whose_two_references_disagree": sum(not references_agree(q) for q in test),
    }
