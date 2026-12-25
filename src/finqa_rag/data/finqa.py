"""FinQA records as filing pages and questions.

FinQA stores one record per question and repeats the whole filing page in each of them. Here
the page is the document: it is kept once, and every question points to it.
"""

import json
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from finqa_rag.data.units import PLAIN, stated_units

SPLITS = ("train", "dev", "test")

_TAG = re.compile(r"</?(?:i|b|sup|sub)>", re.IGNORECASE)
_SPACES = re.compile(r"\s+")
_ESCAPED_NEWLINE = re.compile(r"\\+n")
_SPACE_BEFORE_PUNCTUATION = re.compile(r"\s+([,.;:%)\]])")
_SPACE_AFTER_OPENING = re.compile(r"([(\[$])\s+")


@dataclass(frozen=True, slots=True)
class Page:
    """One page of an annual report: text before the table, the table and text after it."""

    page_id: str
    before: tuple[str, ...]
    table: tuple[tuple[str, ...], ...]
    after: tuple[str, ...]
    split: str

    @property
    def ticker(self) -> str:
        return self.page_id.split("/")[0]

    @property
    def year(self) -> int:
        return int(self.page_id.split("/")[1])

    @property
    def number(self) -> int:
        match = re.search(r"page_(\d+)", self.page_id)
        return int(match.group(1)) if match else 0

    @property
    def title(self) -> str:
        return f"{self.ticker} {self.year} annual report, page {self.number}"

    @property
    def text(self) -> str:
        """All sentences and cells, for searches of words and not for display."""
        cells = (cell for row in self.table for cell in row)
        return " | ".join((*self.before, *cells, *self.after))


@dataclass(frozen=True, slots=True)
class Question:
    """A FinQA question with its reference answers and the page it was written from."""

    question_id: str
    page_id: str
    split: str
    text: str
    #: Result of executing the annotated program ("yes"/"no" for comparisons).
    executed_answer: float | str
    #: Answer string written by the annotator; empty for some questions.
    written_answer: str
    program: str
    evidence: tuple[str, ...] = field(default=())
    #: Factors of the units stated by the question or its page, such as 1e6 for "in millions".
    units: frozenset[float] = PLAIN


def page_id_of(question_id: str) -> str:
    """``ETR/2016/page_23.pdf-2`` -> ``ETR/2016/page_23.pdf``."""
    return question_id.rsplit("-", 1)[0]


def clean_text(text: str) -> str:
    """Undo the artefacts of FinQA's tokenised text that are unambiguous.

    The release replaces some Unicode characters by their code point, so an apostrophe reads
    ``2019s`` and quotes read ``201c``/``201d``. Dashes read ``2013``/``2014``, which cannot be
    told apart from years, and are left alone.
    """
    text = re.sub(r"\s+2019s\b", "'s", text)
    text = re.sub(r"\b201c\s*(?=\w)", '"', text)
    text = re.sub(r"\s*\b201d\b", '"', text)
    text = _SPACES.sub(" ", text).strip()
    text = _SPACE_BEFORE_PUNCTUATION.sub(r"\1", text)
    return _SPACE_AFTER_OPENING.sub(r"\1", text)


def clean_cell(cell: str) -> str:
    return _SPACES.sub(" ", _TAG.sub("", cell)).strip()


def parse_page(record: dict[str, Any], split: str) -> Page:
    # ``table_ori`` keeps the cells as printed. The normalised ``table`` merges header rows and
    # writes a nil dash as the figure 2014 (its code point), which corrupts the evidence.
    table = tuple(tuple(clean_cell(str(cell)) for cell in row) for row in record["table_ori"])
    return Page(
        page_id=page_id_of(record["id"]),
        before=tuple(t for s in record["pre_text"] if (t := clean_text(s)) and t != "."),
        table=tuple(row for row in table if any(row)),
        after=tuple(t for s in record["post_text"] if (t := clean_text(s)) and t != "."),
        split=split,
    )


def parse_question(record: dict[str, Any], split: str) -> Question:
    qa = record["qa"]
    executed = qa["exe_ans"]
    text = clean_text(_ESCAPED_NEWLINE.sub(" ", qa["question"]))
    return Question(
        question_id=record["id"],
        page_id=page_id_of(record["id"]),
        split=split,
        text=text,
        executed_answer=executed if isinstance(executed, str) else float(executed),
        written_answer=str(qa["answer"]).strip(),
        program=qa["program"],
        evidence=tuple(qa["gold_inds"]),
        units=stated_units(f"{text} | {parse_page(record, split).text}"),
    )


def read_split(raw_dir: Path, split: str) -> list[dict[str, Any]]:
    path = raw_dir / f"{split}.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing: run `finqa-rag download` first")
    records: list[dict[str, Any]] = json.loads(path.read_text(encoding="utf-8"))
    return records


def load_pages(raw_dir: Path, splits: Iterable[str] = SPLITS) -> list[Page]:
    """Distinct pages of the given splits, in file order."""
    pages: dict[str, Page] = {}
    for split in splits:
        for record in read_split(raw_dir, split):
            page_id = page_id_of(record["id"])
            if page_id not in pages:
                pages[page_id] = parse_page(record, split)
    return list(pages.values())


def load_questions(raw_dir: Path, split: str) -> list[Question]:
    return [parse_question(record, split) for record in read_split(raw_dir, split)]
