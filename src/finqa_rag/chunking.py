"""Split a filing page into index units that keep the table whole.

A page yields one table unit (caption, header and every row) and a few text units made of
whole sentences. Units are only what is searched: each one carries the id of its parent page,
and generation always receives the page's table intact.
"""

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Literal

from finqa_rag.data.finqa import Page

UnitKind = Literal["table", "text"]


@dataclass(frozen=True, slots=True)
class Unit:
    unit_id: str
    page_id: str
    kind: UnitKind
    text: str


@dataclass(frozen=True, slots=True)
class ChunkingConfig:
    max_words: int = 200
    overlap_sentences: int = 1
    #: Longest table caption taken from the sentence that precedes the table.
    caption_words: int = 40
    #: Prefix every unit with the ticker and year of its filing.
    filing_header: bool = True


def table_lines(table: Sequence[Sequence[str]]) -> list[str]:
    """One line per row, first the header: ``label | value | value``."""
    return [" | ".join(row) for row in table]


def markdown_table(table: Sequence[Sequence[str]]) -> str:
    """Render the table as GitHub-flavoured Markdown, padding short rows."""
    if not table:
        return ""
    width = max(len(row) for row in table)
    rows = [[cell.replace("|", "\\|") for cell in row] + [""] * (width - len(row)) for row in table]
    lines = ["| " + " | ".join(row) + " |" for row in rows]
    lines.insert(1, "|" + " --- |" * width)
    return "\n".join(lines)


def sentence_windows(
    sentences: Sequence[str], max_words: int, overlap: int
) -> Iterator[tuple[str, ...]]:
    """Group whole sentences up to ``max_words``; a longer sentence stays alone and uncut."""
    if overlap < 0 or max_words <= 0:
        raise ValueError("max_words must be positive and overlap must not be negative")
    lengths = [len(sentence.split()) for sentence in sentences]
    start = 0
    while start < len(sentences):
        end, words = start + 1, lengths[start]
        while end < len(sentences) and words + lengths[end] <= max_words:
            words += lengths[end]
            end += 1
        yield tuple(sentences[start:end])
        if end == len(sentences):
            return
        start = max(end - overlap, start + 1)


def table_caption(page: Page, max_words: int) -> str:
    """Last words before the table, which usually introduce it."""
    if not page.before:
        return ""
    return " ".join(page.before[-1].split()[-max_words:])


def chunk_page(page: Page, config: ChunkingConfig | None = None) -> list[Unit]:
    config = config or ChunkingConfig()
    header = f"{page.ticker} {page.year} " if config.filing_header else ""
    units: list[Unit] = []
    if page.table:
        parts = [table_caption(page, config.caption_words), *table_lines(page.table)]
        text = header + "\n".join(part for part in parts if part)
        units.append(Unit(f"{page.page_id}#table", page.page_id, "table", text))
    # The two text blocks are windowed separately: the table sits between them.
    windows = [
        window
        for block in (page.before, page.after)
        for window in sentence_windows(block, config.max_words, config.overlap_sentences)
    ]
    units.extend(
        Unit(f"{page.page_id}#text{n}", page.page_id, "text", header + " ".join(window))
        for n, window in enumerate(windows)
    )
    return units
