"""Turn retrieved pages into the numbered excerpts that the model reads."""

from collections.abc import Sequence

from finqa_rag.chunking import markdown_table
from finqa_rag.data.finqa import Page


def format_page_body(page: Page) -> str:
    """Text before the table, the whole table and the text after it."""
    parts = (" ".join(page.before), markdown_table(page.table), " ".join(page.after))
    return "\n\n".join(part for part in parts if part)


def format_page(page: Page, number: int) -> str:
    """A whole page as one numbered excerpt. The table is never cut."""
    return f"### [{number}] {page.title}\n\n{format_page_body(page)}"


def format_context(pages: Sequence[Page]) -> str:
    if not pages:
        return "No excerpt was found."
    return "\n\n".join(format_page(page, number) for number, page in enumerate(pages, start=1))
