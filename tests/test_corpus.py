import pytest

from conftest import make_question
from finqa_rag.evaluation.corpus import references_agree
from finqa_rag.evaluation.original import CHARACTER_LIMIT, Document, format_prompt


@pytest.mark.parametrize(
    ("executed", "written", "agree"),
    [
        (0.12574, "12.6%", True),
        (5929.17, "73.7%", False),
        (94.0, "", False),
        ("yes", "Yes", True),
        ("no", "yes", False),
    ],
)
def test_references_agree(executed: float | str, written: str, agree: bool) -> None:
    assert references_agree(make_question(executed, written)) is agree


def test_original_prompt_cuts_the_document_before_the_table() -> None:
    text = "a" * CHARACTER_LIMIT + "Financial table:\n2016: 5829"
    prompt = format_prompt("q?", [Document("X/2016/page_1.pdf-1", "X/2016/page_1.pdf", text)])
    assert "5829" not in prompt
    assert "[... document truncated]" in prompt
