import pytest

from conftest import make_question
from finqa_rag.evaluation.numeric import (
    STRICT_TOLERANCE,
    Outcome,
    final_answer_text,
    parse_quantity,
    score,
)


@pytest.mark.parametrize(
    ("text", "value", "percent", "scale"),
    [
        ("$5,829 million", 5829, False, 1e6),
        ("-13.4%", -13.4, True, 1),
        ("(32)", -32, False, 1),
        ("-$1.2 billion", -1.2, False, 1e9),
        ("$-94", -94, False, 1),
        ("\u22120.5 percent", -0.5, True, 1),
        (".25", 0.25, False, 1),
        ("3.5 percentage points", 3.5, False, 1),
        ("12 months", 12, False, 1),
        ("40 basis points", 40, False, 1),
        ("$2.5M", 2.5, False, 1e6),
    ],
)
def test_parse_quantity(text: str, value: float, percent: bool, scale: float) -> None:
    quantity = parse_quantity(text)
    assert quantity is not None
    assert (quantity.value, quantity.percent, quantity.scale) == (value, percent, scale)


def test_parse_quantity_without_number() -> None:
    assert parse_quantity("unknown") is None


@pytest.mark.parametrize(
    ("response", "answer"),
    [
        ("Final answer: 12.6%", "12.6%"),
        ("**Final answer:** 12.6%", "12.6%"),
        ("**Final answer: 12.6%**", "12.6%"),
        ("Final answer: 1\ntext\nfinal answer: 2", "2"),
        ("Final answer: 94 / 5735 = 1.64%", "1.64%"),
        ("Final answer: \\$94", "$94"),
        ("no such line", None),
    ],
)
def test_final_answer_text(response: str, answer: str | None) -> None:
    assert final_answer_text(response) == answer


MILLIONS = frozenset({1e6})


def outcome(
    answer: str,
    executed: float | str,
    written: str = "",
    text: str = "what was it?",
    units: frozenset[float] = MILLIONS,
) -> Outcome:
    question = make_question(executed, written, text=text, units=units)
    return score(f"Final answer: {answer}", question)[0]


@pytest.mark.parametrize(
    ("answer", "executed", "written"),
    [
        ("12.57%", 0.12574, "12.6%"),  # fraction in the program, percentage in the answer
        ("0.1257", 0.12574, "12.6%"),  # fraction in both
        ("12.6", 0.12574, "12.6%"),  # percent mark missing, but the reference is a percentage
        ("24.69%", 24.69136, "24.69%"),  # the program multiplies by 100
        ("8%", 0.07721, "8%"),  # matches the rounded string of the annotator
        ("73.7%", 5929.17, "73.7%"),  # wrong program, right annotator
        ("1.1%", 0.01149, ""),  # correctly rounded to the printed decimals
        ("$1.2 billion", 1200, "1200"),  # the filing reports millions
        ("$94 million", 94, "94"),
        ("5,829", 5829, "5829"),
        ("-19", -19, "-19"),
        ("0", 0, "0"),
    ],
)
def test_correct(answer: str, executed: float, written: str) -> None:
    assert outcome(answer, executed, written) is Outcome.CORRECT


@pytest.mark.parametrize(
    ("answer", "executed", "written"),
    [
        ("12.0%", 0.12574, "12.6%"),
        ("12.6", 0.126, "0.126"),  # factor of 100 without any percentage
        ("1200", 1.2, "1.2"),  # factor of 1000 without a scale word
        ("5,900", 5829, "5829"),
        ("19", -19, "-19"),  # the question does not state a direction
        ("1%", 0.0149, ""),  # one significant digit is not enough to accept rounding
        ("0", 0.05, "5%"),
        ("8", 9119, "9119"),
    ],
)
def test_wrong(answer: str, executed: float, written: str) -> None:
    assert outcome(answer, executed, written) is Outcome.WRONG


@pytest.mark.parametrize(
    ("answer", "units", "expected"),
    [
        ("$40,264 thousand", {1e3}, Outcome.CORRECT),
        ("40.26 million", {1e3}, Outcome.CORRECT),
        ("0.04 billion", {1e3}, Outcome.CORRECT),  # 40,000 thousand is within 1 %
        ("0.04 million", {1e3}, Outcome.WRONG),
        ("40264 million", {1e3}, Outcome.WRONG),
        ("40.26 billion", {1e3}, Outcome.WRONG),
        ("40.26 billion", {1e6}, Outcome.CORRECT),
        ("0.04 million", {1e6}, Outcome.WRONG),
        ("40264 thousand", {1e6}, Outcome.WRONG),
        ("40.26 thousand", {1.0}, Outcome.CORRECT),  # no unit is stated: plain figures
        ("40.26 million", {1.0}, Outcome.WRONG),
        ("40.26 million", {1e3, 1e6}, Outcome.CORRECT),  # one of two stated units fits
        ("40264", {1e3}, Outcome.CORRECT),  # a bare number is compared as it is
    ],
)
def test_a_scale_word_must_fit_a_stated_unit(
    answer: str, units: set[float], expected: Outcome
) -> None:
    assert outcome(answer, 40264, "40264", units=frozenset(units)) is expected


def test_a_written_answer_with_its_own_scale_is_a_plain_amount() -> None:
    thousands = frozenset({1e3})
    assert outcome("$7.989 million", 7989, "$ 7989 thousand", units=thousands) is Outcome.CORRECT
    assert outcome("$7.989 billion", 7989, "$ 7989 thousand", units=thousands) is Outcome.WRONG


def test_sign_is_ignored_only_when_the_question_states_the_direction() -> None:
    text = "what was the percentage decrease in revenue?"
    assert outcome("13.4%", -0.13377, "-13.3%", text) is Outcome.CORRECT
    assert outcome("13.4%", -0.13377, "-13.3%", "what was the change?") is Outcome.WRONG


def test_strict_tolerance_is_narrower() -> None:
    question = make_question(9119, "9119", text="what was the change?")
    assert score("Final answer: 9180", question)[0] is Outcome.CORRECT
    assert score("Final answer: 9180", question, STRICT_TOLERANCE)[0] is Outcome.WRONG


@pytest.mark.parametrize(
    ("answer", "expected"),
    [("Yes", Outcome.CORRECT), ("no", Outcome.WRONG), ("5%", Outcome.UNPARSED)],
)
def test_yes_no(answer: str, expected: Outcome) -> None:
    assert outcome(answer, "yes", "yes") is expected


@pytest.mark.parametrize(
    "response",
    [
        "Final answer: not found",
        "Final answer: Not found in the excerpts",
        "I do not have enough information in the provided documents to answer this question.",
        "Final answer: N/A",
        "Final answer: cannot be determined",
    ],
)
def test_abstention(response: str) -> None:
    assert score(response, make_question())[0] is Outcome.ABSTAINED


def test_response_without_final_line_is_unparsed() -> None:
    assert score("The change was 12.6%.", make_question()) == (Outcome.UNPARSED, None)


def test_only_the_closing_paragraph_can_decline_without_a_final_line() -> None:
    closing = "Net revenue is in [1].\n\nThe excerpts do not contain the 2014 figure."
    assert score(closing, make_question())[0] is Outcome.ABSTAINED
    assert score(closing, make_question(), truncated=True)[0] is Outcome.UNPARSED
    middle = "Excerpt [2] does not contain it.\n\nThe change was 12.6%."
    assert score(middle, make_question())[0] is Outcome.UNPARSED
