"""Read the final answer of a response and compare it with the FinQA reference.

A prediction is correct when it matches either reference of the question: the result of the
annotated program (``exe_ans``) or the answer string written by the annotator. The rules are:

* Tolerance: relative error of at most 1 %, or the prediction is the reference rounded to the
  decimals it prints, with at least two significant digits (1.1 % for 1.149 %).
* Percentages: FinQA stores 12.6 % as 0.126 or as 12.6. A factor of 100 is accepted only when the
  prediction, the written reference or the question is a percentage.
* Scale: "$1.2 billion" matches 1200 when the question or the page states millions, and not when
  they state only thousands. A bare number never gets a factor of 1000.
* Sign: it must match, unless the question states the direction ("decrease", "decline", ...), in
  which case magnitudes are compared.
"""

import re
from collections.abc import Collection
from dataclasses import dataclass
from enum import StrEnum

from finqa_rag.data.finqa import Question
from finqa_rag.data.units import PLAIN, UNITS

RELATIVE_TOLERANCE = 0.01
STRICT_TOLERANCE = 0.001

_FINAL = re.compile(r"final answer\s*[*_]*\s*[:=]\s*(.*)", re.IGNORECASE)
_NUMBER = re.compile(
    r"(?P<open>\()?\s*(?P<sign>[-+\u2212\u2013])?\s*[$\u20ac\u00a3]?\s*(?P<inner>[-\u2212])?"
    r"(?P<digits>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+)"
    r"\s*(?P<close>\))?\s*(?P<percent>%|percent(?!age point)|per cent)?"
    r"\s*(?P<scale>thousand|million|billion|trillion|[mb]n\b|[kmb]\b)?",
    re.IGNORECASE,
)
_SCALES = {**UNITS, "k": 1e3, "mn": 1e6, "m": 1e6, "bn": 1e9, "b": 1e9}
_ABSTENTION = re.compile(
    r"\bnot found\b|not (?:have )?enough information|insufficient information"
    r"|(?:cannot|can't|can not|unable to) (?:be )?(?:determin|answer|calculat|comput|find)"
    r"|(?:not|n't) (?:contain|provide|include|available|provided|specified|disclosed)"
    r"|^\s*(?:n/?a|none|unknown)\b",
    re.IGNORECASE,
)
_DIRECTION = re.compile(
    r"\b(?:decreas\w*|declin\w*|reduc\w*|drop\w*|fell|fall|lower\w*|shr[aiu]nk\w*)\b",
    re.IGNORECASE,
)
_PERCENT_WORDS = re.compile(r"percent|%|per cent|growth rate|\brate\b", re.IGNORECASE)


class Outcome(StrEnum):
    CORRECT = "correct"
    WRONG = "wrong"
    ABSTAINED = "abstained"
    UNPARSED = "unparsed"


@dataclass(frozen=True, slots=True)
class Quantity:
    value: float
    decimals: int
    significant: int
    percent: bool = False
    scale: float = 1.0


def parse_quantity(text: str) -> Quantity | None:
    """First number in ``text`` with its sign, percent mark and scale word."""
    match = _NUMBER.search(text)
    if match is None:
        return None
    digits = match["digits"].replace(",", "")
    negative = bool(
        match["sign"] in ("-", "\u2212", "\u2013")
        or match["inner"]
        or (match["open"] and match["close"])
    )
    decimals = len(digits.split(".")[1]) if "." in digits else 0
    significant = len(digits.replace(".", "").lstrip("0"))
    scale = _SCALES[match["scale"].lower()] if match["scale"] else 1.0
    value = -float(digits) if negative else float(digits)
    return Quantity(value, decimals, significant, bool(match["percent"]), scale)


def final_answer_text(response: str) -> str | None:
    """Text of the last ``Final answer:`` line, without Markdown emphasis."""
    lines = _FINAL.findall(response)
    if not lines:
        return None
    text = re.sub(r"[*_`]|\\(?=[$%])", "", lines[-1]).strip()
    # "x = 5.2%" states the result last.
    return text.rsplit("=", 1)[-1].strip() or None


def is_abstention(text: str) -> bool:
    return _ABSTENTION.search(text) is not None


def _close(prediction: Quantity, value: float, reference: float, tolerance: float) -> bool:
    if reference == 0:
        return abs(value) < 1e-6
    if abs(value - reference) <= tolerance * abs(reference):
        return True
    # Printed precision, expressed in the units ``value`` was converted to.
    if prediction.significant < 2 or prediction.value == 0:
        return False
    step = 10.0**-prediction.decimals * abs(value / prediction.value)
    return abs(value - reference) <= 0.5 * step * (1 + 1e-9) and (
        abs(value - reference) <= 0.05 * abs(reference)
    )


def matches(
    prediction: Quantity,
    reference: float,
    *,
    units: Collection[float],
    percentage: bool,
    ignore_sign: bool,
    tolerance: float = RELATIVE_TOLERANCE,
) -> bool:
    """``units`` are the factors that ``reference`` may be expressed in."""
    values = [prediction.value]
    if prediction.scale != 1.0:
        amount = prediction.value * prediction.scale
        values = [amount / unit for unit in units]
    if percentage or prediction.percent:
        values += [value / 100 for value in values] + [value * 100 for value in values]
    if ignore_sign:
        values, reference = [abs(value) for value in values], abs(reference)
    return any(_close(prediction, value, reference, tolerance) for value in values)


def score(
    response: str,
    question: Question,
    tolerance: float = RELATIVE_TOLERANCE,
    *,
    truncated: bool = False,
) -> tuple[Outcome, str | None]:
    """Outcome of a response and the answer text it was judged on."""
    answer = final_answer_text(response)
    if answer is None:
        # Without the final line, only a closing paragraph that declines to answer counts as an
        # abstention. A truncated response has no closing paragraph.
        closing = response.strip().rsplit("\n\n", 1)[-1]
        declined = not truncated and is_abstention(closing)
        return (Outcome.ABSTAINED if declined else Outcome.UNPARSED), None
    if is_abstention(answer):
        return Outcome.ABSTAINED, answer

    if isinstance(question.executed_answer, str):
        word = re.search(r"\b(yes|no)\b", answer, re.IGNORECASE)
        if word is None:
            return Outcome.UNPARSED, answer
        correct = word[1].lower() == question.executed_answer.lower()
        return (Outcome.CORRECT if correct else Outcome.WRONG), answer

    prediction = parse_quantity(answer)
    if prediction is None:
        return Outcome.UNPARSED, answer
    percentage = "%" in question.written_answer or bool(_PERCENT_WORDS.search(question.text))
    ignore_sign = bool(_DIRECTION.search(question.text))
    references: list[tuple[float, Collection[float]]] = [(question.executed_answer, question.units)]
    written = parse_quantity(question.written_answer)
    if written is not None:
        # A written answer that names its own scale is a plain amount after applying it.
        units = question.units if written.scale == 1.0 else PLAIN
        references.append((written.value * written.scale, units))
    correct = any(
        matches(prediction, reference, units=units, percentage=percentage,
                ignore_sign=ignore_sign, tolerance=tolerance)
        for reference, units in references
    )  # fmt: skip
    return (Outcome.CORRECT if correct else Outcome.WRONG), answer
