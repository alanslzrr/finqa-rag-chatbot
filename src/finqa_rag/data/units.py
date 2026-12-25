"""Units in which a question and its page state amounts of money or counts."""

import re

UNITS = {"thousand": 1e3, "million": 1e6, "billion": 1e9, "trillion": 1e12}
PLAIN = frozenset({1.0})

_WORD = "|".join(UNITS)
#: "(in millions)", "millions of dollars" or "in million dollars": the unit of bare figures.
_HEADING = re.compile(rf"\b({_WORD})s\b|\bin\s+({_WORD})\b", re.IGNORECASE)
#: "$1.4 billion": the unit of that amount only.
_AMOUNT = re.compile(rf"\d\)?[\s-]*({_WORD})\b", re.IGNORECASE)


def stated_units(text: str) -> frozenset[float]:
    """Factors of the units that ``text`` states.

    A heading fixes the unit of the figures that carry no word. Without one these figures are
    plain, so the factor 1 is included.
    """
    headings = {UNITS[(plural or word).lower()] for plural, word in _HEADING.findall(text)}
    amounts = {UNITS[word.lower()] for word in _AMOUNT.findall(text)}
    return frozenset((headings or PLAIN) | amounts)
