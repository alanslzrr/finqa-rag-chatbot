import pytest

from finqa_rag.generation.grounding import numbers_in, unsupported_operands

CONTEXT = "Net revenue | $5,829 | $5,735 and a tax rate of 35.5%"


def test_numbers_in() -> None:
    assert numbers_in("$5,829 in 2016, .5 and 35.5%") == [5829, 2016, 0.5, 35.5]


@pytest.mark.parametrize(
    "expression",
    ["(5829 - 5735) / 5735 * 100", "5,829 * 1000", "5829 * 0.355", "(5829 + 5735) / 2"],
)
def test_supported(expression: str) -> None:
    assert unsupported_operands([(expression, f"{expression} = 1")], CONTEXT) == []


def test_accepts_an_amount_printed_in_millions() -> None:
    call = ("7 * 108000000", "7 * 108000000 = 756000000")
    assert unsupported_operands([call], "seven installments of $108 million") == []


def test_reports_a_figure_that_is_not_printed() -> None:
    assert unsupported_operands([("5829 - 5700", "5829 - 5700 = 129")], CONTEXT) == [5700]


def test_accepts_the_result_of_an_earlier_calculation() -> None:
    first = ("5829 - 5735", "5829 - 5735 = 94")
    assert unsupported_operands([first, ("94 / 5735", "94 / 5735 = 0.0164")], CONTEXT) == []
    assert unsupported_operands([("94 / 5735", "94 / 5735 = 0.0164")], CONTEXT) == [94]
