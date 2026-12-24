"""Conditions of the answer evaluation."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Condition:
    key: str
    description: str
    #: The page the question was written from is in the context by construction.
    gold_given: bool = False
    calculator: bool = True


CONDITIONS = {
    condition.key: condition
    for condition in (
        Condition("gold-page", "Gold page given, whole", gold_given=True),
        Condition("gold-page-cut", "Gold page given, cut to 1,500 characters", gold_given=True),
        Condition(
            "original", "Original pipeline: dense top 2, cut to 1,500 characters", calculator=False
        ),
        Condition("retrieved", "Hybrid top 3, whole pages"),
        Condition("retrieved-company", "Hybrid top 3, whole pages, company given"),
        Condition("absent", "Hybrid top 3 with the gold page removed"),
        Condition(
            "gold-page-no-calculator",
            "Gold page given, whole, without the calculator tool",
            gold_given=True,
            calculator=False,
        ),
    )
}
TEST_CONDITIONS = (
    "gold-page",
    "gold-page-cut",
    "original",
    "retrieved",
    "retrieved-company",
    "absent",
)
