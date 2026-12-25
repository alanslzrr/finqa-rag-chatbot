import numpy as np
import pytest

from finqa_rag.evaluation.metrics import (
    Estimate,
    bootstrap,
    hits_at,
    rank_of,
    reciprocal_ranks,
    summarise_ranks,
)


def test_rank_of_uses_the_first_occurrence() -> None:
    assert rank_of(["a", "b", "b"], "b") == 2
    assert rank_of(["a"], "z") is None


def test_recall_and_reciprocal_rank() -> None:
    ranks = [1, 3, None, 11]
    assert hits_at(ranks, 1).mean() == 0.25
    assert hits_at(ranks, 3).mean() == 0.5
    assert hits_at(ranks, 10).mean() == 0.5
    assert reciprocal_ranks(ranks).tolist() == pytest.approx([1, 1 / 3, 0, 1 / 11])


def test_bootstrap_is_deterministic_and_contains_the_mean() -> None:
    values = np.array([0, 1] * 50)
    first, second = bootstrap(values), bootstrap(values)
    assert first == second
    assert first.low < first.mean == 0.5 < first.high


def test_bootstrap_by_group_is_wider_when_groups_agree() -> None:
    values = np.repeat([0, 1] * 10, 10)
    groups = [str(n // 10) for n in range(200)]
    plain, grouped = bootstrap(values), bootstrap(values, groups=groups)
    assert grouped.high - grouped.low > 2 * (plain.high - plain.low)


def test_bootstrap_rejects_bad_input() -> None:
    with pytest.raises(ValueError, match="at least one"):
        bootstrap([])
    with pytest.raises(ValueError, match="one group per value"):
        bootstrap([1, 0], groups=["a"])


def test_stored_estimates_are_not_rounded_twice() -> None:
    stored = Estimate(0.130480, 0.1077, 0.1541).as_dict()["mean"]
    assert stored == 0.13048
    assert f"{stored:.3f}" == "0.130"  # four decimals would be stored as 0.1305 and print 0.131


def test_summary_of_ranks() -> None:
    summary = summarise_ranks([1, 4, None, 2], ["a", "a", "b", "c"])
    assert summary["recall@1"]["mean"] == 0.25
    assert summary["recall@3"]["mean"] == 0.5
    assert summary["mrr"]["mean"] == 0.4375
    assert summary["mrr"]["low"] <= 0.4375 <= summary["mrr"]["high"]
