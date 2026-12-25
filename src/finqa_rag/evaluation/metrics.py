"""Ranking metrics and bootstrap confidence intervals."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

RECALL_CUTOFFS = (1, 3, 5, 10)

#: Stored precision. Figures are rounded for the reader only once, when they are rendered.
DECIMALS = 6


@dataclass(frozen=True, slots=True)
class Estimate:
    """Mean with a percentile bootstrap interval."""

    mean: float
    low: float
    high: float

    def as_dict(self) -> dict[str, float]:
        return {
            "mean": round(self.mean, DECIMALS),
            "low": round(self.low, DECIMALS),
            "high": round(self.high, DECIMALS),
        }


def rank_of(items: Sequence[str], target: str) -> int | None:
    """Rank from 1 of the first occurrence of ``target``, or ``None``."""
    return next((rank for rank, item in enumerate(items, start=1) if item == target), None)


def hits_at(ranks: Sequence[int | None], cutoff: int) -> NDArray[np.float64]:
    return np.array([rank is not None and rank <= cutoff for rank in ranks], dtype=np.float64)


def reciprocal_ranks(ranks: Sequence[int | None]) -> NDArray[np.float64]:
    return np.array([0.0 if rank is None else 1.0 / rank for rank in ranks], dtype=np.float64)


def bootstrap(
    values: ArrayLike,
    *,
    groups: Sequence[str] | None = None,
    samples: int = 2000,
    seed: int = 13,
    level: float = 0.95,
) -> Estimate:
    """Percentile bootstrap of the mean.

    With ``groups`` whole groups are resampled. Questions written from the same page are not
    independent, so the page is the group in every interval reported by this project.
    """
    data = np.asarray(values, dtype=np.float64)
    if data.size == 0:
        raise ValueError("at least one value is required")
    if groups is None:
        sums, counts = data, np.ones_like(data)
    else:
        if len(groups) != data.size:
            raise ValueError("one group per value is required")
        _, index = np.unique(np.asarray(groups), return_inverse=True)
        sums = np.bincount(index, weights=data)
        counts = np.bincount(index).astype(np.float64)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, sums.size, size=(samples, sums.size))
    means = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    tail = (1 - level) / 2
    low, high = np.quantile(means, [tail, 1 - tail])
    return Estimate(float(data.mean()), float(low), float(high))


def summarise_ranks(ranks: Sequence[int | None], groups: Sequence[str]) -> dict[str, Any]:
    """Recall at each cutoff and MRR with their intervals."""
    summary = {
        f"recall@{cutoff}": bootstrap(hits_at(ranks, cutoff), groups=groups).as_dict()
        for cutoff in RECALL_CUTOFFS
    }
    summary["mrr"] = bootstrap(reciprocal_ranks(ranks), groups=groups).as_dict()
    return summary
