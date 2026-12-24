"""Combine the lexical and the dense ranking of the same pages."""

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

Scores = NDArray[np.float32]


def _check(scores: Sequence[Scores], weights: Sequence[float]) -> None:
    if not scores or len(scores) != len(weights):
        raise ValueError("one weight per score list is required")
    if len({len(values) for values in scores}) != 1:
        raise ValueError("score lists must have the same length")


def ranks(scores: Scores) -> NDArray[np.int64]:
    """Rank of each item from 1; ties keep the original order."""
    order = np.argsort(-scores, kind="stable")
    result = np.empty(len(scores), dtype=np.int64)
    result[order] = np.arange(1, len(scores) + 1)
    return result


def reciprocal_rank_fusion(
    scores: Sequence[Scores], weights: Sequence[float], *, k: int = 60
) -> Scores:
    """Weighted reciprocal rank fusion (Cormack et al., 2009)."""
    _check(scores, weights)
    total = np.zeros(len(scores[0]), dtype=np.float64)
    for values, weight in zip(scores, weights, strict=True):
        total += weight / (k + ranks(values))
    return total.astype(np.float32)


def standard_score_fusion(scores: Sequence[Scores], weights: Sequence[float]) -> Scores:
    """Weighted sum of the scores after centring and scaling each list.

    Unlike rank fusion it keeps the margin between items: an exact lexical match that stands far
    above the rest is not reduced to "one position better".
    """
    _check(scores, weights)
    total = np.zeros(len(scores[0]), dtype=np.float64)
    for values, weight in zip(scores, weights, strict=True):
        spread = float(values.std())
        if spread > 0:
            total += weight * (values - values.mean()) / spread
    return total.astype(np.float32)
