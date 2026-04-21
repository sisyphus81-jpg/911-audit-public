from __future__ import annotations

import math

from ..types import Pair


def pair_log_loss(
    truth_pair: Pair,
    pair_scores: dict[Pair, float],
    eps: float = 1e-15,
) -> float:
    score = max(float(pair_scores.get(tuple(sorted(truth_pair)), 0.0)), eps)
    return -math.log(score)


def number_brier_score(
    truth_pair: Pair,
    number_scores: dict[int, float],
) -> float:
    truth_set = set(truth_pair)
    total = 0.0
    for number in range(1, 13):
        y = 1.0 if number in truth_set else 0.0
        p = float(number_scores.get(number, 0.0))
        total += (p - y) ** 2
    return total / 12.0
