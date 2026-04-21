from __future__ import annotations

from itertools import combinations

from .bhr import back_hit_rate
from ..types import Package88Plan


def package88_weighted_bhr(
    truth_pair: tuple[int, int],
    plan: Package88Plan,
) -> float:
    score = 0.0
    score += 21.0 * back_hit_rate(truth_pair, plan.pair_7p2)
    score += 6.0 * sum(back_hit_rate(truth_pair, tuple(sorted(pair))) for pair in combinations(plan.numbers_6p3, 2))
    score += sum(back_hit_rate(truth_pair, tuple(sorted(pair))) for pair in plan.singles_5pairs)
    return score / 44.0
