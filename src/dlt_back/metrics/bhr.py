from __future__ import annotations

from ..types import Pair


def back_hit_rate(truth_pair: Pair, pred_pair: Pair) -> float:
    return len(set(truth_pair) & set(pred_pair)) / 2.0


def full_hit(truth_pair: Pair, pred_pair: Pair) -> bool:
    return tuple(sorted(truth_pair)) == tuple(sorted(pred_pair))
