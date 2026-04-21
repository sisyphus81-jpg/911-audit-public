from __future__ import annotations

from ..types import Front, Pair


def front_hit_count(truth_front: Front, pred_front: Front) -> int:
    return len(set(truth_front) & set(pred_front))


def back_hit_count(truth_pair: Pair, pred_pair: Pair) -> int:
    return len(set(truth_pair) & set(pred_pair))


def combined_priority_score(
    truth_front: Front,
    truth_back: Pair,
    pred_front: Front,
    pred_back: Pair,
    *,
    back_weight: float,
) -> float:
    return float(back_hit_count(truth_back, pred_back)) * float(back_weight) + float(
        front_hit_count(truth_front, pred_front)
    )
