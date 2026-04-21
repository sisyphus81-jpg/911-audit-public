from __future__ import annotations

from ..generate.hard_exclusions import build_front_hard_exclusions, serialize_fronts
from ..generate.front_pool import (
    ALL_FRONT_NUMBERS,
    front_scores_from_number_weights,
    normalize_front_number_scores,
    topk_front_scores,
)
from .recency import max_recency_window, recency_layer_weight, resolve_recency_layers
from ..types import FrontPrediction


def predict_front_dirichlet(
    history_fronts: list[tuple[int, int, int, int, int]],
    *,
    window: int,
    decay: float,
    alpha: float,
    gap_beta: float,
    number_pool_size: int,
    topk: int,
    recency_layers: list[dict[str, float]] | tuple[dict[str, float], ...] | None = None,
    include_history_fronts: bool = False,
) -> FrontPrediction:
    layers = resolve_recency_layers(recency_layers, default_window=int(window))
    max_window = max_recency_window(layers, default_window=int(window))
    start = max(0, len(history_fronts) - max(1, int(max_window)))
    truncated = history_fronts[start:]
    total = len(truncated)
    raw_scores = {number: float(alpha) for number in ALL_FRONT_NUMBERS}

    for index, front in enumerate(truncated):
        age = total - index
        layer_weight = recency_layer_weight(age, layers) if layers else 1.0
        if layer_weight <= 0:
            continue
        weight = float(layer_weight) * (2.718281828459045 ** (-float(decay) * age))
        for number in front:
            raw_scores[int(number)] += weight

    number_scores = normalize_front_number_scores(raw_scores)
    excluded_fronts = build_front_hard_exclusions(
        history_fronts,
        include_history_fronts=include_history_fronts,
    )
    front_scores = front_scores_from_number_weights(
        number_scores,
        topk=topk,
        number_pool_size=number_pool_size,
        excluded_fronts=excluded_fronts,
    )
    ranked_fronts = topk_front_scores(front_scores, topk, excluded_fronts=excluded_fronts)
    return FrontPrediction(
        model_name="front_dirichlet",
        top1_front=ranked_fronts[0].front,
        topk_fronts=ranked_fronts,
        number_scores=number_scores,
        front_scores=front_scores,
        meta={
            "window": int(window),
            "decay": float(decay),
            "alpha": float(alpha),
            "gap_beta": 0.0,
            "gap_bonus_disabled": True,
            "number_pool_size": int(number_pool_size),
            "recency_layers": layers,
            "include_history_fronts": bool(include_history_fronts),
            "hard_excluded_fronts_count": len(excluded_fronts),
            "hard_excluded_fronts_preview": serialize_fronts(excluded_fronts, limit=12),
        },
    )
