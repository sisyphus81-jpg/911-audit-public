from __future__ import annotations

from ..generate.hard_exclusions import build_back_hard_exclusions, serialize_pairs
from ..generate.topk_pairs import ALL_BACK_PAIRS, marginal_number_scores_from_pair_scores, normalize_pair_scores, topk_pair_scores
from .recency import max_recency_window, recency_layer_weight, resolve_recency_layers
from ..types import ModelPrediction


def predict_pair_dirichlet(
    history_pairs: list[tuple[int, int]],
    *,
    window: int,
    decay: float,
    gamma: float,
    topk: int,
    recency_layers: list[dict[str, float]] | tuple[dict[str, float], ...] | None = None,
) -> ModelPrediction:
    layers = resolve_recency_layers(recency_layers, default_window=int(window))
    max_window = max_recency_window(layers, default_window=int(window))
    start = max(0, len(history_pairs) - max(1, int(max_window)))
    truncated = history_pairs[start:]
    total = len(truncated)
    raw_scores = {pair: float(gamma) for pair in ALL_BACK_PAIRS}
    excluded_pairs = build_back_hard_exclusions(history_pairs)

    for index, pair in enumerate(truncated):
        age = total - index
        layer_weight = recency_layer_weight(age, layers) if layers else 1.0
        if layer_weight <= 0:
            continue
        weight = float(layer_weight) * (2.718281828459045 ** (-float(decay) * age))
        raw_scores[tuple(sorted(pair))] += weight

    pair_scores = normalize_pair_scores(raw_scores, excluded_pairs=excluded_pairs)
    ranked_pairs = topk_pair_scores(pair_scores, topk, excluded_pairs=excluded_pairs)
    return ModelPrediction(
        model_name="pair_dirichlet",
        top1_pair=ranked_pairs[0].pair,
        topk_pairs=ranked_pairs,
        number_scores=marginal_number_scores_from_pair_scores(pair_scores),
        pair_scores=pair_scores,
        meta={
            "window": int(window),
            "decay": float(decay),
            "gamma": float(gamma),
            "recency_layers": layers,
            "hard_excluded_pairs": serialize_pairs(excluded_pairs),
        },
    )
