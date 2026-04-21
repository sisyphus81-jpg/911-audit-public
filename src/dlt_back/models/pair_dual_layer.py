from __future__ import annotations

from ..features.back_basic import ALL_BACK_NUMBERS, build_gap_hazard_stats
from ..generate.hard_exclusions import build_back_hard_exclusions, serialize_pairs
from ..generate.topk_pairs import (
    ALL_BACK_PAIRS,
    marginal_number_scores_from_pair_scores,
    normalize_pair_scores,
    pair_scores_from_number_weights,
    topk_pair_scores,
)
from ..types import ModelPrediction
from .recency import max_recency_window, recency_layer_weight, resolve_recency_layers


def _normalize_number_scores(raw_scores: dict[int, float]) -> dict[int, float]:
    total = sum(max(float(score), 0.0) for score in raw_scores.values())
    if total <= 0:
        equal = 1.0 / len(raw_scores)
        return {number: equal for number in raw_scores}
    return {number: max(float(score), 0.0) / total for number, score in raw_scores.items()}


def _build_pair_layer_scores(
    history_pairs: list[tuple[int, int]],
    *,
    window: int,
    decay: float,
    gamma: float,
    recency_layers: list[dict[str, float]] | tuple[dict[str, float], ...] | None,
) -> dict[tuple[int, int], float]:
    layers = resolve_recency_layers(recency_layers, default_window=int(window))
    max_window = max_recency_window(layers, default_window=int(window))
    start = max(0, len(history_pairs) - max(1, int(max_window)))
    truncated = history_pairs[start:]
    total = len(truncated)
    raw_scores = {pair: float(gamma) for pair in ALL_BACK_PAIRS}

    for index, pair in enumerate(truncated):
        age = total - index
        layer_weight = recency_layer_weight(age, layers) if layers else 1.0
        if layer_weight <= 0:
            continue
        weight = float(layer_weight) * (2.718281828459045 ** (-float(decay) * age))
        raw_scores[tuple(sorted(pair))] += weight

    return normalize_pair_scores(raw_scores)


def _build_number_layer_scores(
    history_pairs: list[tuple[int, int]],
    *,
    window: int,
    decay: float,
    alpha: float,
    gap_beta: float,
    max_gap: int,
    recency_layers: list[dict[str, float]] | tuple[dict[str, float], ...] | None,
) -> dict[int, float]:
    layers = resolve_recency_layers(recency_layers, default_window=int(window))
    max_window = max_recency_window(layers, default_window=int(window))
    start = max(0, len(history_pairs) - max(1, int(max_window)))
    truncated = history_pairs[start:]
    total = len(truncated)
    raw_scores = {number: float(alpha) for number in ALL_BACK_NUMBERS}

    for index, pair in enumerate(truncated):
        age = total - index
        layer_weight = recency_layer_weight(age, layers) if layers else 1.0
        if layer_weight <= 0:
            continue
        weight = float(layer_weight) * (2.718281828459045 ** (-float(decay) * age))
        for number in pair:
            raw_scores[int(number)] += weight

    if history_pairs and float(gap_beta) > 0:
        _exposures, _hits, current_gaps = build_gap_hazard_stats(history_pairs, max_gap=int(max_gap))
        gap_scale = max(1, min(int(max_gap), len(history_pairs)))
        for number in ALL_BACK_NUMBERS:
            gap_value = current_gaps.get(number)
            if gap_value is None:
                continue
            raw_scores[int(number)] += float(gap_beta) * (min(int(gap_value), int(max_gap)) / gap_scale)

    return _normalize_number_scores(raw_scores)


def predict_pair_dual_layer(
    history_pairs: list[tuple[int, int]],
    *,
    pair_window: int,
    pair_decay: float,
    pair_gamma: float,
    number_window: int,
    number_decay: float,
    number_alpha: float,
    number_gap_beta: float,
    max_gap: int,
    pair_blend: float,
    topk: int,
    recency_layers: list[dict[str, float]] | tuple[dict[str, float], ...] | None = None,
) -> ModelPrediction:
    excluded_pairs = build_back_hard_exclusions(history_pairs)
    pair_layer_scores = _build_pair_layer_scores(
        history_pairs,
        window=int(pair_window),
        decay=float(pair_decay),
        gamma=float(pair_gamma),
        recency_layers=recency_layers,
    )
    number_layer_scores = _build_number_layer_scores(
        history_pairs,
        window=int(number_window),
        decay=float(number_decay),
        alpha=float(number_alpha),
        gap_beta=float(number_gap_beta),
        max_gap=int(max_gap),
        recency_layers=recency_layers,
    )
    pair_from_numbers = pair_scores_from_number_weights(number_layer_scores, excluded_pairs=excluded_pairs)
    blend = min(1.0, max(0.0, float(pair_blend)))
    blended_pair_scores = normalize_pair_scores(
        {
            pair: blend * float(pair_layer_scores[pair]) + (1.0 - blend) * float(pair_from_numbers[pair])
            for pair in ALL_BACK_PAIRS
        },
        excluded_pairs=excluded_pairs,
    )
    ranked_pairs = topk_pair_scores(blended_pair_scores, topk, excluded_pairs=excluded_pairs)
    return ModelPrediction(
        model_name="pair_dual_layer",
        top1_pair=ranked_pairs[0].pair,
        topk_pairs=ranked_pairs,
        number_scores=marginal_number_scores_from_pair_scores(blended_pair_scores),
        pair_scores=blended_pair_scores,
        meta={
            "pair_window": int(pair_window),
            "pair_decay": float(pair_decay),
            "pair_gamma": float(pair_gamma),
            "number_window": int(number_window),
            "number_decay": float(number_decay),
            "number_alpha": float(number_alpha),
            "number_gap_beta": float(number_gap_beta),
            "max_gap": int(max_gap),
            "pair_blend": float(pair_blend),
            "recency_layers": resolve_recency_layers(recency_layers, default_window=int(pair_window)),
            "hard_excluded_pairs": serialize_pairs(excluded_pairs),
        },
    )
