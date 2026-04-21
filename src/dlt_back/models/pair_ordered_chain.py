from __future__ import annotations

from ..features.back_basic import ALL_BACK_NUMBERS
from ..generate.hard_exclusions import build_back_hard_exclusions, serialize_pairs
from ..generate.topk_pairs import (
    ALL_BACK_PAIRS,
    marginal_number_scores_from_pair_scores,
    normalize_pair_scores,
    topk_pair_scores,
)
from ..types import BackDraw, ModelPrediction
from .pair_dirichlet import predict_pair_dirichlet
from .recency import max_recency_window, recency_layer_weight, resolve_recency_layers


def _normalize_number_scores(raw_scores: dict[int, float]) -> dict[int, float]:
    total = sum(max(float(score), 0.0) for score in raw_scores.values())
    if total <= 0:
        equal = 1.0 / len(raw_scores)
        return {number: equal for number in raw_scores}
    return {number: max(float(score), 0.0) / total for number, score in raw_scores.items()}


def _ordered_components(
    history_draws: list[BackDraw],
    *,
    window: int,
    decay: float,
    first_alpha: float,
    second_alpha: float,
    transition_alpha: float,
    conditional_blend: float,
    recency_layers: list[dict[str, float]] | tuple[dict[str, float], ...] | None,
    excluded_pairs: set[tuple[int, int]] | None,
) -> tuple[dict[tuple[int, int], float], dict[int, float], dict[int, float], int, list[dict[str, float]]]:
    layers = resolve_recency_layers(recency_layers, default_window=int(window))
    max_window = max_recency_window(layers, default_window=int(window))
    start = max(0, len(history_draws) - max(1, int(max_window)))
    truncated = history_draws[start:]
    total = len(truncated)

    first_raw = {number: float(first_alpha) for number in ALL_BACK_NUMBERS}
    second_raw = {number: float(second_alpha) for number in ALL_BACK_NUMBERS}
    transition_raw = {
        first: {
            second: (float(transition_alpha) if first != second else 0.0)
            for second in ALL_BACK_NUMBERS
        }
        for first in ALL_BACK_NUMBERS
    }
    ordered_history_count = 0

    for index, draw in enumerate(truncated):
        age = total - index
        layer_weight = recency_layer_weight(age, layers) if layers else 1.0
        if layer_weight <= 0 or not draw.has_true_back_order or len(draw.back_order) != 2:
            continue
        first_number, second_number = (int(draw.back_order[0]), int(draw.back_order[1]))
        if first_number == second_number:
            continue
        if first_number not in ALL_BACK_NUMBERS or second_number not in ALL_BACK_NUMBERS:
            continue
        weight = float(layer_weight) * (2.718281828459045 ** (-float(decay) * age))
        first_raw[first_number] += weight
        second_raw[second_number] += weight
        transition_raw[first_number][second_number] += weight
        ordered_history_count += 1

    first_scores = _normalize_number_scores(first_raw)
    second_scores = _normalize_number_scores(second_raw)
    mix = min(1.0, max(0.0, float(conditional_blend)))

    ordered_pair_raw: dict[tuple[int, int], float] = {}
    for first_number, second_number in ALL_BACK_PAIRS:
        first_row_total = sum(
            value for candidate, value in transition_raw[first_number].items() if candidate != first_number
        )
        second_row_total = sum(
            value for candidate, value in transition_raw[second_number].items() if candidate != second_number
        )
        forward = (
            transition_raw[first_number][second_number] / first_row_total
            if first_row_total > 0
            else (1.0 / 11.0)
        )
        reverse = (
            transition_raw[second_number][first_number] / second_row_total
            if second_row_total > 0
            else (1.0 / 11.0)
        )
        forward = mix * forward + (1.0 - mix) * second_scores[second_number]
        reverse = mix * reverse + (1.0 - mix) * second_scores[first_number]
        ordered_pair_raw[(first_number, second_number)] = (
            first_scores[first_number] * forward + first_scores[second_number] * reverse
        )

    return (
        normalize_pair_scores(ordered_pair_raw, excluded_pairs=excluded_pairs),
        first_scores,
        second_scores,
        int(ordered_history_count),
        layers,
    )


def predict_pair_ordered_chain(
    history_draws: list[BackDraw],
    *,
    window: int,
    decay: float,
    gamma: float,
    first_alpha: float,
    second_alpha: float,
    transition_alpha: float,
    conditional_blend: float,
    ordered_blend: float,
    min_ordered_support: int,
    topk: int,
    recency_layers: list[dict[str, float]] | tuple[dict[str, float], ...] | None = None,
) -> ModelPrediction:
    history_pairs = [draw.back_numbers for draw in history_draws]
    excluded_pairs = build_back_hard_exclusions(history_pairs)
    unordered_prediction = predict_pair_dirichlet(
        history_pairs,
        window=int(window),
        decay=float(decay),
        gamma=float(gamma),
        topk=max(1, int(topk)),
        recency_layers=recency_layers,
    )
    (
        ordered_pair_scores,
        first_scores,
        second_scores,
        ordered_history_count,
        layers,
    ) = _ordered_components(
        history_draws,
        window=int(window),
        decay=float(decay),
        first_alpha=float(first_alpha),
        second_alpha=float(second_alpha),
        transition_alpha=float(transition_alpha),
        conditional_blend=float(conditional_blend),
        recency_layers=recency_layers,
        excluded_pairs=excluded_pairs,
    )
    support_scale = min(
        1.0,
        max(0.0, float(ordered_history_count) / max(1.0, float(min_ordered_support))),
    )
    effective_ordered_blend = min(1.0, max(0.0, float(ordered_blend))) * support_scale
    blended_pair_scores = normalize_pair_scores(
        {
            pair: (1.0 - effective_ordered_blend) * float(unordered_prediction.pair_scores[pair])
            + effective_ordered_blend * float(ordered_pair_scores[pair])
            for pair in ALL_BACK_PAIRS
        },
        excluded_pairs=excluded_pairs,
    )
    ranked_pairs = topk_pair_scores(blended_pair_scores, topk, excluded_pairs=excluded_pairs)
    return ModelPrediction(
        model_name="pair_ordered_chain",
        top1_pair=ranked_pairs[0].pair,
        topk_pairs=ranked_pairs,
        number_scores=marginal_number_scores_from_pair_scores(blended_pair_scores),
        pair_scores=blended_pair_scores,
        meta={
            "window": int(window),
            "decay": float(decay),
            "gamma": float(gamma),
            "first_alpha": float(first_alpha),
            "second_alpha": float(second_alpha),
            "transition_alpha": float(transition_alpha),
            "conditional_blend": float(conditional_blend),
            "ordered_blend": float(ordered_blend),
            "effective_ordered_blend": float(effective_ordered_blend),
            "min_ordered_support": int(min_ordered_support),
            "ordered_history_count": int(ordered_history_count),
            "recency_layers": layers,
            "ordered_first_scores": first_scores,
            "ordered_second_scores": second_scores,
            "hard_excluded_pairs": serialize_pairs(excluded_pairs),
        },
    )
