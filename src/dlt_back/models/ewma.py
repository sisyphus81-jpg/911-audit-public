from __future__ import annotations

from ..features.back_basic import build_ewma_number_weights
from ..generate.hard_exclusions import build_back_hard_exclusions, serialize_pairs
from ..generate.topk_pairs import marginal_number_scores_from_pair_scores, pair_scores_from_number_weights, topk_pair_scores
from ..types import ModelPrediction


def predict_ewma(
    history_pairs: list[tuple[int, int]],
    *,
    window: int,
    decay: float,
    alpha: float,
    topk: int,
) -> ModelPrediction:
    excluded_pairs = build_back_hard_exclusions(history_pairs)
    weights = build_ewma_number_weights(history_pairs, window=window, decay=decay)
    smoothed_weights = {number: score + float(alpha) for number, score in weights.items()}
    pair_scores = pair_scores_from_number_weights(smoothed_weights, excluded_pairs=excluded_pairs)
    ranked_pairs = topk_pair_scores(pair_scores, topk, excluded_pairs=excluded_pairs)
    return ModelPrediction(
        model_name="ewma",
        top1_pair=ranked_pairs[0].pair,
        topk_pairs=ranked_pairs,
        number_scores=marginal_number_scores_from_pair_scores(pair_scores),
        pair_scores=pair_scores,
        meta={
            "window": int(window),
            "decay": float(decay),
            "alpha": float(alpha),
            "hard_excluded_pairs": serialize_pairs(excluded_pairs),
        },
    )
