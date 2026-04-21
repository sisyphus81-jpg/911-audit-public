from __future__ import annotations

from ..features.back_basic import ALL_BACK_NUMBERS, build_gap_hazard_stats
from ..generate.hard_exclusions import build_back_hard_exclusions, serialize_pairs
from ..generate.topk_pairs import marginal_number_scores_from_pair_scores, pair_scores_from_number_weights, topk_pair_scores
from ..types import ModelPrediction


BASE_SINGLE_HIT_RATE = 2.0 / 12.0


def predict_hazard(
    history_pairs: list[tuple[int, int]],
    *,
    max_gap: int,
    beta: float,
    topk: int,
) -> ModelPrediction:
    excluded_pairs = build_back_hard_exclusions(history_pairs)
    exposures, hits, current_gaps = build_gap_hazard_stats(history_pairs, max_gap=max_gap)
    prior_weight = max(float(beta), 0.0)

    number_weights: dict[int, float] = {}
    for number in ALL_BACK_NUMBERS:
        gap = current_gaps.get(number)
        if gap is None:
            number_weights[number] = BASE_SINGLE_HIT_RATE
            continue

        capped_gap = min(int(gap), max(1, int(max_gap)))
        exposure = exposures.get(capped_gap, 0)
        hit = hits.get(capped_gap, 0)
        numerator = hit + prior_weight * BASE_SINGLE_HIT_RATE
        denominator = exposure + prior_weight
        number_weights[number] = numerator / denominator if denominator > 0 else BASE_SINGLE_HIT_RATE

    pair_scores = pair_scores_from_number_weights(number_weights, excluded_pairs=excluded_pairs)
    ranked_pairs = topk_pair_scores(pair_scores, topk, excluded_pairs=excluded_pairs)
    return ModelPrediction(
        model_name="hazard",
        top1_pair=ranked_pairs[0].pair,
        topk_pairs=ranked_pairs,
        number_scores=marginal_number_scores_from_pair_scores(pair_scores),
        pair_scores=pair_scores,
        meta={
            "max_gap": int(max_gap),
            "beta": float(beta),
            "hard_excluded_pairs": serialize_pairs(excluded_pairs),
        },
    )
