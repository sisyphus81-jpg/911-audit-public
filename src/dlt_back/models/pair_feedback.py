from __future__ import annotations

from collections import Counter
from math import exp

from ..generate.hard_exclusions import coerce_pair_set, serialize_pairs
from ..generate.topk_pairs import marginal_number_scores_from_pair_scores, normalize_pair_scores, topk_pair_scores
from ..types import ModelPrediction, Pair


def _normalize_pair(values: list[int] | tuple[int, int]) -> Pair:
    return tuple(sorted(int(item) for item in values))  # type: ignore[return-value]


def _repeat_fail_streak(
    pair: Pair,
    recent_rows: list[dict[str, object]],
) -> int:
    streak = 0
    for row in reversed(recent_rows):
        pred_pair = _normalize_pair(row["pred_back"])
        if pred_pair != pair:
            break
        truth_pair = _normalize_pair(row["truth_back"])
        if pred_pair == truth_pair:
            break
        streak += 1
    return streak


def apply_pair_feedback_prediction(
    base_prediction: ModelPrediction,
    *,
    recent_rows: list[dict[str, object]],
    feedback_window: int,
    pair_fail_penalty: float,
    number_false_penalty: float,
    pair_missed_boost: float = 0.0,
    number_missed_boost: float = 0.0,
    repeat_fail_penalty: float = 0.0,
    one_hit_fail_weight: float = 0.4,
) -> ModelPrediction:
    window = max(0, int(feedback_window))
    if window <= 0 or not recent_rows:
        return base_prediction

    rows = recent_rows[-window:]
    excluded_pairs = coerce_pair_set(base_prediction.meta.get("hard_excluded_pairs"))
    pair_fail_scores: Counter[Pair] = Counter()
    pair_missed_scores: Counter[Pair] = Counter()
    number_false_counts: Counter[int] = Counter()
    number_missed_counts: Counter[int] = Counter()

    for row in rows:
        pred_pair = _normalize_pair(row["pred_back"])
        truth_pair = _normalize_pair(row["truth_back"])
        truth_set = set(truth_pair)
        pred_set = set(pred_pair)
        hit_count = len(truth_set & pred_set)
        if hit_count < 2:
            fail_weight = float(one_hit_fail_weight) if hit_count == 1 else 1.0
            pair_fail_scores.update({pred_pair: fail_weight})
            pair_missed_scores.update({truth_pair: fail_weight})
        for number in sorted(pred_set - truth_set):
            number_false_counts.update([int(number)])
        for number in sorted(truth_set - pred_set):
            number_missed_counts.update([int(number)])

    raw_scores: dict[Pair, float] = {}
    for pair, score in base_prediction.pair_scores.items():
        penalty = float(pair_fail_penalty) * float(pair_fail_scores.get(pair, 0.0))
        penalty += float(number_false_penalty) * float(
            number_false_counts.get(pair[0], 0) + number_false_counts.get(pair[1], 0)
        )
        boost = float(pair_missed_boost) * float(pair_missed_scores.get(pair, 0.0))
        boost += float(number_missed_boost) * float(
            number_missed_counts.get(pair[0], 0) + number_missed_counts.get(pair[1], 0)
        )
        if repeat_fail_penalty > 0:
            penalty += float(repeat_fail_penalty) * float(_repeat_fail_streak(pair, rows))
        raw_scores[pair] = max(float(score), 0.0) * exp(-penalty + boost)

    pair_scores = normalize_pair_scores(raw_scores, excluded_pairs=excluded_pairs)
    ranked_pairs = topk_pair_scores(
        pair_scores,
        len(base_prediction.topk_pairs) or 1,
        excluded_pairs=excluded_pairs,
    )
    return ModelPrediction(
        model_name="pair_feedback",
        top1_pair=ranked_pairs[0].pair,
        topk_pairs=ranked_pairs,
        number_scores=marginal_number_scores_from_pair_scores(pair_scores),
        pair_scores=pair_scores,
        meta={
            **dict(base_prediction.meta),
            "base_model_name": base_prediction.model_name,
            "feedback_window": window,
            "pair_fail_penalty": float(pair_fail_penalty),
            "number_false_penalty": float(number_false_penalty),
            "pair_missed_boost": float(pair_missed_boost),
            "number_missed_boost": float(number_missed_boost),
            "repeat_fail_penalty": float(repeat_fail_penalty),
            "one_hit_fail_weight": float(one_hit_fail_weight),
            "recent_row_count": len(rows),
            "top_false_numbers": [
                {"number": int(number), "count": int(count)}
                for number, count in number_false_counts.most_common(6)
            ],
            "top_missed_numbers": [
                {"number": int(number), "count": int(count)}
                for number, count in number_missed_counts.most_common(6)
            ],
            "top_false_pairs": [
                {"pair": list(pair), "count": round(float(count), 4)}
                for pair, count in pair_fail_scores.most_common(6)
            ],
            "top_missed_pairs": [
                {"pair": list(pair), "count": round(float(count), 4)}
                for pair, count in pair_missed_scores.most_common(6)
            ],
            "hard_excluded_pairs": serialize_pairs(excluded_pairs),
        },
    )
