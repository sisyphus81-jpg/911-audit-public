from __future__ import annotations

from statistics import mean

from ..types import ModelPrediction


def choose_pair_hybrid_method(
    pair_scores: list[float],
    hybrid_scores: list[float | None],
    *,
    lookback: int,
    short_lookback: int,
    short_weight: float,
    fallback_method: str,
    switch_margin: float,
) -> tuple[str, dict[str, float | None]]:
    pair_avg, pair_short_avg, pair_long_avg = build_recent_score(
        pair_scores,
        long_lookback=lookback,
        short_lookback=short_lookback,
        short_weight=short_weight,
    )
    hybrid_avg, hybrid_short_avg, hybrid_long_avg = build_recent_score(
        hybrid_scores,
        long_lookback=lookback,
        short_lookback=short_lookback,
        short_weight=short_weight,
    )

    if pair_avg is None and hybrid_avg is None:
        return fallback_method, _build_stats(None, None, None, None, None, None)
    if hybrid_avg is None:
        return "pair_dirichlet", _build_stats(pair_avg, pair_short_avg, pair_long_avg, None, None, None)
    if pair_avg is None:
        return "hybrid_pair_lgb", _build_stats(None, None, None, hybrid_avg, hybrid_short_avg, hybrid_long_avg)
    if hybrid_avg > pair_avg + float(switch_margin):
        return "hybrid_pair_lgb", _build_stats(
            pair_avg,
            pair_short_avg,
            pair_long_avg,
            hybrid_avg,
            hybrid_short_avg,
            hybrid_long_avg,
        )
    return "pair_dirichlet", _build_stats(
        pair_avg,
        pair_short_avg,
        pair_long_avg,
        hybrid_avg,
        hybrid_short_avg,
        hybrid_long_avg,
    )


def choose_pair_hybrid_prediction(
    *,
    pair_prediction: ModelPrediction,
    hybrid_prediction: ModelPrediction,
    pair_scores: list[float],
    hybrid_scores: list[float | None],
    lookback: int,
    short_lookback: int,
    short_weight: float,
    fallback_method: str,
    switch_margin: float,
) -> tuple[str, ModelPrediction, dict[str, float | None]]:
    chosen_method, stats = choose_pair_hybrid_method(
        pair_scores,
        hybrid_scores,
        lookback=lookback,
        short_lookback=short_lookback,
        short_weight=short_weight,
        fallback_method=fallback_method,
        switch_margin=switch_margin,
    )
    if chosen_method == "hybrid_pair_lgb":
        return chosen_method, hybrid_prediction, stats
    return "pair_dirichlet", pair_prediction, stats


def build_recent_score(
    scores: list[float | None],
    *,
    long_lookback: int,
    short_lookback: int,
    short_weight: float,
) -> tuple[float | None, float | None, float | None]:
    long_tail = [score for score in scores[-max(1, int(long_lookback)) :] if score is not None]
    short_tail = [score for score in scores[-max(1, int(short_lookback)) :] if score is not None]

    long_avg = float(mean(long_tail)) if long_tail else None
    short_avg = float(mean(short_tail)) if short_tail else None
    if long_avg is None and short_avg is None:
        return None, None, None
    if long_avg is None:
        return short_avg, short_avg, None
    if short_avg is None:
        return long_avg, None, long_avg
    weight = float(short_weight)
    combined = short_avg * weight + long_avg * (1.0 - weight)
    return combined, short_avg, long_avg


def _build_stats(
    pair_recent_avg: float | None,
    pair_short_avg: float | None,
    pair_long_avg: float | None,
    hybrid_recent_avg: float | None,
    hybrid_short_avg: float | None,
    hybrid_long_avg: float | None,
) -> dict[str, float | None]:
    return {
        "pair_recent_avg": pair_recent_avg,
        "pair_short_avg": pair_short_avg,
        "pair_long_avg": pair_long_avg,
        "hybrid_recent_avg": hybrid_recent_avg,
        "hybrid_short_avg": hybrid_short_avg,
        "hybrid_long_avg": hybrid_long_avg,
    }
