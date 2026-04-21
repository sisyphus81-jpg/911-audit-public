from __future__ import annotations

from statistics import mean

from ..types import ModelPrediction


def build_weighted_recent_score(
    scores: list[float | None],
    *,
    short_lookback: int,
    long_lookback: int,
    short_weight: float,
) -> tuple[float | None, float | None, float | None]:
    short_tail = [score for score in scores[-max(1, int(short_lookback)) :] if score is not None]
    long_tail = [score for score in scores[-max(1, int(long_lookback)) :] if score is not None]

    short_avg = float(mean(short_tail)) if short_tail else None
    long_avg = float(mean(long_tail)) if long_tail else None
    if short_avg is None and long_avg is None:
        return None, None, None
    if short_avg is None:
        return long_avg, None, long_avg
    if long_avg is None:
        return short_avg, short_avg, None
    weight = float(short_weight)
    combined = short_avg * weight + long_avg * (1.0 - weight)
    return combined, short_avg, long_avg


def choose_pool_method(
    score_history: dict[str, list[float | None]],
    *,
    short_lookback: int,
    long_lookback: int,
    short_weight: float,
    switch_margin: float,
    fallback_method: str,
    package_hit_history: dict[str, list[float | None]] | None = None,
    package_hit_bonus: float = 0.0,
    method_short_lookbacks: dict[str, int] | None = None,
    method_long_lookbacks: dict[str, int] | None = None,
) -> tuple[str, dict[str, dict[str, float | None]]]:
    candidate_stats: dict[str, dict[str, float | None]] = {}
    best_name = fallback_method
    best_value = None

    for method_name, scores in score_history.items():
        method_short = int((method_short_lookbacks or {}).get(method_name, short_lookback))
        method_long = int((method_long_lookbacks or {}).get(method_name, long_lookback))
        combined, short_avg, long_avg = build_weighted_recent_score(
            scores,
            short_lookback=method_short,
            long_lookback=method_long,
            short_weight=short_weight,
        )
        package_hit_short_avg = None
        if package_hit_history and method_name in package_hit_history:
            package_hit_tail = [
                value
                for value in package_hit_history[method_name][-max(1, method_short) :]
                if value is not None
            ]
            if package_hit_tail:
                package_hit_short_avg = float(mean(package_hit_tail))
                if combined is not None:
                    combined += float(package_hit_bonus) * package_hit_short_avg
        candidate_stats[method_name] = {
            "recent_avg": combined,
            "short_avg": short_avg,
            "long_avg": long_avg,
            "package_hit_short_avg": package_hit_short_avg,
            "used_short_lookback": float(method_short),
            "used_long_lookback": float(method_long),
        }
        if combined is None:
            continue
        if best_value is None or combined > best_value + float(switch_margin):
            best_name = method_name
            best_value = combined

    return best_name, candidate_stats


def choose_pool_prediction(
    predictions: dict[str, ModelPrediction],
    score_history: dict[str, list[float | None]],
    *,
    short_lookback: int,
    long_lookback: int,
    short_weight: float,
    switch_margin: float,
    fallback_method: str,
    package_hit_history: dict[str, list[float | None]] | None = None,
    package_hit_bonus: float = 0.0,
    method_short_lookbacks: dict[str, int] | None = None,
    method_long_lookbacks: dict[str, int] | None = None,
) -> tuple[str, ModelPrediction, dict[str, dict[str, float | None]]]:
    chosen_method, stats = choose_pool_method(
        score_history,
        short_lookback=short_lookback,
        long_lookback=long_lookback,
        short_weight=short_weight,
        switch_margin=switch_margin,
        fallback_method=fallback_method,
        package_hit_history=package_hit_history,
        package_hit_bonus=package_hit_bonus,
        method_short_lookbacks=method_short_lookbacks,
        method_long_lookbacks=method_long_lookbacks,
    )
    return chosen_method, predictions[chosen_method], stats
