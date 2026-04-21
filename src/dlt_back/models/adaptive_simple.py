from __future__ import annotations

from statistics import mean

from ..metrics.bhr import back_hit_rate
from ..types import ModelPrediction


def pick_best_method_name(
    score_history: dict[str, list[float]],
    *,
    lookback: int,
    fallback_method: str,
) -> str:
    if not score_history:
        return fallback_method

    candidates: list[tuple[float, str]] = []
    for method_name, scores in score_history.items():
        recent_scores = scores[-max(1, int(lookback)) :]
        avg_score = mean(recent_scores) if recent_scores else 0.0
        candidates.append((avg_score, method_name))
    candidates.sort(key=lambda item: (item[0], item[1]))
    return candidates[-1][1] if candidates else fallback_method


def build_adaptive_prediction(
    predictions: dict[str, ModelPrediction],
    score_history: dict[str, list[float]],
    *,
    lookback: int,
    fallback_method: str,
) -> tuple[str, ModelPrediction]:
    chosen_method = pick_best_method_name(
        score_history,
        lookback=lookback,
        fallback_method=fallback_method,
    )
    return chosen_method, predictions[chosen_method]


def update_score_history(
    score_history: dict[str, list[float]],
    predictions: dict[str, ModelPrediction],
    truth_pair: tuple[int, int],
) -> None:
    for method_name, prediction in predictions.items():
        score_history.setdefault(method_name, []).append(
            back_hit_rate(truth_pair, prediction.top1_pair)
        )
