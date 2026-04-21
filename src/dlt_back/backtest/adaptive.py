from __future__ import annotations

from collections.abc import Callable

from ..metrics.bhr import back_hit_rate, full_hit
from ..metrics.prob_metrics import number_brier_score
from ..models import build_adaptive_prediction, update_score_history
from ..types import BackDraw, BacktestRecord, BacktestResult, ModelPrediction


PredictorMap = dict[str, Callable[[list[tuple[int, int]], int], ModelPrediction]]


def run_adaptive_backtest(
    draws: list[BackDraw],
    *,
    method_name: str,
    predictors: PredictorMap,
    source_file: str,
    source_hash: str,
    params: dict[str, object],
    min_train_draws: int,
    topk: int,
    lookback: int,
    fallback_method: str,
) -> BacktestResult:
    records: list[BacktestRecord] = []
    score_history: dict[str, list[float]] = {name: [] for name in predictors}
    start_index = max(1, int(min_train_draws))

    for index in range(start_index, len(draws)):
        history_pairs = [draw.back_numbers for draw in draws[:index]]
        current = draws[index]
        predictions = {
            name: predictor(history_pairs, topk)
            for name, predictor in predictors.items()
        }
        chosen_method, chosen_prediction = build_adaptive_prediction(
            predictions,
            score_history,
            lookback=lookback,
            fallback_method=fallback_method,
        )

        bhr_value = back_hit_rate(current.back_numbers, chosen_prediction.top1_pair)
        topk_pairs = tuple(item.pair for item in chosen_prediction.topk_pairs)

        records.append(
            BacktestRecord(
                issue_id=current.issue_id,
                draw_date=current.draw_date,
                rule_version_id=current.rule_version_id,
                selected_method=chosen_method,
                truth_pair=current.back_numbers,
                pred_pair=chosen_prediction.top1_pair,
                bhr=bhr_value,
                full_hit=full_hit(current.back_numbers, chosen_prediction.top1_pair),
                topk_hit=tuple(sorted(current.back_numbers)) in topk_pairs,
                true_pair_score=chosen_prediction.pair_scores.get(tuple(sorted(current.back_numbers))),
                number_brier=number_brier_score(current.back_numbers, chosen_prediction.number_scores),
                topk_pairs=chosen_prediction.topk_pairs,
            )
        )

        update_score_history(score_history, predictions, current.back_numbers)

    return BacktestResult(
        method_name=method_name,
        source_file=source_file,
        source_hash=source_hash,
        params=params,
        min_train_draws=start_index,
        topk=int(topk),
        draw_count=len(draws),
        records=records,
    )
