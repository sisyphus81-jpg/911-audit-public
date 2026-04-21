from __future__ import annotations

from collections.abc import Callable

from ..metrics.bhr import back_hit_rate, full_hit
from ..metrics.prob_metrics import number_brier_score, pair_log_loss
from ..types import BackDraw, BacktestRecord, BacktestResult, ModelPrediction


Predictor = Callable[[list[tuple[int, int]], int], ModelPrediction]


def run_rolling_backtest(
    draws: list[BackDraw],
    *,
    method_name: str,
    predictor: Predictor,
    source_file: str,
    source_hash: str,
    params: dict[str, object],
    min_train_draws: int,
    topk: int,
) -> BacktestResult:
    records: list[BacktestRecord] = []
    start_index = max(1, int(min_train_draws))

    for index in range(start_index, len(draws)):
        history_pairs = [draw.back_numbers for draw in draws[:index]]
        current = draws[index]
        prediction = predictor(history_pairs, topk)

        bhr_value = back_hit_rate(current.back_numbers, prediction.top1_pair)
        topk_pairs = tuple(item.pair for item in prediction.topk_pairs)

        record = BacktestRecord(
            issue_id=current.issue_id,
            draw_date=current.draw_date,
            rule_version_id=current.rule_version_id,
            selected_method=method_name,
            truth_pair=current.back_numbers,
            pred_pair=prediction.top1_pair,
            bhr=bhr_value,
            full_hit=full_hit(current.back_numbers, prediction.top1_pair),
            topk_hit=tuple(sorted(current.back_numbers)) in topk_pairs,
            true_pair_score=prediction.pair_scores.get(tuple(sorted(current.back_numbers))),
            number_brier=number_brier_score(current.back_numbers, prediction.number_scores),
            topk_pairs=prediction.topk_pairs,
        )
        records.append(record)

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


def predict_next_issue(
    draws: list[BackDraw],
    predictor: Predictor,
    *,
    topk: int,
) -> ModelPrediction:
    history_pairs = [draw.back_numbers for draw in draws]
    return predictor(history_pairs, topk)
