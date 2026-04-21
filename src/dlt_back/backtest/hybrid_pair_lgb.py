from __future__ import annotations

from ..features.ml_matrix import build_xgb_feature_rows
from ..metrics.bhr import back_hit_rate, full_hit
from ..metrics.prob_metrics import number_brier_score
from ..models import fit_lightgbm_pair_model, mix_pair_predictions, predict_pair_dirichlet
from ..models.lightgbm_pair import predict_from_trained_lightgbm
from ..types import BackDraw, BacktestRecord, BacktestResult


def run_hybrid_pair_lgb_backtest(
    draws: list[BackDraw],
    *,
    source_file: str,
    source_hash: str,
    min_train_draws: int,
    topk: int,
    random_state: int,
    blend: float,
    pair_params: dict[str, int | float],
    lgb_params: dict[str, int | float],
) -> BacktestResult:
    X, y, _issue_ids, _feature_names = build_xgb_feature_rows(draws, min_train_draws=min_train_draws)
    test_draws = draws[min_train_draws:]

    model = None
    class_index_map: dict[int, int] = {}
    records: list[BacktestRecord] = []
    min_train_rows = int(lgb_params.get("min_train_rows", 1))
    retrain_every = int(lgb_params.get("retrain_every", 100))

    for index, draw in enumerate(test_draws):
        if index < min_train_rows:
            continue

        if model is None or (index - min_train_rows) % retrain_every == 0:
            model, class_index_map = fit_lightgbm_pair_model(
                X[:index],
                y[:index],
                random_state=random_state,
                lgb_params=lgb_params,
            )

        history_pairs = [item.back_numbers for item in draws[: min_train_draws + index]]
        pair_prediction = predict_pair_dirichlet(
            history_pairs,
            window=int(pair_params["window"]),
            decay=float(pair_params["decay"]),
            gamma=float(pair_params["gamma"]),
            topk=topk,
        )
        lgb_prediction = predict_from_trained_lightgbm(
            model,
            X[index],
            topk=topk,
            class_index_map=class_index_map,
            meta={"retrain_every": retrain_every},
        )
        prediction = mix_pair_predictions(
            pair_prediction,
            lgb_prediction,
            blend=blend,
            topk=topk,
            meta={"blend": blend},
        )

        records.append(
            BacktestRecord(
                issue_id=draw.issue_id,
                draw_date=draw.draw_date,
                rule_version_id=draw.rule_version_id,
                truth_pair=draw.back_numbers,
                pred_pair=prediction.top1_pair,
                bhr=back_hit_rate(draw.back_numbers, prediction.top1_pair),
                full_hit=full_hit(draw.back_numbers, prediction.top1_pair),
                topk_hit=tuple(sorted(draw.back_numbers)) in {item.pair for item in prediction.topk_pairs},
                selected_method="hybrid_pair_lgb",
                true_pair_score=prediction.pair_scores.get(tuple(sorted(draw.back_numbers))),
                number_brier=number_brier_score(draw.back_numbers, prediction.number_scores),
                topk_pairs=prediction.topk_pairs,
            )
        )

    return BacktestResult(
        method_name="hybrid_pair_lgb",
        source_file=source_file,
        source_hash=source_hash,
        params={
            "blend": blend,
            "pair_params": dict(pair_params),
            "lgb_params": dict(lgb_params),
        },
        min_train_draws=int(min_train_draws),
        topk=int(topk),
        draw_count=len(draws),
        records=records,
    )
