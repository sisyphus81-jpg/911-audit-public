from __future__ import annotations

from ..features.ml_matrix import build_xgb_feature_rows
from ..metrics.bhr import back_hit_rate, full_hit
from ..metrics.prob_metrics import number_brier_score
from ..models import choose_pair_hybrid_prediction, fit_lightgbm_pair_model, mix_pair_predictions, predict_pair_dirichlet
from ..models.lightgbm_pair import predict_from_trained_lightgbm
from ..types import BackDraw, BacktestRecord, BacktestResult


def run_adaptive_pair_hybrid_backtest(
    draws: list[BackDraw],
    *,
    source_file: str,
    source_hash: str,
    min_train_draws: int,
    topk: int,
    random_state: int,
    lookback: int,
    short_lookback: int,
    short_weight: float,
    fallback_method: str,
    switch_margin: float,
    blend: float,
    pair_params: dict[str, int | float],
    lgb_params: dict[str, int | float],
) -> BacktestResult:
    X, y, _issue_ids, _feature_names = build_xgb_feature_rows(draws, min_train_draws=min_train_draws)
    test_draws = draws[min_train_draws:]

    model = None
    class_index_map: dict[int, int] = {}
    pair_scores_history: list[float] = []
    hybrid_scores_history: list[float | None] = []
    records: list[BacktestRecord] = []

    min_train_rows = int(lgb_params.get("min_train_rows", 1))
    retrain_every = int(lgb_params.get("retrain_every", 100))

    for index, draw in enumerate(test_draws):
        history_pairs = [item.back_numbers for item in draws[: min_train_draws + index]]
        pair_prediction = predict_pair_dirichlet(
            history_pairs,
            window=int(pair_params["window"]),
            decay=float(pair_params["decay"]),
            gamma=float(pair_params["gamma"]),
            topk=topk,
        )

        hybrid_prediction = None
        if index >= min_train_rows:
            if model is None or (index - min_train_rows) % retrain_every == 0:
                model, class_index_map = fit_lightgbm_pair_model(
                    X[:index],
                    y[:index],
                    random_state=random_state,
                    lgb_params=lgb_params,
                )
            lgb_prediction = predict_from_trained_lightgbm(
                model,
                X[index],
                topk=topk,
                class_index_map=class_index_map,
                meta={"retrain_every": retrain_every},
            )
            hybrid_prediction = mix_pair_predictions(
                pair_prediction,
                lgb_prediction,
                blend=blend,
                topk=topk,
                meta={"blend": blend},
            )

        if hybrid_prediction is None:
            chosen_method = "pair_dirichlet"
            chosen_prediction = pair_prediction
        else:
            chosen_method, chosen_prediction, _stats = choose_pair_hybrid_prediction(
                pair_prediction=pair_prediction,
                hybrid_prediction=hybrid_prediction,
                pair_scores=pair_scores_history,
                hybrid_scores=hybrid_scores_history,
                lookback=lookback,
                short_lookback=short_lookback,
                short_weight=short_weight,
                fallback_method=fallback_method,
                switch_margin=switch_margin,
            )

        records.append(
            BacktestRecord(
                issue_id=draw.issue_id,
                draw_date=draw.draw_date,
                rule_version_id=draw.rule_version_id,
                truth_pair=draw.back_numbers,
                pred_pair=chosen_prediction.top1_pair,
                bhr=back_hit_rate(draw.back_numbers, chosen_prediction.top1_pair),
                full_hit=full_hit(draw.back_numbers, chosen_prediction.top1_pair),
                topk_hit=tuple(sorted(draw.back_numbers)) in {item.pair for item in chosen_prediction.topk_pairs},
                selected_method=chosen_method,
                true_pair_score=chosen_prediction.pair_scores.get(tuple(sorted(draw.back_numbers))),
                number_brier=number_brier_score(draw.back_numbers, chosen_prediction.number_scores),
                topk_pairs=chosen_prediction.topk_pairs,
            )
        )

        pair_scores_history.append(back_hit_rate(draw.back_numbers, pair_prediction.top1_pair))
        hybrid_scores_history.append(
            None if hybrid_prediction is None else back_hit_rate(draw.back_numbers, hybrid_prediction.top1_pair)
        )

    return BacktestResult(
        method_name="adaptive_pair_hybrid",
        source_file=source_file,
        source_hash=source_hash,
        params={
            "lookback": int(lookback),
            "short_lookback": int(short_lookback),
            "short_weight": float(short_weight),
            "fallback_method": fallback_method,
            "switch_margin": float(switch_margin),
            "blend": blend,
            "pair_params": dict(pair_params),
            "lgb_params": dict(lgb_params),
            "candidate_methods": ["pair_dirichlet", "hybrid_pair_lgb"],
        },
        min_train_draws=int(min_train_draws),
        topk=int(topk),
        draw_count=len(draws),
        records=records,
    )
