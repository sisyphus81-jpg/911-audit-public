from __future__ import annotations

from ..features.ml_matrix import build_xgb_feature_rows
from ..metrics.bhr import full_hit
from ..metrics.prob_metrics import number_brier_score
from ..metrics.wbhr88 import package88_weighted_bhr
from ..models import choose_pool_prediction, fit_lightgbm_pair_model, mix_pair_predictions, predict_pair_dirichlet
from ..models.lightgbm_pair import predict_from_trained_lightgbm
from ..package88 import build_package88_plan, package88_contains_truth_pair, resolve_package88_plan_params
from ..types import BackDraw, BacktestRecord, BacktestResult, ModelPrediction


def run_adaptive_pair_pool_backtest(
    draws: list[BackDraw],
    *,
    source_file: str,
    source_hash: str,
    min_train_draws: int,
    topk: int,
    random_state: int,
    short_lookback: int,
    long_lookback: int,
    short_weight: float,
    switch_margin: float,
    fallback_method: str,
    pair_base_params: dict[str, int | float],
    pair_alt_params: dict[str, int | float],
    pair_fast_params: dict[str, int | float],
    hybrid_base_blend: float,
    hybrid_alt_blend: float,
    hybrid_fast_blend: float,
    candidate_methods: list[str],
    lgb_params: dict[str, int | float],
    package88_params: dict[str, object],
    package_hit_bonus: float,
    method_short_lookbacks: dict[str, int],
    method_long_lookbacks: dict[str, int],
) -> BacktestResult:
    X, y, _issue_ids, _feature_names = build_xgb_feature_rows(draws, min_train_draws=min_train_draws)
    test_draws = draws[min_train_draws:]

    model = None
    class_index_map: dict[int, int] = {}
    score_history: dict[str, list[float | None]] = {name: [] for name in candidate_methods}
    package_hit_history: dict[str, list[float | None]] = {name: [] for name in candidate_methods}
    records: list[BacktestRecord] = []

    min_train_rows = int(lgb_params.get("min_train_rows", 1))
    retrain_every = int(lgb_params.get("retrain_every", 100))

    for index, draw in enumerate(test_draws):
        history_pairs = [item.back_numbers for item in draws[: min_train_draws + index]]

        pair_predictions: dict[str, ModelPrediction] = {
            "pair_base": predict_pair_dirichlet(
                history_pairs,
                window=int(pair_base_params["window"]),
                decay=float(pair_base_params["decay"]),
                gamma=float(pair_base_params["gamma"]),
                topk=topk,
            ),
            "pair_alt": predict_pair_dirichlet(
                history_pairs,
                window=int(pair_alt_params["window"]),
                decay=float(pair_alt_params["decay"]),
                gamma=float(pair_alt_params["gamma"]),
                topk=topk,
            ),
            "pair_fast": predict_pair_dirichlet(
                history_pairs,
                window=int(pair_fast_params["window"]),
                decay=float(pair_fast_params["decay"]),
                gamma=float(pair_fast_params["gamma"]),
                topk=topk,
            ),
        }
        predictions: dict[str, ModelPrediction] = {
            name: pair_predictions[name]
            for name in ("pair_base", "pair_alt", "pair_fast")
            if name in candidate_methods
        }

        lgb_prediction = None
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

        hybrid_specs = {
            "hybrid_base": ("pair_base", float(hybrid_base_blend)),
            "hybrid_alt": ("pair_alt", float(hybrid_alt_blend)),
            "hybrid_fast": ("pair_fast", float(hybrid_fast_blend)),
        }
        for name, (pair_name, blend) in hybrid_specs.items():
            if name not in candidate_methods:
                continue
            if lgb_prediction is None:
                predictions[name] = pair_predictions[pair_name]
            else:
                predictions[name] = mix_pair_predictions(
                    pair_predictions[pair_name],
                    lgb_prediction,
                    blend=blend,
                    topk=topk,
                    meta={"blend": blend, "pair_name": pair_name},
                )

        chosen_method, chosen_prediction, _stats = choose_pool_prediction(
            predictions,
            score_history,
            short_lookback=short_lookback,
            long_lookback=long_lookback,
            short_weight=short_weight,
            switch_margin=switch_margin,
            fallback_method=fallback_method,
            package_hit_history=package_hit_history,
            package_hit_bonus=float(package_hit_bonus),
            method_short_lookbacks=dict(method_short_lookbacks),
            method_long_lookbacks=dict(method_long_lookbacks),
        )
        chosen_plan = build_package88_plan(
            chosen_prediction,
            **resolve_package88_plan_params(package88_params, chosen_method),
        )
        chosen_package_score = package88_weighted_bhr(draw.back_numbers, chosen_plan)

        records.append(
            BacktestRecord(
                issue_id=draw.issue_id,
                draw_date=draw.draw_date,
                rule_version_id=draw.rule_version_id,
                truth_pair=draw.back_numbers,
                pred_pair=chosen_prediction.top1_pair,
                bhr=chosen_package_score,
                full_hit=full_hit(draw.back_numbers, chosen_prediction.top1_pair),
                topk_hit=tuple(sorted(draw.back_numbers)) in {item.pair for item in chosen_prediction.topk_pairs},
                selected_method=chosen_method,
                true_pair_score=chosen_prediction.pair_scores.get(tuple(sorted(draw.back_numbers))),
                number_brier=number_brier_score(draw.back_numbers, chosen_prediction.number_scores),
                package_hit=package88_contains_truth_pair(draw.back_numbers, chosen_plan),
                topk_pairs=chosen_prediction.topk_pairs,
            )
        )

        for method_name in candidate_methods:
            prediction = predictions[method_name]
            if method_name.startswith("hybrid_") and lgb_prediction is None:
                score_history[method_name].append(None)
                package_hit_history[method_name].append(None)
            else:
                method_plan = build_package88_plan(
                    prediction,
                    **resolve_package88_plan_params(package88_params, method_name),
                )
                score_history[method_name].append(
                    package88_weighted_bhr(draw.back_numbers, method_plan)
                )
                package_hit_history[method_name].append(
                    package88_contains_truth_pair(draw.back_numbers, method_plan)
                )

    return BacktestResult(
        method_name="adaptive_pair_pool",
        source_file=source_file,
        source_hash=source_hash,
        params={
            "short_lookback": int(short_lookback),
            "long_lookback": int(long_lookback),
            "short_weight": float(short_weight),
            "switch_margin": float(switch_margin),
            "fallback_method": fallback_method,
            "pair_base_params": dict(pair_base_params),
            "pair_alt_params": dict(pair_alt_params),
            "pair_fast_params": dict(pair_fast_params),
            "hybrid_base_blend": float(hybrid_base_blend),
            "hybrid_alt_blend": float(hybrid_alt_blend),
            "hybrid_fast_blend": float(hybrid_fast_blend),
            "candidate_methods": list(candidate_methods),
            "lgb_params": dict(lgb_params),
            "package88_params": dict(package88_params),
            "method_short_lookbacks": dict(method_short_lookbacks),
            "method_long_lookbacks": dict(method_long_lookbacks),
            "package_hit_bonus": float(package_hit_bonus),
            "primary_metric_name": "wbhr88",
            "primary_metric_label": "wBHR-88",
            "random_baseline_strategy": "random88",
            "random_baseline_value": 1.0 / 6.0,
            "package88_structure": {
                "singles": 5,
                "three_plus": "6+3",
                "seven_plus": "7+2",
                "expanded_bet_count": 44,
            },
        },
        min_train_draws=int(min_train_draws),
        topk=int(topk),
        draw_count=len(draws),
        records=records,
    )
