from __future__ import annotations

import argparse
import json
import sys
import warnings
from datetime import datetime
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.dlt_back.backtest import predict_next_issue
from src.dlt_back.clean import attach_rule_versions, normalize_back_draw_rows
from src.dlt_back.features.ml_matrix import build_xgb_feature_rows
from src.dlt_back.io import file_sha256, load_clean_rows, resolve_source_file
from src.dlt_back.metrics import back_hit_rate
from src.dlt_back.metrics.wbhr88 import package88_weighted_bhr
from src.dlt_back.models import (
    DEFAULT_HYBRID_LGB_PARAMS,
    DEFAULT_HYBRID_PAIR_PARAMS,
    build_hybrid_pair_lgb_prediction,
    choose_pool_prediction,
    choose_pair_hybrid_prediction,
    fit_lightgbm_pair_model,
    pick_best_method_name,
    mix_pair_predictions,
    predict_ewma,
    predict_hazard,
    predict_pair_dirichlet,
)
from src.dlt_back.models.lightgbm_pair import predict_from_trained_lightgbm
from src.dlt_back.package88 import (
    build_package88_plan,
    expand_package88_bets,
    package88_contains_truth_pair,
    package88_plan_to_dict,
    resolve_package88_plan_params,
)
from src.utils import AppConfig, PathManager, setup_logging


def next_issue_id(current_issue_id: str) -> str:
    return str(int(current_issue_id) + 1).zfill(len(current_issue_id))


def build_predictor(config: AppConfig, method_name: str):
    if method_name == "ewma":
        ewma_cfg = config.get("backtest.ewma", {})
        return (
            lambda history_pairs, topk: predict_ewma(
                history_pairs,
                window=int(ewma_cfg.get("window", 200)),
                decay=float(ewma_cfg.get("decay", 0.02)),
                alpha=float(ewma_cfg.get("alpha", 1.0)),
                topk=topk,
            ),
            {
                "window": int(ewma_cfg.get("window", 200)),
                "decay": float(ewma_cfg.get("decay", 0.02)),
                "alpha": float(ewma_cfg.get("alpha", 1.0)),
            },
        )

    if method_name == "hazard":
        hazard_cfg = config.get("backtest.hazard", {})
        return (
            lambda history_pairs, topk: predict_hazard(
                history_pairs,
                max_gap=int(hazard_cfg.get("max_gap", 60)),
                beta=float(hazard_cfg.get("beta", 3.0)),
                topk=topk,
            ),
            {
                "max_gap": int(hazard_cfg.get("max_gap", 60)),
                "beta": float(hazard_cfg.get("beta", 3.0)),
            },
        )

    pair_cfg = config.get("backtest.pair", {})
    return (
        lambda history_pairs, topk: predict_pair_dirichlet(
            history_pairs,
            window=int(pair_cfg.get("window", 200)),
            decay=float(pair_cfg.get("decay", 0.02)),
            gamma=float(pair_cfg.get("gamma", 1.0)),
            topk=topk,
        ),
        {
            "window": int(pair_cfg.get("window", 200)),
            "decay": float(pair_cfg.get("decay", 0.02)),
            "gamma": float(pair_cfg.get("gamma", 1.0)),
        },
    )


def build_base_predictors(config: AppConfig):
    return {
        "ewma": build_predictor(config, "ewma"),
        "hazard": build_predictor(config, "hazard"),
        "pair_dirichlet": build_predictor(config, "pair_dirichlet"),
    }


def build_hybrid_params(config: AppConfig) -> dict[str, object]:
    hybrid_cfg = config.get("backtest.hybrid_pair_lgb", {})
    return {
        "blend": float(hybrid_cfg.get("blend", 0.1)),
        "pair_params": {
            "window": int(hybrid_cfg.get("pair_window", DEFAULT_HYBRID_PAIR_PARAMS["window"])),
            "decay": float(hybrid_cfg.get("pair_decay", DEFAULT_HYBRID_PAIR_PARAMS["decay"])),
            "gamma": float(hybrid_cfg.get("pair_gamma", DEFAULT_HYBRID_PAIR_PARAMS["gamma"])),
        },
        "lgb_params": {
            "n_estimators": int(hybrid_cfg.get("n_estimators", DEFAULT_HYBRID_LGB_PARAMS["n_estimators"])),
            "learning_rate": float(hybrid_cfg.get("learning_rate", DEFAULT_HYBRID_LGB_PARAMS["learning_rate"])),
            "num_leaves": int(hybrid_cfg.get("num_leaves", DEFAULT_HYBRID_LGB_PARAMS["num_leaves"])),
            "max_depth": int(hybrid_cfg.get("max_depth", DEFAULT_HYBRID_LGB_PARAMS["max_depth"])),
            "subsample": float(hybrid_cfg.get("subsample", DEFAULT_HYBRID_LGB_PARAMS["subsample"])),
            "colsample_bytree": float(hybrid_cfg.get("colsample_bytree", DEFAULT_HYBRID_LGB_PARAMS["colsample_bytree"])),
            "reg_lambda": float(hybrid_cfg.get("reg_lambda", DEFAULT_HYBRID_LGB_PARAMS["reg_lambda"])),
            "retrain_every": int(hybrid_cfg.get("retrain_every", DEFAULT_HYBRID_LGB_PARAMS["retrain_every"])),
            "min_train_rows": int(hybrid_cfg.get("min_train_rows", DEFAULT_HYBRID_LGB_PARAMS["min_train_rows"])),
        },
    }


def build_adaptive_pair_hybrid_params(config: AppConfig) -> dict[str, object]:
    return {
        "lookback": int(config.get("backtest.adaptive_pair_hybrid_lookback", 240)),
        "short_lookback": int(config.get("backtest.adaptive_pair_hybrid_short_lookback", 30)),
        "short_weight": float(config.get("backtest.adaptive_pair_hybrid_short_weight", 0.0)),
        "fallback_method": str(config.get("backtest.adaptive_pair_hybrid_fallback_method", "pair_dirichlet")),
        "switch_margin": float(config.get("backtest.adaptive_pair_hybrid_switch_margin", 0.0)),
    }


def build_adaptive_pair_pool_params(config: AppConfig) -> dict[str, object]:
    pool_cfg = config.get("backtest.adaptive_pair_pool", {})
    return {
        "short_lookback": int(config.get("backtest.adaptive_pair_pool_short_lookback", 30)),
        "long_lookback": int(config.get("backtest.adaptive_pair_pool_long_lookback", 320)),
        "short_weight": float(config.get("backtest.adaptive_pair_pool_short_weight", 0.2)),
        "switch_margin": float(config.get("backtest.adaptive_pair_pool_switch_margin", 0.0005)),
        "fallback_method": str(config.get("backtest.adaptive_pair_pool_fallback_method", "pair_base")),
        "candidate_methods": list(pool_cfg.get("candidate_methods", ["pair_base", "pair_alt", "hybrid_base"])),
        "pair_base_params": {
            "window": int(pool_cfg.get("pair_base_window", 300)),
            "decay": float(pool_cfg.get("pair_base_decay", 0.01)),
            "gamma": float(pool_cfg.get("pair_base_gamma", 1.0)),
        },
        "pair_alt_params": {
            "window": int(pool_cfg.get("pair_alt_window", 200)),
            "decay": float(pool_cfg.get("pair_alt_decay", 0.015)),
            "gamma": float(pool_cfg.get("pair_alt_gamma", 1.0)),
        },
        "pair_fast_params": {
            "window": int(pool_cfg.get("pair_fast_window", 300)),
            "decay": float(pool_cfg.get("pair_fast_decay", 0.015)),
            "gamma": float(pool_cfg.get("pair_fast_gamma", 1.0)),
        },
        "hybrid_base_blend": float(pool_cfg.get("hybrid_base_blend", 0.1)),
        "hybrid_alt_blend": float(pool_cfg.get("hybrid_alt_blend", 0.1)),
        "hybrid_fast_blend": float(pool_cfg.get("hybrid_fast_blend", 0.1)),
        "package_hit_bonus": float(pool_cfg.get("package_hit_bonus", 0.0)),
        "method_short_lookbacks": dict(pool_cfg.get("method_short_lookbacks", {})),
        "method_long_lookbacks": dict(pool_cfg.get("method_long_lookbacks", {})),
    }


def build_package88_params(config: AppConfig) -> dict[str, object]:
    package_cfg = config.get("backtest.package88", {})
    return {
        "strategy": str(package_cfg.get("strategy", "search")),
        "singles_count": int(package_cfg.get("singles_count", 5)),
        "exclude_pair7_from_singles": bool(package_cfg.get("exclude_pair7_from_singles", True)),
        "coverage_bonus": float(package_cfg.get("coverage_bonus", 0.1)),
        "pair_candidate_limit": int(package_cfg.get("pair_candidate_limit", 10)),
        "number_pool_limit": int(package_cfg.get("number_pool_limit", 7)),
        "exclude_selected_from_singles": bool(package_cfg.get("exclude_selected_from_singles", True)),
        "profile_pool_size": int(package_cfg.get("profile_pool_size", 10)),
        "profile_source_limit": int(package_cfg.get("profile_source_limit", 30)),
        "profile_head_keep": int(package_cfg.get("profile_head_keep", 4)),
        "profile_tail_start": int(package_cfg.get("profile_tail_start", 6)),
        "profile_coverage_bonus": float(package_cfg.get("profile_coverage_bonus", 0.35)),
        "profile_number_weight": float(package_cfg.get("profile_number_weight", 0.2)),
        "optimize_pair7_limit": int(package_cfg.get("optimize_pair7_limit", 5)),
        "optimize_triple_candidate_limit": int(package_cfg.get("optimize_triple_candidate_limit", 20)),
        "optimize_single_candidate_limit": int(package_cfg.get("optimize_single_candidate_limit", 8)),
        "optimize_cover_source_limit": int(package_cfg.get("optimize_cover_source_limit", 18)),
        "optimize_init_strategy": str(package_cfg.get("optimize_init_strategy", "singles_cover")),
        "optimize_keep_pair7": bool(package_cfg.get("optimize_keep_pair7", False)),
        "optimize_keep_triple": bool(package_cfg.get("optimize_keep_triple", False)),
        "optimize_avoid_pair7_in_triple": bool(package_cfg.get("optimize_avoid_pair7_in_triple", True)),
        "optimize_pair_mass_weight": float(package_cfg.get("optimize_pair_mass_weight", 0.2)),
        "optimize_top_pool_target": int(package_cfg.get("optimize_top_pool_target", 10)),
        "optimize_top_pool_bonus": float(package_cfg.get("optimize_top_pool_bonus", 0.015)),
        "optimize_unique_number_bonus": float(package_cfg.get("optimize_unique_number_bonus", 0.02)),
        "optimize_min_unique_numbers": int(package_cfg.get("optimize_min_unique_numbers", 8)),
        "optimize_max_pair_weight_ratio": float(package_cfg.get("optimize_max_pair_weight_ratio", 0.49)),
        "optimize_pair_concentration_penalty": float(package_cfg.get("optimize_pair_concentration_penalty", 0.3)),
        "optimize_max_number_exposure_ratio": float(package_cfg.get("optimize_max_number_exposure_ratio", 0.75)),
        "optimize_number_concentration_penalty": float(package_cfg.get("optimize_number_concentration_penalty", 0.08)),
        "method_overrides": dict(package_cfg.get("method_overrides", {})),
    }


def main() -> None:
    warnings.filterwarnings(
        "ignore",
        message="X does not have valid feature names, but LGBMClassifier was fitted with feature names",
    )

    parser = argparse.ArgumentParser(description="大乐透后区下一期预测脚本")
    parser.add_argument(
        "--method",
        choices=["ewma", "hazard", "pair_dirichlet", "adaptive_simple", "hybrid_pair_lgb", "adaptive_pair_hybrid", "adaptive_pair_pool"],
        default="ewma",
    )
    parser.add_argument("--source-file", default=None)
    parser.add_argument("--topk", type=int, default=None)
    args = parser.parse_args()

    config = AppConfig(ROOT_DIR)
    paths = PathManager(config)
    paths.ensure_dirs()
    setup_logging(paths.logs_dir, level=str(config.get("app.log_level", "INFO")))

    if args.topk is not None:
        config.set("backtest.topk", int(args.topk))

    source_path = resolve_source_file(
        ROOT_DIR,
        source_file=args.source_file,
        pattern=str(config.get("backtest.source_pattern", "data/raw/dlt_clean_*.json")),
    )
    source_hash = file_sha256(source_path)
    rows = load_clean_rows(source_path)
    draws = normalize_back_draw_rows(rows, source_path, source_hash)
    draws = attach_rule_versions(draws, config.get("backtest.rule_versions", []))
    package88_params = build_package88_params(config)
    final_package88_params = resolve_package88_plan_params(package88_params)

    if args.method == "adaptive_simple":
        base_predictors = build_base_predictors(config)
        score_history: dict[str, list[float]] = {name: [] for name in base_predictors}
        for index in range(int(config.get("backtest.min_train_draws", 300)), len(draws)):
            history_pairs = [draw.back_numbers for draw in draws[:index]]
            truth_pair = draws[index].back_numbers
            per_method = {
                name: predictor(history_pairs, int(config.get("backtest.topk", 5)))
                for name, (predictor, _) in base_predictors.items()
            }
            for name, prediction_item in per_method.items():
                score_history.setdefault(name, []).append(back_hit_rate(truth_pair, prediction_item.top1_pair))

        latest_history = [draw.back_numbers for draw in draws]
        current_predictions = {
            name: predictor(latest_history, int(config.get("backtest.topk", 5)))
            for name, (predictor, _) in base_predictors.items()
        }
        chosen_method = pick_best_method_name(
            score_history,
            lookback=int(config.get("backtest.adaptive_lookback", 30)),
            fallback_method=str(config.get("backtest.adaptive_start_method", "pair_dirichlet")),
        )
        prediction = current_predictions[chosen_method]
        model_params = {
            "adaptive_lookback": int(config.get("backtest.adaptive_lookback", 30)),
            "chosen_method": chosen_method,
            "base_methods": list(base_predictors.keys()),
        }
    elif args.method == "adaptive_pair_hybrid":
        adaptive_pair_hybrid_params = build_adaptive_pair_hybrid_params(config)
        hybrid_params = build_hybrid_params(config)

        X, y, _issue_ids, _feature_names = build_xgb_feature_rows(
            draws,
            min_train_draws=int(config.get("backtest.min_train_draws", 300)),
        )
        test_draws = draws[int(config.get("backtest.min_train_draws", 300)) :]
        min_train_rows = int(hybrid_params["lgb_params"]["min_train_rows"])
        retrain_every = int(hybrid_params["lgb_params"]["retrain_every"])

        model = None
        class_index_map: dict[int, int] = {}
        pair_scores_history: list[float] = []
        hybrid_scores_history: list[float | None] = []

        for index, draw in enumerate(test_draws):
            history_pairs = [item.back_numbers for item in draws[: int(config.get("backtest.min_train_draws", 300)) + index]]
            pair_prediction_hist = predict_pair_dirichlet(
                history_pairs,
                window=int(hybrid_params["pair_params"]["window"]),
                decay=float(hybrid_params["pair_params"]["decay"]),
                gamma=float(hybrid_params["pair_params"]["gamma"]),
                topk=int(config.get("backtest.topk", 5)),
            )
            pair_scores_history.append(back_hit_rate(draw.back_numbers, pair_prediction_hist.top1_pair))

            if index < min_train_rows:
                hybrid_scores_history.append(None)
                continue

            if model is None or (index - min_train_rows) % retrain_every == 0:
                model, class_index_map = fit_lightgbm_pair_model(
                    X[:index],
                    y[:index],
                    random_state=int(config.get("backtest.random_seed", 42)),
                    lgb_params=dict(hybrid_params["lgb_params"]),
                )
            lgb_prediction_hist = predict_from_trained_lightgbm(
                model,
                X[index],
                topk=int(config.get("backtest.topk", 5)),
                class_index_map=class_index_map,
                meta={"retrain_every": retrain_every},
            )
            hybrid_prediction_hist = mix_pair_predictions(
                pair_prediction_hist,
                lgb_prediction_hist,
                blend=float(hybrid_params["blend"]),
                topk=int(config.get("backtest.topk", 5)),
            )
            hybrid_scores_history.append(back_hit_rate(draw.back_numbers, hybrid_prediction_hist.top1_pair))

        pair_prediction = predict_next_issue(
            draws,
            predictor=lambda history_pairs, topk: predict_pair_dirichlet(
                history_pairs,
                window=int(hybrid_params["pair_params"]["window"]),
                decay=float(hybrid_params["pair_params"]["decay"]),
                gamma=float(hybrid_params["pair_params"]["gamma"]),
                topk=topk,
            ),
            topk=int(config.get("backtest.topk", 5)),
        )
        hybrid_prediction = build_hybrid_pair_lgb_prediction(
            draws,
            min_train_draws=int(config.get("backtest.min_train_draws", 300)),
            topk=int(config.get("backtest.topk", 5)),
            random_state=int(config.get("backtest.random_seed", 42)),
            blend=float(hybrid_params["blend"]),
            pair_params=dict(hybrid_params["pair_params"]),
            lgb_params=dict(hybrid_params["lgb_params"]),
        )
        chosen_method, prediction, recent_stats = choose_pair_hybrid_prediction(
            pair_prediction=pair_prediction,
            hybrid_prediction=hybrid_prediction,
            pair_scores=pair_scores_history,
            hybrid_scores=hybrid_scores_history,
            lookback=int(adaptive_pair_hybrid_params["lookback"]),
            short_lookback=int(adaptive_pair_hybrid_params["short_lookback"]),
            short_weight=float(adaptive_pair_hybrid_params["short_weight"]),
            fallback_method=str(adaptive_pair_hybrid_params["fallback_method"]),
            switch_margin=float(adaptive_pair_hybrid_params["switch_margin"]),
        )
        model_params = {
            "lookback": int(adaptive_pair_hybrid_params["lookback"]),
            "short_lookback": int(adaptive_pair_hybrid_params["short_lookback"]),
            "short_weight": float(adaptive_pair_hybrid_params["short_weight"]),
            "fallback_method": str(adaptive_pair_hybrid_params["fallback_method"]),
            "switch_margin": float(adaptive_pair_hybrid_params["switch_margin"]),
            "chosen_method": chosen_method,
            "pair_recent_avg": recent_stats["pair_recent_avg"],
            "hybrid_recent_avg": recent_stats["hybrid_recent_avg"],
            "blend": hybrid_params["blend"],
            "pair_params": hybrid_params["pair_params"],
            "lgb_params": hybrid_params["lgb_params"],
            "estimated_next_draw_date": hybrid_prediction.meta.get("estimated_next_draw_date"),
        }
    elif args.method == "adaptive_pair_pool":
        adaptive_pair_pool_params = build_adaptive_pair_pool_params(config)
        hybrid_params = build_hybrid_params(config)

        X, y, _issue_ids, _feature_names = build_xgb_feature_rows(
            draws,
            min_train_draws=int(config.get("backtest.min_train_draws", 300)),
        )
        test_draws = draws[int(config.get("backtest.min_train_draws", 300)) :]
        min_train_rows = int(hybrid_params["lgb_params"]["min_train_rows"])
        retrain_every = int(hybrid_params["lgb_params"]["retrain_every"])

        model = None
        class_index_map: dict[int, int] = {}
        score_history: dict[str, list[float | None]] = {
            name: []
            for name in adaptive_pair_pool_params["candidate_methods"]
        }
        package_hit_history: dict[str, list[float | None]] = {
            name: []
            for name in adaptive_pair_pool_params["candidate_methods"]
        }

        for index, draw in enumerate(test_draws):
            history_pairs = [item.back_numbers for item in draws[: int(config.get("backtest.min_train_draws", 300)) + index]]
            pair_base_hist = predict_pair_dirichlet(
                history_pairs,
                window=int(adaptive_pair_pool_params["pair_base_params"]["window"]),
                decay=float(adaptive_pair_pool_params["pair_base_params"]["decay"]),
                gamma=float(adaptive_pair_pool_params["pair_base_params"]["gamma"]),
                topk=int(config.get("backtest.topk", 5)),
            )
            pair_alt_hist = predict_pair_dirichlet(
                history_pairs,
                window=int(adaptive_pair_pool_params["pair_alt_params"]["window"]),
                decay=float(adaptive_pair_pool_params["pair_alt_params"]["decay"]),
                gamma=float(adaptive_pair_pool_params["pair_alt_params"]["gamma"]),
                topk=int(config.get("backtest.topk", 5)),
            )
            pair_fast_hist = predict_pair_dirichlet(
                history_pairs,
                window=int(adaptive_pair_pool_params["pair_fast_params"]["window"]),
                decay=float(adaptive_pair_pool_params["pair_fast_params"]["decay"]),
                gamma=float(adaptive_pair_pool_params["pair_fast_params"]["gamma"]),
                topk=int(config.get("backtest.topk", 5)),
            )
            if "pair_base" in score_history:
                pair_base_plan = build_package88_plan(
                    pair_base_hist,
                    **resolve_package88_plan_params(package88_params, "pair_base"),
                )
                score_history["pair_base"].append(
                    package88_weighted_bhr(draw.back_numbers, pair_base_plan)
                )
                package_hit_history["pair_base"].append(
                    package88_contains_truth_pair(draw.back_numbers, pair_base_plan)
                )
            if "pair_alt" in score_history:
                pair_alt_plan = build_package88_plan(
                    pair_alt_hist,
                    **resolve_package88_plan_params(package88_params, "pair_alt"),
                )
                score_history["pair_alt"].append(
                    package88_weighted_bhr(draw.back_numbers, pair_alt_plan)
                )
                package_hit_history["pair_alt"].append(
                    package88_contains_truth_pair(draw.back_numbers, pair_alt_plan)
                )
            if "pair_fast" in score_history:
                pair_fast_plan = build_package88_plan(
                    pair_fast_hist,
                    **resolve_package88_plan_params(package88_params, "pair_fast"),
                )
                score_history["pair_fast"].append(
                    package88_weighted_bhr(draw.back_numbers, pair_fast_plan)
                )
                package_hit_history["pair_fast"].append(
                    package88_contains_truth_pair(draw.back_numbers, pair_fast_plan)
                )

            if index < min_train_rows:
                for name in ("hybrid_base", "hybrid_alt", "hybrid_fast"):
                    if name in score_history:
                        score_history[name].append(None)
                        package_hit_history[name].append(None)
                continue

            if model is None or (index - min_train_rows) % retrain_every == 0:
                model, class_index_map = fit_lightgbm_pair_model(
                    X[:index],
                    y[:index],
                    random_state=int(config.get("backtest.random_seed", 42)),
                    lgb_params=dict(hybrid_params["lgb_params"]),
                )
            lgb_prediction_hist = predict_from_trained_lightgbm(
                model,
                X[index],
                topk=int(config.get("backtest.topk", 5)),
                class_index_map=class_index_map,
                meta={"retrain_every": retrain_every},
            )
            hybrid_base_hist = mix_pair_predictions(
                pair_base_hist,
                lgb_prediction_hist,
                blend=float(adaptive_pair_pool_params["hybrid_base_blend"]),
                topk=int(config.get("backtest.topk", 5)),
            )
            hybrid_alt_hist = mix_pair_predictions(
                pair_alt_hist,
                lgb_prediction_hist,
                blend=float(adaptive_pair_pool_params["hybrid_alt_blend"]),
                topk=int(config.get("backtest.topk", 5)),
            )
            hybrid_fast_hist = mix_pair_predictions(
                pair_fast_hist,
                lgb_prediction_hist,
                blend=float(adaptive_pair_pool_params["hybrid_fast_blend"]),
                topk=int(config.get("backtest.topk", 5)),
            )
            if "hybrid_base" in score_history:
                hybrid_base_plan = build_package88_plan(
                    hybrid_base_hist,
                    **resolve_package88_plan_params(package88_params, "hybrid_base"),
                )
                score_history["hybrid_base"].append(
                    package88_weighted_bhr(draw.back_numbers, hybrid_base_plan)
                )
                package_hit_history["hybrid_base"].append(
                    package88_contains_truth_pair(draw.back_numbers, hybrid_base_plan)
                )
            if "hybrid_alt" in score_history:
                hybrid_alt_plan = build_package88_plan(
                    hybrid_alt_hist,
                    **resolve_package88_plan_params(package88_params, "hybrid_alt"),
                )
                score_history["hybrid_alt"].append(
                    package88_weighted_bhr(draw.back_numbers, hybrid_alt_plan)
                )
                package_hit_history["hybrid_alt"].append(
                    package88_contains_truth_pair(draw.back_numbers, hybrid_alt_plan)
                )
            if "hybrid_fast" in score_history:
                hybrid_fast_plan = build_package88_plan(
                    hybrid_fast_hist,
                    **resolve_package88_plan_params(package88_params, "hybrid_fast"),
                )
                score_history["hybrid_fast"].append(
                    package88_weighted_bhr(draw.back_numbers, hybrid_fast_plan)
                )
                package_hit_history["hybrid_fast"].append(
                    package88_contains_truth_pair(draw.back_numbers, hybrid_fast_plan)
                )

        pair_base_prediction = predict_next_issue(
            draws,
            predictor=lambda history_pairs, topk: predict_pair_dirichlet(
                history_pairs,
                window=int(adaptive_pair_pool_params["pair_base_params"]["window"]),
                decay=float(adaptive_pair_pool_params["pair_base_params"]["decay"]),
                gamma=float(adaptive_pair_pool_params["pair_base_params"]["gamma"]),
                topk=topk,
            ),
            topk=int(config.get("backtest.topk", 5)),
        )
        pair_alt_prediction = predict_next_issue(
            draws,
            predictor=lambda history_pairs, topk: predict_pair_dirichlet(
                history_pairs,
                window=int(adaptive_pair_pool_params["pair_alt_params"]["window"]),
                decay=float(adaptive_pair_pool_params["pair_alt_params"]["decay"]),
                gamma=float(adaptive_pair_pool_params["pair_alt_params"]["gamma"]),
                topk=topk,
            ),
            topk=int(config.get("backtest.topk", 5)),
        )
        pair_fast_prediction = predict_next_issue(
            draws,
            predictor=lambda history_pairs, topk: predict_pair_dirichlet(
                history_pairs,
                window=int(adaptive_pair_pool_params["pair_fast_params"]["window"]),
                decay=float(adaptive_pair_pool_params["pair_fast_params"]["decay"]),
                gamma=float(adaptive_pair_pool_params["pair_fast_params"]["gamma"]),
                topk=topk,
            ),
            topk=int(config.get("backtest.topk", 5)),
        )
        hybrid_base_prediction = build_hybrid_pair_lgb_prediction(
            draws,
            min_train_draws=int(config.get("backtest.min_train_draws", 300)),
            topk=int(config.get("backtest.topk", 5)),
            random_state=int(config.get("backtest.random_seed", 42)),
            blend=float(adaptive_pair_pool_params["hybrid_base_blend"]),
            pair_params=dict(adaptive_pair_pool_params["pair_base_params"]),
            lgb_params=dict(hybrid_params["lgb_params"]),
        )
        hybrid_alt_prediction = build_hybrid_pair_lgb_prediction(
            draws,
            min_train_draws=int(config.get("backtest.min_train_draws", 300)),
            topk=int(config.get("backtest.topk", 5)),
            random_state=int(config.get("backtest.random_seed", 42)),
            blend=float(adaptive_pair_pool_params["hybrid_alt_blend"]),
            pair_params=dict(adaptive_pair_pool_params["pair_alt_params"]),
            lgb_params=dict(hybrid_params["lgb_params"]),
        )
        hybrid_fast_prediction = build_hybrid_pair_lgb_prediction(
            draws,
            min_train_draws=int(config.get("backtest.min_train_draws", 300)),
            topk=int(config.get("backtest.topk", 5)),
            random_state=int(config.get("backtest.random_seed", 42)),
            blend=float(adaptive_pair_pool_params["hybrid_fast_blend"]),
            pair_params=dict(adaptive_pair_pool_params["pair_fast_params"]),
            lgb_params=dict(hybrid_params["lgb_params"]),
        )
        predictions = {
            "pair_base": pair_base_prediction,
            "pair_alt": pair_alt_prediction,
            "pair_fast": pair_fast_prediction,
            "hybrid_base": hybrid_base_prediction,
            "hybrid_alt": hybrid_alt_prediction,
            "hybrid_fast": hybrid_fast_prediction,
        }
        chosen_method, prediction, recent_stats = choose_pool_prediction(
            {name: predictions[name] for name in adaptive_pair_pool_params["candidate_methods"]},
            score_history,
            short_lookback=int(adaptive_pair_pool_params["short_lookback"]),
            long_lookback=int(adaptive_pair_pool_params["long_lookback"]),
            short_weight=float(adaptive_pair_pool_params["short_weight"]),
            switch_margin=float(adaptive_pair_pool_params["switch_margin"]),
            fallback_method=str(adaptive_pair_pool_params["fallback_method"]),
            package_hit_history=package_hit_history,
            package_hit_bonus=float(adaptive_pair_pool_params["package_hit_bonus"]),
            method_short_lookbacks=dict(adaptive_pair_pool_params["method_short_lookbacks"]),
            method_long_lookbacks=dict(adaptive_pair_pool_params["method_long_lookbacks"]),
        )
        final_package88_params = resolve_package88_plan_params(package88_params, chosen_method)
        model_params = {
            "short_lookback": int(adaptive_pair_pool_params["short_lookback"]),
            "long_lookback": int(adaptive_pair_pool_params["long_lookback"]),
            "short_weight": float(adaptive_pair_pool_params["short_weight"]),
            "switch_margin": float(adaptive_pair_pool_params["switch_margin"]),
            "package_hit_bonus": float(adaptive_pair_pool_params["package_hit_bonus"]),
            "method_short_lookbacks": dict(adaptive_pair_pool_params["method_short_lookbacks"]),
            "method_long_lookbacks": dict(adaptive_pair_pool_params["method_long_lookbacks"]),
            "fallback_method": str(adaptive_pair_pool_params["fallback_method"]),
            "chosen_method": chosen_method,
            "candidate_stats": recent_stats,
            "candidate_methods": adaptive_pair_pool_params["candidate_methods"],
            "pair_base_params": adaptive_pair_pool_params["pair_base_params"],
            "pair_alt_params": adaptive_pair_pool_params["pair_alt_params"],
            "pair_fast_params": adaptive_pair_pool_params["pair_fast_params"],
            "hybrid_base_blend": adaptive_pair_pool_params["hybrid_base_blend"],
            "hybrid_alt_blend": adaptive_pair_pool_params["hybrid_alt_blend"],
            "hybrid_fast_blend": adaptive_pair_pool_params["hybrid_fast_blend"],
            "lgb_params": hybrid_params["lgb_params"],
            "package88_params": package88_params,
            "chosen_package88_params": final_package88_params,
            "estimated_next_draw_date": hybrid_base_prediction.meta.get("estimated_next_draw_date"),
        }
    elif args.method == "hybrid_pair_lgb":
        hybrid_params = build_hybrid_params(config)
        prediction = build_hybrid_pair_lgb_prediction(
            draws,
            min_train_draws=int(config.get("backtest.min_train_draws", 300)),
            topk=int(config.get("backtest.topk", 5)),
            random_state=int(config.get("backtest.random_seed", 42)),
            blend=float(hybrid_params["blend"]),
            pair_params=dict(hybrid_params["pair_params"]),
            lgb_params=dict(hybrid_params["lgb_params"]),
        )
        model_params = {
            "blend": hybrid_params["blend"],
            "pair_params": hybrid_params["pair_params"],
            "lgb_params": hybrid_params["lgb_params"],
            "estimated_next_draw_date": prediction.meta.get("estimated_next_draw_date"),
        }
    else:
        predictor, model_params = build_predictor(config, args.method)
        prediction = predict_next_issue(
            draws,
            predictor=predictor,
            topk=int(config.get("backtest.topk", 5)),
        )

    latest_issue = draws[-1].issue_id
    predict_issue = next_issue_id(latest_issue)
    package_plan = build_package88_plan(prediction, **final_package88_params)
    expanded_package = expand_package88_bets(package_plan)
    output = {
        "meta": {
            "model_name": args.method,
            "model_params": model_params,
            "source_file": str(source_path),
            "data_snapshot_hash": source_hash,
            "as_of_issue": latest_issue,
            "predict_issue": predict_issue,
            "rule_version_id": draws[-1].rule_version_id,
            "generated_at": datetime.now().isoformat(timespec="seconds"),
        },
        "top1_back_pair": {
            "pair": list(prediction.top1_pair),
            "score": prediction.pair_scores.get(prediction.top1_pair),
        },
        "topk_back_pairs": [{"pair": list(item.pair), "score": item.score} for item in prediction.topk_pairs],
        "back_number_probs": [
            {"n": number, "p": prediction.number_scores.get(number, 0.0)}
            for number in range(1, 13)
        ],
        "package88_plan": package88_plan_to_dict(package_plan),
        "expanded_44_bets": [
            {
                "index": index,
                "back_pair": list(item.back_pair),
                "source": item.source,
            }
            for index, item in enumerate(expanded_package, start=1)
        ],
        "disclaimer": [
            "本输出只做统计验证，不保证命中。",
            "大乐透开奖结果是随机摇出的，请理性看待。",
        ],
    }

    output_path = paths.reports_dir / "predictions" / f"predict_{predict_issue}_{args.method}.json"
    output_path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"output_path": str(output_path), "prediction": output}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
