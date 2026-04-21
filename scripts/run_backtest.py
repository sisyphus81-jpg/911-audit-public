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

from src.dlt_back.backtest import (
    reversed_draws,
    run_adaptive_backtest,
    run_adaptive_pair_hybrid_backtest,
    run_adaptive_pair_pool_backtest,
    run_hybrid_pair_lgb_backtest,
    run_rolling_backtest,
    shuffled_draws,
)
from src.dlt_back.clean import attach_rule_versions, normalize_back_draw_rows
from src.dlt_back.io import file_sha256, load_clean_rows, resolve_source_file
from src.dlt_back.models import (
    DEFAULT_HYBRID_LGB_PARAMS,
    DEFAULT_HYBRID_PAIR_PARAMS,
    predict_ewma,
    predict_hazard,
    predict_pair_dirichlet,
)
from src.dlt_back.report import save_backtest_outputs, summarize_backtest
from src.utils import AppConfig, PathManager, setup_logging


def build_predictors(config: AppConfig):
    ewma_cfg = config.get("backtest.ewma", {})
    hazard_cfg = config.get("backtest.hazard", {})
    pair_cfg = config.get("backtest.pair", {})

    return {
        "ewma": (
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
        ),
        "hazard": (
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
        ),
        "pair_dirichlet": (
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
        ),
    }


def build_adaptive_params(config: AppConfig) -> dict[str, object]:
    return {
        "adaptive_lookback": int(config.get("backtest.adaptive_lookback", 30)),
        "adaptive_start_method": str(config.get("backtest.adaptive_start_method", "pair_dirichlet")),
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


def build_hybrid_params(config: AppConfig) -> dict[str, object]:
    hybrid_cfg = config.get("backtest.hybrid_pair_lgb", {})
    pair_params = {
        "window": int(hybrid_cfg.get("pair_window", DEFAULT_HYBRID_PAIR_PARAMS["window"])),
        "decay": float(hybrid_cfg.get("pair_decay", DEFAULT_HYBRID_PAIR_PARAMS["decay"])),
        "gamma": float(hybrid_cfg.get("pair_gamma", DEFAULT_HYBRID_PAIR_PARAMS["gamma"])),
    }
    lgb_params = {
        "n_estimators": int(hybrid_cfg.get("n_estimators", DEFAULT_HYBRID_LGB_PARAMS["n_estimators"])),
        "learning_rate": float(hybrid_cfg.get("learning_rate", DEFAULT_HYBRID_LGB_PARAMS["learning_rate"])),
        "num_leaves": int(hybrid_cfg.get("num_leaves", DEFAULT_HYBRID_LGB_PARAMS["num_leaves"])),
        "max_depth": int(hybrid_cfg.get("max_depth", DEFAULT_HYBRID_LGB_PARAMS["max_depth"])),
        "subsample": float(hybrid_cfg.get("subsample", DEFAULT_HYBRID_LGB_PARAMS["subsample"])),
        "colsample_bytree": float(hybrid_cfg.get("colsample_bytree", DEFAULT_HYBRID_LGB_PARAMS["colsample_bytree"])),
        "reg_lambda": float(hybrid_cfg.get("reg_lambda", DEFAULT_HYBRID_LGB_PARAMS["reg_lambda"])),
        "retrain_every": int(hybrid_cfg.get("retrain_every", DEFAULT_HYBRID_LGB_PARAMS["retrain_every"])),
        "min_train_rows": int(hybrid_cfg.get("min_train_rows", DEFAULT_HYBRID_LGB_PARAMS["min_train_rows"])),
    }
    return {
        "blend": float(hybrid_cfg.get("blend", 0.1)),
        "pair_params": pair_params,
        "lgb_params": lgb_params,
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


def load_draws(config: AppConfig, source_file: str | None):
    source_path = resolve_source_file(
        ROOT_DIR,
        source_file=source_file,
        pattern=str(config.get("backtest.source_pattern", "data/raw/dlt_clean_*.json")),
    )
    source_hash = file_sha256(source_path)
    rows = load_clean_rows(source_path)
    draws = normalize_back_draw_rows(rows, source_path, source_hash)
    draws = attach_rule_versions(draws, config.get("backtest.rule_versions", []))
    return draws, source_path, source_hash


def run_method(
    method_name: str,
    *,
    draws,
    source_path,
    source_hash,
    config: AppConfig,
    predictors,
    adaptive_params,
    hybrid_params,
    adaptive_pair_hybrid_params,
    adaptive_pair_pool_params,
    package88_params,
):
    if method_name == "adaptive_simple":
        return run_adaptive_backtest(
            draws,
            method_name=method_name,
            predictors={name: item[0] for name, item in predictors.items()},
            source_file=str(source_path),
            source_hash=source_hash,
            params={**adaptive_params, "base_methods": list(predictors.keys())},
            min_train_draws=int(config.get("backtest.min_train_draws", 300)),
            topk=int(config.get("backtest.topk", 5)),
            lookback=int(adaptive_params["adaptive_lookback"]),
            fallback_method=str(adaptive_params["adaptive_start_method"]),
        )

    if method_name == "adaptive_pair_hybrid":
        return run_adaptive_pair_hybrid_backtest(
            draws,
            source_file=str(source_path),
            source_hash=source_hash,
            min_train_draws=int(config.get("backtest.min_train_draws", 300)),
            topk=int(config.get("backtest.topk", 5)),
            random_state=int(config.get("backtest.random_seed", 42)),
            lookback=int(adaptive_pair_hybrid_params["lookback"]),
            short_lookback=int(adaptive_pair_hybrid_params["short_lookback"]),
            short_weight=float(adaptive_pair_hybrid_params["short_weight"]),
            fallback_method=str(adaptive_pair_hybrid_params["fallback_method"]),
            switch_margin=float(adaptive_pair_hybrid_params["switch_margin"]),
            blend=float(hybrid_params["blend"]),
            pair_params=dict(hybrid_params["pair_params"]),
            lgb_params=dict(hybrid_params["lgb_params"]),
        )

    if method_name == "adaptive_pair_pool":
        return run_adaptive_pair_pool_backtest(
            draws,
            source_file=str(source_path),
            source_hash=source_hash,
            min_train_draws=int(config.get("backtest.min_train_draws", 300)),
            topk=int(config.get("backtest.topk", 5)),
            random_state=int(config.get("backtest.random_seed", 42)),
            short_lookback=int(adaptive_pair_pool_params["short_lookback"]),
            long_lookback=int(adaptive_pair_pool_params["long_lookback"]),
            short_weight=float(adaptive_pair_pool_params["short_weight"]),
            switch_margin=float(adaptive_pair_pool_params["switch_margin"]),
            fallback_method=str(adaptive_pair_pool_params["fallback_method"]),
            candidate_methods=list(adaptive_pair_pool_params["candidate_methods"]),
            pair_base_params=dict(adaptive_pair_pool_params["pair_base_params"]),
            pair_alt_params=dict(adaptive_pair_pool_params["pair_alt_params"]),
            pair_fast_params=dict(adaptive_pair_pool_params["pair_fast_params"]),
            hybrid_base_blend=float(adaptive_pair_pool_params["hybrid_base_blend"]),
            hybrid_alt_blend=float(adaptive_pair_pool_params["hybrid_alt_blend"]),
            hybrid_fast_blend=float(adaptive_pair_pool_params["hybrid_fast_blend"]),
            lgb_params=dict(hybrid_params["lgb_params"]),
            package88_params=dict(package88_params),
            package_hit_bonus=float(adaptive_pair_pool_params["package_hit_bonus"]),
            method_short_lookbacks=dict(adaptive_pair_pool_params["method_short_lookbacks"]),
            method_long_lookbacks=dict(adaptive_pair_pool_params["method_long_lookbacks"]),
        )

    if method_name == "hybrid_pair_lgb":
        return run_hybrid_pair_lgb_backtest(
            draws,
            source_file=str(source_path),
            source_hash=source_hash,
            min_train_draws=int(config.get("backtest.min_train_draws", 300)),
            topk=int(config.get("backtest.topk", 5)),
            random_state=int(config.get("backtest.random_seed", 42)),
            blend=float(hybrid_params["blend"]),
            pair_params=dict(hybrid_params["pair_params"]),
            lgb_params=dict(hybrid_params["lgb_params"]),
        )

    predictor, params = predictors[method_name]
    return run_rolling_backtest(
        draws,
        method_name=method_name,
        predictor=predictor,
        source_file=str(source_path),
        source_hash=source_hash,
        params=params,
        min_train_draws=int(config.get("backtest.min_train_draws", 300)),
        topk=int(config.get("backtest.topk", 5)),
    )


def main() -> None:
    warnings.filterwarnings(
        "ignore",
        message="X does not have valid feature names, but LGBMClassifier was fitted with feature names",
    )

    parser = argparse.ArgumentParser(description="大乐透后区真回测脚本")
    parser.add_argument(
        "--method",
        choices=["all", "ewma", "hazard", "pair_dirichlet", "adaptive_simple", "hybrid_pair_lgb", "adaptive_pair_hybrid", "adaptive_pair_pool"],
        default="all",
    )
    parser.add_argument("--source-file", default=None)
    parser.add_argument("--min-train", type=int, default=None)
    parser.add_argument("--topk", type=int, default=None)
    parser.add_argument("--monte-carlo-runs", type=int, default=None)
    parser.add_argument("--adaptive-lookback", type=int, default=None)
    parser.add_argument("--skip-sanity", action="store_true")
    args = parser.parse_args()

    config = AppConfig(ROOT_DIR)
    paths = PathManager(config)
    paths.ensure_dirs()
    setup_logging(paths.logs_dir, level=str(config.get("app.log_level", "INFO")))

    if args.min_train is not None:
        config.set("backtest.min_train_draws", int(args.min_train))
    if args.topk is not None:
        config.set("backtest.topk", int(args.topk))
    if args.monte_carlo_runs is not None:
        config.set("backtest.monte_carlo_runs", int(args.monte_carlo_runs))
    if args.adaptive_lookback is not None:
        config.set("backtest.adaptive_lookback", int(args.adaptive_lookback))

    draws, source_path, source_hash = load_draws(config, args.source_file)
    predictors = build_predictors(config)
    adaptive_params = build_adaptive_params(config)
    adaptive_pair_hybrid_params = build_adaptive_pair_hybrid_params(config)
    adaptive_pair_pool_params = build_adaptive_pair_pool_params(config)
    hybrid_params = build_hybrid_params(config)
    package88_params = build_package88_params(config)
    selected_methods = (
        ["ewma", "hazard", "pair_dirichlet", "adaptive_simple", "hybrid_pair_lgb", "adaptive_pair_hybrid", "adaptive_pair_pool"]
        if args.method == "all"
        else [args.method]
    )

    run_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = paths.reports_dir / "backtests" / f"backtest_{run_stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)

    outputs: list[dict[str, object]] = []
    for method_name in selected_methods:
        result = run_method(
            method_name,
            draws=draws,
            source_path=source_path,
            source_hash=source_hash,
            config=config,
            predictors=predictors,
            adaptive_params=adaptive_params,
            hybrid_params=hybrid_params,
            adaptive_pair_hybrid_params=adaptive_pair_hybrid_params,
            adaptive_pair_pool_params=adaptive_pair_pool_params,
            package88_params=package88_params,
        )
        summary = summarize_backtest(
            result,
            monte_carlo_runs=int(config.get("backtest.monte_carlo_runs", 3000)),
            random_seed=int(config.get("backtest.random_seed", 42)),
        )

        if not args.skip_sanity:
            shuffled = shuffled_draws(draws, seed=int(config.get("backtest.random_seed", 42)))
            reversed_list = reversed_draws(draws)
            shuffled_result = run_method(
                method_name,
                draws=shuffled,
                source_path=source_path,
                source_hash=source_hash,
                config=config,
                predictors=predictors,
                adaptive_params=adaptive_params,
                hybrid_params=hybrid_params,
                adaptive_pair_hybrid_params=adaptive_pair_hybrid_params,
                adaptive_pair_pool_params=adaptive_pair_pool_params,
                package88_params=package88_params,
            )
            reversed_result = run_method(
                method_name,
                draws=reversed_list,
                source_path=source_path,
                source_hash=source_hash,
                config=config,
                predictors=predictors,
                adaptive_params=adaptive_params,
                hybrid_params=hybrid_params,
                adaptive_pair_hybrid_params=adaptive_pair_hybrid_params,
                adaptive_pair_pool_params=adaptive_pair_pool_params,
                package88_params=package88_params,
            )
            summary["sanity"] = {
                "shuffled_bhr": summarize_backtest(
                    shuffled_result,
                    monte_carlo_runs=500,
                    random_seed=int(config.get("backtest.random_seed", 42)),
                )["bhr"],
                "reversed_bhr": summarize_backtest(
                    reversed_result,
                    monte_carlo_runs=500,
                    random_seed=int(config.get("backtest.random_seed", 42)),
                )["bhr"],
            }

        summary_path, records_path = save_backtest_outputs(run_dir, result, summary)
        outputs.append(
            {
                "method": method_name,
                "summary_path": str(summary_path),
                "records_path": str(records_path),
                "summary": summary,
            }
        )

    print(json.dumps({"run_dir": str(run_dir), "outputs": outputs}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
