from __future__ import annotations

import json
import sys
import warnings
from datetime import datetime
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.dlt_back.backtest import run_hybrid_pair_lgb_backtest
from src.dlt_back.clean import attach_rule_versions, normalize_back_draw_rows
from src.dlt_back.io import file_sha256, load_clean_rows, resolve_source_file
from src.dlt_back.models import DEFAULT_HYBRID_LGB_PARAMS, DEFAULT_HYBRID_PAIR_PARAMS
from src.dlt_back.report import save_backtest_outputs, summarize_backtest
from src.utils import AppConfig, PathManager, setup_logging


def main() -> None:
    warnings.filterwarnings(
        "ignore",
        message="X does not have valid feature names, but LGBMClassifier was fitted with feature names",
    )

    config = AppConfig(ROOT_DIR)
    paths = PathManager(config)
    paths.ensure_dirs()
    setup_logging(paths.logs_dir, level=str(config.get("app.log_level", "INFO")))

    source_path = resolve_source_file(
        ROOT_DIR,
        source_file=None,
        pattern=str(config.get("backtest.source_pattern", "data/raw/dlt_clean_*.json")),
    )
    source_hash = file_sha256(source_path)
    rows = load_clean_rows(source_path)
    draws = normalize_back_draw_rows(rows, source_path, source_hash)
    draws = attach_rule_versions(draws, config.get("backtest.rule_versions", []))

    hybrid_cfg = config.get("backtest.hybrid_pair_lgb", {})
    result = run_hybrid_pair_lgb_backtest(
        draws,
        source_file=str(source_path),
        source_hash=source_hash,
        min_train_draws=int(config.get("backtest.min_train_draws", 300)),
        topk=int(config.get("backtest.topk", 5)),
        random_state=int(config.get("backtest.random_seed", 42)),
        blend=float(hybrid_cfg.get("blend", 0.1)),
        pair_params={
            "window": int(hybrid_cfg.get("pair_window", DEFAULT_HYBRID_PAIR_PARAMS["window"])),
            "decay": float(hybrid_cfg.get("pair_decay", DEFAULT_HYBRID_PAIR_PARAMS["decay"])),
            "gamma": float(hybrid_cfg.get("pair_gamma", DEFAULT_HYBRID_PAIR_PARAMS["gamma"])),
        },
        lgb_params={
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
    )

    run_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = paths.reports_dir / "backtests" / f"hybrid_pair_lgb_backtest_{run_stamp}"
    summary = summarize_backtest(
        result,
        monte_carlo_runs=int(config.get("backtest.monte_carlo_runs", 3000)),
        random_seed=int(config.get("backtest.random_seed", 42)),
    )
    summary_path, records_path = save_backtest_outputs(run_dir, result, summary)
    print(
        json.dumps(
            {
                "run_dir": str(run_dir),
                "summary_path": str(summary_path),
                "records_path": str(records_path),
                "summary": summary,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
