from __future__ import annotations

import json
import sys
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.dlt_back.clean import attach_rule_versions, normalize_back_draw_rows
from src.dlt_back.features.ml_matrix import build_xgb_feature_rows
from src.dlt_back.io import file_sha256, load_clean_rows, resolve_source_file
from src.dlt_back.metrics import back_hit_rate, full_hit, number_brier_score
from src.dlt_back.models.lightgbm_pair import build_lightgbm_classifier, predict_from_trained_lightgbm
from src.dlt_back.report import save_backtest_outputs, summarize_backtest
from src.dlt_back.types import BacktestRecord, BacktestResult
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

    min_train = int(config.get("backtest.min_train_draws", 300))
    topk = int(config.get("backtest.topk", 5))

    X, y, _issue_ids, _feature_names = build_xgb_feature_rows(draws, min_train_draws=min_train)
    test_draws = draws[min_train:]

    params = {
        "n_estimators": 80,
        "learning_rate": 0.05,
        "num_leaves": 31,
        "max_depth": 6,
        "subsample": 0.9,
        "colsample_bytree": 0.8,
        "reg_lambda": 2.0,
        "retrain_every": 100,
        "min_train_rows": 200,
    }

    model = None
    class_index_map: dict[int, int] = {}
    records: list[BacktestRecord] = []

    for index in range(len(test_draws)):
        if index < int(params["min_train_rows"]):
            continue

        if model is None or (index - int(params["min_train_rows"])) % int(params["retrain_every"]) == 0:
            train_y = y[:index]
            unique_classes = sorted(set(int(item) for item in train_y.tolist()))
            local_to_original = {local_index: original_index for local_index, original_index in enumerate(unique_classes)}
            original_to_local = {original_index: local_index for local_index, original_index in local_to_original.items()}
            encoded_y = np.asarray([original_to_local[int(item)] for item in train_y.tolist()], dtype=np.int32)
            model = build_lightgbm_classifier(
                random_state=int(config.get("backtest.random_seed", 42)),
                n_estimators=int(params["n_estimators"]),
                learning_rate=float(params["learning_rate"]),
                num_leaves=int(params["num_leaves"]),
                max_depth=int(params["max_depth"]),
                subsample=float(params["subsample"]),
                colsample_bytree=float(params["colsample_bytree"]),
                reg_lambda=float(params["reg_lambda"]),
                num_classes=len(unique_classes),
            )
            model.fit(X[:index], encoded_y)
            class_index_map = local_to_original

        feature_row = X[index]
        prediction = predict_from_trained_lightgbm(
            model,
            feature_row,
            topk=topk,
            class_index_map=class_index_map,
            meta={"retrain_every": int(params["retrain_every"])},
        )
        draw = test_draws[index]
        topk_pairs = tuple(item.pair for item in prediction.topk_pairs)
        records.append(
            BacktestRecord(
                issue_id=draw.issue_id,
                draw_date=draw.draw_date,
                rule_version_id=draw.rule_version_id,
                truth_pair=draw.back_numbers,
                pred_pair=prediction.top1_pair,
                bhr=back_hit_rate(draw.back_numbers, prediction.top1_pair),
                full_hit=full_hit(draw.back_numbers, prediction.top1_pair),
                topk_hit=tuple(sorted(draw.back_numbers)) in topk_pairs,
                selected_method="lightgbm_pair",
                true_pair_score=prediction.pair_scores.get(tuple(sorted(draw.back_numbers))),
                number_brier=number_brier_score(draw.back_numbers, prediction.number_scores),
                topk_pairs=prediction.topk_pairs,
            )
        )

    result = BacktestResult(
        method_name="lightgbm_pair",
        source_file=str(source_path),
        source_hash=source_hash,
        params=params,
        min_train_draws=min_train,
        topk=topk,
        draw_count=len(draws),
        records=records,
    )

    run_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = paths.reports_dir / "backtests" / f"lightgbm_backtest_{run_stamp}"
    summary = summarize_backtest(
        result,
        monte_carlo_runs=int(config.get("backtest.monte_carlo_runs", 3000)),
        random_seed=int(config.get("backtest.random_seed", 42)),
    )
    summary_path, records_path = save_backtest_outputs(run_dir, result, summary)
    print(json.dumps({
        "run_dir": str(run_dir),
        "summary_path": str(summary_path),
        "records_path": str(records_path),
        "summary": summary,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
