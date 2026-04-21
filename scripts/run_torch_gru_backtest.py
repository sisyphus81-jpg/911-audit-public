from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.dlt_back.clean import attach_rule_versions, normalize_back_draw_rows
from src.dlt_back.features.sequence_dataset import build_back_sequence_rows
from src.dlt_back.io import file_sha256, load_clean_rows, resolve_source_file
from src.dlt_back.metrics import back_hit_rate, full_hit, number_brier_score
from src.dlt_back.models.torch_gru_pair import TorchTrainConfig, predict_from_trained_gru, train_gru_model
from src.dlt_back.report import save_backtest_outputs, summarize_backtest
from src.dlt_back.types import BacktestRecord, BacktestResult
from src.utils import AppConfig, PathManager, setup_logging


def main() -> None:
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
    device = "cuda" if torch.cuda.is_available() else "cpu"

    train_config = TorchTrainConfig(
        sequence_length=30,
        hidden_size=64,
        dropout=0.1,
        batch_size=64,
        epochs=12,
        learning_rate=1e-3,
        weight_decay=1e-4,
        max_train_rows=1200,
        retrain_every=100,
        min_train_rows=200,
    )

    X, y, target_indices = build_back_sequence_rows(draws, sequence_length=train_config.sequence_length)

    model = None
    records: list[BacktestRecord] = []
    random_seed = int(config.get("backtest.random_seed", 42))

    for row_index, target_index in enumerate(target_indices):
        if target_index < min_train or row_index < int(train_config.min_train_rows):
            continue

        if model is None or (row_index - int(train_config.min_train_rows)) % int(train_config.retrain_every) == 0:
            train_end = row_index
            train_start = max(0, train_end - int(train_config.max_train_rows))
            model = train_gru_model(
                X[train_start:train_end],
                y[train_start:train_end],
                config=train_config,
                device=device,
                random_seed=random_seed,
            )

        prediction = predict_from_trained_gru(
            model,
            X[row_index],
            topk=topk,
            device=device,
            meta={"device": device, "retrain_every": int(train_config.retrain_every)},
        )
        draw = draws[target_index]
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
                selected_method="torch_gru_pair",
                true_pair_score=prediction.pair_scores.get(tuple(sorted(draw.back_numbers))),
                number_brier=number_brier_score(draw.back_numbers, prediction.number_scores),
                topk_pairs=prediction.topk_pairs,
            )
        )

    result = BacktestResult(
        method_name="torch_gru_pair",
        source_file=str(source_path),
        source_hash=source_hash,
        params={
            "sequence_length": int(train_config.sequence_length),
            "hidden_size": int(train_config.hidden_size),
            "dropout": float(train_config.dropout),
            "batch_size": int(train_config.batch_size),
            "epochs": int(train_config.epochs),
            "learning_rate": float(train_config.learning_rate),
            "weight_decay": float(train_config.weight_decay),
            "max_train_rows": int(train_config.max_train_rows),
            "retrain_every": int(train_config.retrain_every),
            "min_train_rows": int(train_config.min_train_rows),
            "device": device,
        },
        min_train_draws=min_train,
        topk=topk,
        draw_count=len(draws),
        records=records,
    )

    run_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = paths.reports_dir / "backtests" / f"torch_gru_backtest_{run_stamp}"
    summary = summarize_backtest(
        result,
        monte_carlo_runs=int(config.get("backtest.monte_carlo_runs", 3000)),
        random_seed=random_seed,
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
