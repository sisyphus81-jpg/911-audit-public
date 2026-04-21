from __future__ import annotations

import json
import sys
import warnings
from datetime import datetime
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.dlt_back.clean import attach_rule_versions, normalize_back_draw_rows
from src.dlt_back.io import file_sha256, load_clean_rows, resolve_source_file
from src.dlt_back.models import DEFAULT_HYBRID_LGB_PARAMS, DEFAULT_HYBRID_PAIR_PARAMS, build_hybrid_pair_lgb_prediction
from src.utils import AppConfig, PathManager, setup_logging


def next_issue_id(current_issue_id: str) -> str:
    return str(int(current_issue_id) + 1).zfill(len(current_issue_id))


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
    prediction = build_hybrid_pair_lgb_prediction(
        draws,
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

    latest_issue = draws[-1].issue_id
    predict_issue = next_issue_id(latest_issue)
    output = {
        "meta": {
            "model_name": "hybrid_pair_lgb",
            "model_params": prediction.meta,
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
        "disclaimer": [
            "本输出只做统计验证，不保证命中。",
            "大乐透开奖结果是随机摇出的，请理性看待。",
        ],
    }

    output_path = paths.reports_dir / "predictions" / f"predict_{predict_issue}_hybrid_pair_lgb.json"
    output_path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"output_path": str(output_path), "prediction": output}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
