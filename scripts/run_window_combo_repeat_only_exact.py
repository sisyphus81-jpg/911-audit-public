from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.dlt_back.clean import attach_rule_versions, normalize_back_draw_rows
from src.dlt_back.io import file_sha256, load_clean_rows, resolve_source_file
from src.utils import AppConfig, PathManager, setup_logging
from scripts.run_window_combo_entity_feature_ablation_exact import (
    build_cache as build_entity_cache,
    build_static_selector as build_entity_selector,
    cache_digest as entity_cache_digest,
)
from scripts.run_window_combo_repeat_feature_ablation_exact import (
    REPEAT_FEATURES,
    build_prediction,
    build_repeat_cache,
    build_repeat_selector,
    repeat_cache_digest,
    run_period,
)
from scripts.run_window_combo_feature_top3_exact import iso_date

BASE_WINDOWS = [
    "draw4",
    "draw52",
    "draw57",
    "draw53",
    "draw56",
    "draw54",
    "draw55",
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Exact repeat-only feature ablation on top of strongest window combo")
    parser.add_argument("--source-file", default=None)
    parser.add_argument("--selection-start", default="2023-01-01")
    parser.add_argument("--selection-end", default="2025-12-31")
    parser.add_argument("--validation-start", default="2026-01-01")
    parser.add_argument("--validation-end", default="2026-12-31")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--chunk-size", type=int, default=8)
    parser.add_argument("--back-weight", type=float, default=3.0)
    args = parser.parse_args()

    config = AppConfig(ROOT_DIR)
    paths = PathManager(config)
    paths.ensure_dirs()
    setup_logging(paths.logs_dir, level=str(config.get("app.log_level", "INFO")))

    source_file = resolve_source_file(
        ROOT_DIR,
        source_file=args.source_file,
        pattern=str(config.get("backtest.source_pattern", "data/raw/dlt_clean_*.json")),
    )
    source_hash = file_sha256(source_file)
    rows = load_clean_rows(source_file)
    draws = attach_rule_versions(
        normalize_back_draw_rows(rows, source_file, source_hash),
        list(config.get("backtest.rule_versions", [])),
    )
    draw_dates = [iso_date(draw.draw_date) for draw in draws]
    pair_cfg = dict(config.get("backtest.pair", {}))
    front_cfg = dict(config.get("backtest.front", {}))

    base_tail_feature_keys: list[str] = []
    base_entity_feature_keys: list[str] = []

    cache_root = paths.processed_dir / "window_combo_repeat_only_exact"
    cache_root.mkdir(parents=True, exist_ok=True)
    entity_selector_path = cache_root / "static_selector_entity_v1.npz"
    entity_selector = build_entity_selector(entity_selector_path)
    repeat_selector_path = cache_root / "static_selector_repeat_v1.npz"
    repeat_selector = build_repeat_selector(entity_selector_path=entity_selector_path, cache_path=repeat_selector_path)

    selection_entity_cache = cache_root / (
        "selection_entity_"
        + entity_cache_digest(
            source_hash,
            str(draws[-1].issue_id),
            str(args.selection_start),
            str(args.selection_end),
            BASE_WINDOWS,
            base_tail_feature_keys,
            pair_cfg,
            front_cfg,
        )
        + ".npz"
    )
    build_entity_cache(
        draws=draws,
        draw_dates=draw_dates,
        selector=entity_selector,
        base_windows=BASE_WINDOWS,
        pair_cfg=pair_cfg,
        front_cfg=front_cfg,
        period_start=iso_date(args.selection_start),
        period_end=iso_date(args.selection_end),
        cache_path=selection_entity_cache,
    )
    validation_entity_cache = cache_root / (
        "validation_entity_"
        + entity_cache_digest(
            source_hash,
            str(draws[-1].issue_id),
            str(args.validation_start),
            str(args.validation_end),
            BASE_WINDOWS,
            base_tail_feature_keys,
            pair_cfg,
            front_cfg,
        )
        + ".npz"
    )
    build_entity_cache(
        draws=draws,
        draw_dates=draw_dates,
        selector=entity_selector,
        base_windows=BASE_WINDOWS,
        pair_cfg=pair_cfg,
        front_cfg=front_cfg,
        period_start=iso_date(args.validation_start),
        period_end=iso_date(args.validation_end),
        cache_path=validation_entity_cache,
    )

    selection_repeat_cache = cache_root / (
        "selection_repeat_"
        + repeat_cache_digest(
            source_hash,
            str(draws[-1].issue_id),
            str(args.selection_start),
            str(args.selection_end),
            BASE_WINDOWS,
            base_tail_feature_keys,
            base_entity_feature_keys,
            pair_cfg,
            front_cfg,
        )
        + ".npz"
    )
    build_repeat_cache(
        draws=draws,
        draw_dates=draw_dates,
        selector=repeat_selector,
        base_windows=BASE_WINDOWS,
        period_start=iso_date(args.selection_start),
        period_end=iso_date(args.selection_end),
        cache_path=selection_repeat_cache,
    )
    validation_repeat_cache = cache_root / (
        "validation_repeat_"
        + repeat_cache_digest(
            source_hash,
            str(draws[-1].issue_id),
            str(args.validation_start),
            str(args.validation_end),
            BASE_WINDOWS,
            base_tail_feature_keys,
            base_entity_feature_keys,
            pair_cfg,
            front_cfg,
        )
        + ".npz"
    )
    build_repeat_cache(
        draws=draws,
        draw_dates=draw_dates,
        selector=repeat_selector,
        base_windows=BASE_WINDOWS,
        period_start=iso_date(args.validation_start),
        period_end=iso_date(args.validation_end),
        cache_path=validation_repeat_cache,
    )

    start_selection = time.perf_counter()
    selection = run_period(
        entity_cache_path=selection_entity_cache,
        entity_selector_path=entity_selector_path,
        repeat_cache_path=selection_repeat_cache,
        repeat_selector_path=repeat_selector_path,
        base_tail_feature_keys=base_tail_feature_keys,
        base_entity_feature_keys=base_entity_feature_keys,
        back_weight=float(args.back_weight),
        workers=int(args.workers),
        chunk_size=int(args.chunk_size),
    )
    selection_runtime = round(time.perf_counter() - start_selection, 3)
    selection["period_start"] = str(args.selection_start)
    selection["period_end"] = str(args.selection_end)

    start_validation = time.perf_counter()
    validation = run_period(
        entity_cache_path=validation_entity_cache,
        entity_selector_path=entity_selector_path,
        repeat_cache_path=validation_repeat_cache,
        repeat_selector_path=repeat_selector_path,
        base_tail_feature_keys=base_tail_feature_keys,
        base_entity_feature_keys=base_entity_feature_keys,
        back_weight=float(args.back_weight),
        workers=int(args.workers),
        chunk_size=int(args.chunk_size),
    )
    validation_runtime = round(time.perf_counter() - start_validation, 3)
    validation["period_start"] = str(args.validation_start)
    validation["period_end"] = str(args.validation_end)
    selected_pair_validation = next(
        item for item in validation["ranked_results"] if str(item["combo_id"]) == str(selection["best"]["combo_id"])
    )

    prediction = build_prediction(
        draws=draws,
        entity_selector=entity_selector,
        repeat_selector=repeat_selector,
        base_windows=BASE_WINDOWS,
        base_tail_feature_keys=base_tail_feature_keys,
        base_entity_feature_keys=base_entity_feature_keys,
        case=selection["best"],
        pair_cfg=pair_cfg,
        front_cfg=front_cfg,
        back_weight=float(args.back_weight),
    )

    payload = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "source_file": str(source_file),
        "source_hash": source_hash,
        "source_issue_count": len(draws),
        "source_latest_issue": str(draws[-1].issue_id),
        "source_latest_draw_date": str(draws[-1].draw_date),
        "base_window_keys": list(BASE_WINDOWS),
        "base_window_combo_name": "+".join(BASE_WINDOWS),
        "base_tail_feature_keys": [],
        "base_entity_feature_keys": [],
        "candidate_repeat_feature_count": len(REPEAT_FEATURES),
        "candidate_repeat_case_count": 1 << len(REPEAT_FEATURES),
        "selection_runtime_sec": selection_runtime,
        "validation_runtime_sec": validation_runtime,
        "ranking_rule": {
            "high_grade_threshold": "4+1",
            "priority_order": ["5+2", "5+1", "5+0", "4+2", "4+1"],
        },
        "repeat_features": [dict(item) for item in REPEAT_FEATURES],
        "selection": selection,
        "validation": validation,
        "selected_pair_validation": selected_pair_validation,
        "prediction": prediction,
    }

    reports_dir = paths.reports_dir / "window_combo_repeat_only_exact"
    reports_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = reports_dir / f"window_combo_repeat_only_exact_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    json_path = run_dir / "window_combo_repeat_only_exact.json"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    (reports_dir / "window_combo_repeat_only_exact_latest.json").write_text(
        json_path.read_text(encoding="utf-8"),
        encoding="utf-8",
    )

    selection_rows_path = run_dir / "selection_best_rows.jsonl"
    with selection_rows_path.open("w", encoding="utf-8") as handle:
        for row in selection["best_rows"]:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    (reports_dir / "selection_best_rows_latest.jsonl").write_text(
        selection_rows_path.read_text(encoding="utf-8"),
        encoding="utf-8",
    )

    validation_rows_path = run_dir / "validation_best_rows.jsonl"
    with validation_rows_path.open("w", encoding="utf-8") as handle:
        for row in validation["best_rows"]:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    (reports_dir / "validation_best_rows_latest.jsonl").write_text(
        validation_rows_path.read_text(encoding="utf-8"),
        encoding="utf-8",
    )

    prediction_dir = paths.reports_dir / "predictions"
    prediction_dir.mkdir(parents=True, exist_ok=True)
    prediction_path = run_dir / f"predict_{prediction['predicted_issue_id']}_window_combo_repeat_only_exact.json"
    prediction_path.write_text(json.dumps(prediction, ensure_ascii=False, indent=2), encoding="utf-8")
    (prediction_dir / f"predict_{prediction['predicted_issue_id']}_window_combo_repeat_only_exact.json").write_text(
        prediction_path.read_text(encoding="utf-8"),
        encoding="utf-8",
    )

    print(
        json.dumps(
            {
                "selection_best": selection["best"],
                "selected_pair_validation": selected_pair_validation,
                "validation_best": validation["best"],
                "prediction": prediction,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
