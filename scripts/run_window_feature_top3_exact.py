from __future__ import annotations

import argparse
import json
import sys
from datetime import date, datetime
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts import run_top10_window_tail_feature_ablation_exact as tailmod  # noqa: E402
from src.dlt_back.clean import attach_rule_versions, normalize_back_draw_rows  # noqa: E402
from src.dlt_back.io import file_sha256, load_clean_rows, resolve_source_file  # noqa: E402
from src.utils import AppConfig, PathManager, setup_logging  # noqa: E402


TOP3_COMBO_IDS = ("feat_202", "feat_203", "feat_074")
TOP10_WINDOWS = (
    {"key": "draw4", "value": 4, "label": "draw4"},
    {"key": "draw52", "value": 52, "label": "draw52"},
    {"key": "draw59", "value": 59, "label": "draw59"},
    {"key": "draw58", "value": 58, "label": "draw58"},
    {"key": "draw57", "value": 57, "label": "draw57"},
    {"key": "draw53", "value": 53, "label": "draw53"},
    {"key": "draw56", "value": 56, "label": "draw56"},
    {"key": "draw54", "value": 54, "label": "draw54"},
    {"key": "draw55", "value": 55, "label": "draw55"},
    {"key": "draw44", "value": 44, "label": "draw44"},
)


def iso_to_date(value: str) -> date:
    return date.fromisoformat(str(value))


def rank_key(summary: dict[str, object]) -> tuple[float, ...]:
    return tailmod.combo_key(summary)


def run_period(
    *,
    draws,
    draw_dates,
    source_hash: str,
    pair_cfg: dict[str, object],
    front_cfg: dict[str, object],
    cache_root: Path,
    period_start: date,
    period_end: date,
    back_weight: float,
) -> dict[str, object]:
    combos = {combo["combo_id"]: combo for combo in tailmod.feature_catalog() if combo["combo_id"] in TOP3_COMBO_IDS}
    results: list[dict[str, object]] = []

    for window in TOP10_WINDOWS:
        tailmod.BASIS_WINDOWS = (dict(window),)
        digest = tailmod.cache_digest(
            source_hash=source_hash,
            latest_issue=str(draws[-1].issue_id),
            period_start=period_start.isoformat(),
            period_end=period_end.isoformat(),
            pair_cfg=pair_cfg,
            front_cfg=front_cfg,
        )
        cache_path = cache_root / f"{window['key']}_{digest}.npz"
        payload = tailmod.build_cache(draws, draw_dates, pair_cfg, front_cfg, period_start, period_end, cache_path)
        issue_count = int(payload["issue_ids"].shape[0])
        tailmod.init_worker(str(cache_path), float(back_weight))

        for combo_id in TOP3_COMBO_IDS:
            combo = combos[combo_id]
            summary = tailmod.eval_combo_chunk({"combos": [combo]})[0]
            results.append(
                {
                    "window_key": str(window["key"]),
                    "window_value": int(window["value"]),
                    "window_label": str(window["label"]),
                    "combo_id": str(summary["combo_id"]),
                    "combo_name": str(summary["combo_name"]),
                    "issue_count": issue_count,
                    **summary,
                }
            )

    ranked = sorted(results, key=rank_key, reverse=True)
    best = dict(ranked[0])
    best_window = next(item for item in TOP10_WINDOWS if str(item["key"]) == str(best["window_key"]))
    tailmod.BASIS_WINDOWS = (dict(best_window),)
    best_digest = tailmod.cache_digest(
        source_hash=source_hash,
        latest_issue=str(draws[-1].issue_id),
        period_start=period_start.isoformat(),
        period_end=period_end.isoformat(),
        pair_cfg=pair_cfg,
        front_cfg=front_cfg,
    )
    best_cache_path = cache_root / f"{best_window['key']}_{best_digest}.npz"
    tailmod.build_cache(draws, draw_dates, pair_cfg, front_cfg, period_start, period_end, best_cache_path)
    tailmod.init_worker(str(best_cache_path), float(back_weight))
    best_combo = combos[str(best["combo_id"])]
    best_summary, best_rows = tailmod.eval_single_combo_with_rows(best_combo)

    return {
        "period_start": period_start.isoformat(),
        "period_end": period_end.isoformat(),
        "result_count": len(results),
        "ranked_results": ranked,
        "best": {
            "window_key": str(best_window["key"]),
            "window_value": int(best_window["value"]),
            "window_label": str(best_window["label"]),
            **best_summary,
        },
        "best_rows": best_rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="前十窗口 × 三个最强特征模组的精确交叉消融")
    parser.add_argument("--source-file", default=None)
    parser.add_argument("--selection-start", default="2023-01-01")
    parser.add_argument("--selection-end", default="2025-12-31")
    parser.add_argument("--validation-start", default="2026-01-01")
    parser.add_argument("--validation-end", default="2026-12-31")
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
    draw_dates = [iso_to_date(draw.draw_date) for draw in draws]
    pair_cfg = dict(config.get("backtest.pair", {}))
    front_cfg = dict(config.get("backtest.front", {}))

    cache_root = paths.processed_dir / "window_feature_top3_exact"
    cache_root.mkdir(parents=True, exist_ok=True)

    selection = run_period(
        draws=draws,
        draw_dates=draw_dates,
        source_hash=source_hash,
        pair_cfg=pair_cfg,
        front_cfg=front_cfg,
        cache_root=cache_root,
        period_start=iso_to_date(args.selection_start),
        period_end=iso_to_date(args.selection_end),
        back_weight=float(args.back_weight),
    )
    validation = run_period(
        draws=draws,
        draw_dates=draw_dates,
        source_hash=source_hash,
        pair_cfg=pair_cfg,
        front_cfg=front_cfg,
        cache_root=cache_root,
        period_start=iso_to_date(args.validation_start),
        period_end=iso_to_date(args.validation_end),
        back_weight=float(args.back_weight),
    )

    selected_pair = (
        selection["best"]["window_key"],
        selection["best"]["combo_id"],
    )
    selected_validation = next(
        item
        for item in validation["ranked_results"]
        if (item["window_key"], item["combo_id"]) == selected_pair
    )

    payload = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "source_file": str(source_file),
        "source_hash": source_hash,
        "source_issue_count": len(draws),
        "source_latest_issue": str(draws[-1].issue_id),
        "source_latest_draw_date": str(draws[-1].draw_date),
        "candidate_windows": [dict(item) for item in TOP10_WINDOWS],
        "candidate_combos": list(TOP3_COMBO_IDS),
        "ranking_rule": {
            "high_grade_threshold": "4+1",
            "priority_order": list(tailmod.HIGH),
            "tie_breakers": [
                "total_profit",
                "winning_ticket_count",
                "issues_with_any_prize",
                "total_priority_score",
                "total_back_full_hit_count",
                "total_front_hit_count",
            ],
        },
        "selection": selection,
        "validation": validation,
        "selected_pair_validation": selected_validation,
    }

    reports_dir = paths.reports_dir / "window_feature_top3_exact"
    reports_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = reports_dir / f"window_feature_top3_exact_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)

    json_path = run_dir / "window_feature_top3_exact.json"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    (reports_dir / "window_feature_top3_exact_latest.json").write_text(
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

    print(json.dumps(
        {
            "selection_best": selection["best"],
            "selected_pair_validation": selected_validation,
            "validation_best": validation["best"],
        },
        ensure_ascii=False,
        indent=2,
    ))


if __name__ == "__main__":
    main()
