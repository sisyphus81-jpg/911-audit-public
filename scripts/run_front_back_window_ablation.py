from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.run_front_back_pool30_compare import (  # noqa: E402
    METRIC_NAMES,
    _evaluate_ticket_block,
    _summarize_finance,
)
from src.dlt_back.backtest.issue_state_cache import build_front_back_issue_states, resolve_state_workers  # noqa: E402
from src.dlt_back.clean import attach_rule_versions, normalize_back_draw_rows  # noqa: E402
from src.dlt_back.io import file_sha256, load_clean_rows, resolve_source_file  # noqa: E402
from src.dlt_back.single_ticket import evaluate_single_case_rows  # noqa: E402
from src.utils import AppConfig, PathManager, setup_logging  # noqa: E402


def _layers(*windows: int) -> list[dict[str, float]]:
    ordered = [int(value) for value in windows if int(value) > 0]
    if not ordered:
        return []
    if len(ordered) == 1:
        return [{"window": ordered[0], "weight": 1.0}]
    if len(ordered) == 2:
        return [
            {"window": ordered[0], "weight": 1.6},
            {"window": ordered[1], "weight": 1.0},
        ]
    return [
        {"window": ordered[0], "weight": 1.6},
        {"window": ordered[1], "weight": 1.0},
        {"window": ordered[2], "weight": 0.35},
    ]


def _case_catalog(base_pair_cfg: dict[str, object], base_front_cfg: dict[str, object]) -> list[dict[str, object]]:
    def make_case(name: str, windows: tuple[int, ...]) -> dict[str, object]:
        max_window = max(int(value) for value in windows)
        pair_cfg = {**dict(base_pair_cfg), "window": max_window}
        front_cfg = {**dict(base_front_cfg), "window": max_window}
        layers = _layers(*windows)
        if len(layers) == 1:
            pair_cfg.pop("recency_layers", None)
            front_cfg.pop("recency_layers", None)
        else:
            pair_cfg["recency_layers"] = layers
            front_cfg["recency_layers"] = layers
        return {
            "name": str(name),
            "windows": list(windows),
            "pair_cfg": pair_cfg,
            "front_cfg": front_cfg,
        }

    return [
        make_case("only_30", (30,)),
        make_case("only_60", (60,)),
        make_case("only_100", (100,)),
        make_case("win_30_60", (30, 60)),
        make_case("win_30_100", (30, 100)),
        make_case("win_60_100", (60, 100)),
        make_case("win_30_60_100", (30, 60, 100)),
    ]


def _build_case_summary(
    *,
    case_name: str,
    windows: list[int],
    case_result: dict[str, object],
) -> dict[str, object]:
    strategy_summary = dict(case_result["strategy_summary"])
    finance_summary = _summarize_finance(list(case_result["issue_rows"]))
    return {
        "case_name": str(case_name),
        "windows": list(windows),
        "total_back_full_hit_count": float(strategy_summary["total_back_full_hit_count"]),
        "total_back_atomic_hit_count": float(strategy_summary["total_back_atomic_hit_count"]),
        "total_front_hit_count": float(strategy_summary["total_front_hit_count"]),
        "total_priority_score": float(strategy_summary["total_priority_score"]),
        "total_profit": float(finance_summary["total_profit"]),
        "roi": float(finance_summary["roi"]),
        "winning_ticket_count": int(finance_summary["winning_ticket_count"]),
        "issues_with_any_prize": int(finance_summary["issues_with_any_prize"]),
        "prize_counts_named": dict(finance_summary["prize_counts_named"]),
        "atomic_counts": dict(finance_summary["atomic_counts"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="单注全空间：30/60/100窗口消融实验")
    parser.add_argument("--source-file", default=None)
    parser.add_argument("--back-weight", type=float, default=3.0)
    args = parser.parse_args()

    config = AppConfig(ROOT_DIR)
    paths = PathManager(config)
    paths.ensure_dirs()
    setup_logging(paths.logs_dir, level=str(config.get("app.log_level", "INFO")))

    source_path = resolve_source_file(
        ROOT_DIR,
        source_file=args.source_file,
        pattern=str(config.get("backtest.source_pattern", "data/raw/dlt_clean_*.json")),
    )
    source_hash = file_sha256(source_path)
    rows = load_clean_rows(source_path)
    draws = normalize_back_draw_rows(rows, source_path, source_hash)
    draws = attach_rule_versions(draws, config.get("backtest.rule_versions", []))

    pair_cfg = dict(config.get("backtest.pair", {}))
    front_cfg = dict(config.get("backtest.front", {}))
    single_space_cfg = dict(config.get("backtest.single_space", {}))
    min_train_draws = 100
    workers = int(resolve_state_workers(config, default_value=1))

    cases = _case_catalog(pair_cfg, front_cfg)
    case_summaries: list[dict[str, object]] = []
    case_results: dict[str, dict[str, object]] = {}

    for case in cases:
        case_name = str(case["name"])
        states = build_front_back_issue_states(
            draws=draws,
            source_hash=source_hash,
            min_train_draws=min_train_draws,
            pair_cfg=dict(case["pair_cfg"]),
            front_cfg=dict(case["front_cfg"]),
            max_front_count=1,
            max_back_count=1,
            cache_dir=paths.processed_dir / "state_cache",
            cache_name=f"window_ablation_{case_name}",
            enable_cache=bool(config.get("backtest.state_cache_enabled", True)),
            workers=workers,
        )
        case_result = evaluate_single_case_rows(
            case_name=case_name,
            states=states,
            initial_history_fronts=[draw.front_numbers for draw in draws[:min_train_draws] if len(draw.front_numbers) == 5],
            back_weight=float(args.back_weight),
            evaluate_ticket_block=_evaluate_ticket_block,
            metric_names=METRIC_NAMES,
            single_space_cfg=single_space_cfg,
        )
        case_results[case_name] = case_result
        case_summaries.append(
            _build_case_summary(
                case_name=case_name,
                windows=list(case["windows"]),
                case_result=case_result,
            )
        )

    by_priority = sorted(case_summaries, key=lambda item: (float(item["total_priority_score"]), float(item["total_front_hit_count"])), reverse=True)
    by_profit = sorted(case_summaries, key=lambda item: float(item["total_profit"]), reverse=True)
    by_back_full = sorted(case_summaries, key=lambda item: (float(item["total_back_full_hit_count"]), float(item["total_back_atomic_hit_count"])), reverse=True)

    payload = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "source_file": str(source_path),
        "source_hash": source_hash,
        "issue_count": len(next(iter(case_results.values()))["issue_rows"]) if case_results else 0,
        "ticket_count": 1,
        "single_space": dict(single_space_cfg),
        "ablation_cases": case_summaries,
        "rankings": {
            "by_priority_score": [str(item["case_name"]) for item in by_priority],
            "by_profit": [str(item["case_name"]) for item in by_profit],
            "by_back_full": [str(item["case_name"]) for item in by_back_full],
        },
        "best_cases": {
            "priority_score": by_priority[0] if by_priority else None,
            "profit": by_profit[0] if by_profit else None,
            "back_full": by_back_full[0] if by_back_full else None,
        },
    }

    report_root = paths.reports_dir / "window_ablation"
    report_root.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = report_root / f"window_ablation_{timestamp}"
    run_dir.mkdir(parents=True, exist_ok=True)

    json_path = run_dir / "window_ablation.json"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    latest_json = report_root / "window_ablation_latest.json"
    latest_json.write_text(json_path.read_text(encoding="utf-8"), encoding="utf-8")

    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
