from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.run_front_back_pool30_compare import (
    METRIC_NAMES,
    _distribution_summary,
    _evaluate_ticket_block,
    _p_value_random_ge,
    _percentile_rank,
    _simulate_random_totals,
    _summarize_finance,
)
from src.dlt_back.backtest.issue_state_cache import build_front_back_issue_states, resolve_state_workers
from src.dlt_back.clean import attach_rule_versions, normalize_back_draw_rows
from src.dlt_back.io import file_sha256, load_clean_rows, resolve_source_file
from src.dlt_back.single_ticket import evaluate_single_case_pool, evaluate_single_case_rows
from src.dlt_back.window_pool import resolve_window_pool_config
from src.utils import AppConfig, PathManager, setup_logging


def _save_single_outputs(payload: dict[str, object], issue_rows: list[dict[str, object]], *, report_dir: Path) -> tuple[Path, Path]:
    report_dir.mkdir(parents=True, exist_ok=True)
    json_path = report_dir / "front_back_single_compare.json"
    rows_path = report_dir / "front_back_single_issue_rows.jsonl"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    with rows_path.open("w", encoding="utf-8") as handle:
        for row in issue_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return json_path, rows_path


def _load_pool30_profit(paths: PathManager) -> float | None:
    latest_path = paths.reports_dir / "front_back_pool_compare" / "front_back_pool30_compare_latest.json"
    if not latest_path.exists():
        return None
    try:
        payload = json.loads(latest_path.read_text(encoding="utf-8"))
        return float(payload["finance_summary"]["total_profit"])
    except Exception:
        return None


def main() -> None:
    parser = argparse.ArgumentParser(description="单注真回测，专门看第一注准不准")
    parser.add_argument("--source-file", default=None)
    parser.add_argument("--simulations", type=int, default=3000)
    parser.add_argument("--issue-sample-count", type=int, default=4096)
    parser.add_argument("--back-weight", type=float, default=3.0)
    parser.add_argument("--score-mode", default="back_exact")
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

    min_train_draws = int(config.get("backtest.min_train_draws", 300))
    pair_cfg = dict(config.get("backtest.pair", {}))
    front_cfg = dict(config.get("backtest.front", {}))
    single_space_cfg = dict(config.get("backtest.single_space", {}))
    window_pool_cfg = resolve_window_pool_config(
        config.get("backtest.window_pool", {}),
        base_pair_cfg=pair_cfg,
        base_front_cfg=front_cfg,
    )
    if bool(single_space_cfg.get("enabled", False)) and single_space_cfg.get("case_names"):
        keep_names = [str(item) for item in list(single_space_cfg.get("case_names", [])) if str(item).strip()]
        window_pool_cfg["cases"] = [case for case in window_pool_cfg["cases"] if str(case["name"]) in keep_names]
        window_pool_cfg["case_names"] = [str(case["name"]) for case in window_pool_cfg["cases"]]
        if str(window_pool_cfg["fallback_name"]) not in window_pool_cfg["case_names"] and window_pool_cfg["case_names"]:
            window_pool_cfg["fallback_name"] = str(window_pool_cfg["case_names"][0])
    fixed_case_name = str(single_space_cfg.get("fixed_case", "")).strip()
    if bool(single_space_cfg.get("enabled", False)) and fixed_case_name:
        window_pool_cfg["cases"] = [case for case in window_pool_cfg["cases"] if str(case["name"]) == fixed_case_name]
        window_pool_cfg["case_names"] = [str(case["name"]) for case in window_pool_cfg["cases"]]
        if window_pool_cfg["case_names"]:
            window_pool_cfg["fallback_name"] = str(window_pool_cfg["case_names"][0])
    workers = int(resolve_state_workers(config, default_value=1))

    case_results_by_name: dict[str, dict[str, object]] = {}
    case_table: list[dict[str, object]] = []
    for case in window_pool_cfg["cases"]:
        case_name = str(case["name"])
        states = build_front_back_issue_states(
            draws=draws,
            source_hash=source_hash,
            min_train_draws=int(min_train_draws),
            pair_cfg=dict(case["pair_cfg"]),
            front_cfg=dict(case["front_cfg"]),
            max_front_count=1,
            max_back_count=1,
            cache_dir=paths.processed_dir / "state_cache",
            cache_name=f"front_back_single_{case_name}",
            enable_cache=bool(config.get("backtest.state_cache_enabled", True)),
            workers=int(workers),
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
        finance_summary = _summarize_finance(case_result["issue_rows"])
        case_results_by_name[case_name] = case_result
        case_table.append(
            {
                "case_name": case_name,
                "total_profit": float(finance_summary["total_profit"]),
                "roi": float(finance_summary["roi"]),
                "total_back_atomic_hit_count": float(case_result["strategy_summary"]["total_back_atomic_hit_count"]),
                "issues_with_back_full_cover": float(case_result["strategy_summary"]["issues_with_back_full_cover"]),
                "total_front_hit_count": float(case_result["strategy_summary"]["total_front_hit_count"]),
            }
        )

    pool_result = evaluate_single_case_pool(
        case_results_by_name=case_results_by_name,
        case_names=list(window_pool_cfg["case_names"]),
        lookback=int(window_pool_cfg["lookback"]),
        min_history=int(window_pool_cfg["min_history"]),
        priority_bonus=float(window_pool_cfg["priority_bonus"]),
        same_rule_only=bool(window_pool_cfg["same_rule_only"]),
        fallback_name=str(window_pool_cfg["fallback_name"]),
        metric_names=METRIC_NAMES,
        score_mode=str(args.score_mode),
    )
    issue_rows = list(pool_result["issue_rows"])
    strategy_summary = dict(pool_result["strategy_summary"])
    finance_summary = _summarize_finance(issue_rows)

    random_totals = _simulate_random_totals(
        issue_count=len(issue_rows),
        pool_size=1,
        simulations=int(args.simulations),
        seed=int(config.get("backtest.random_seed", 42)),
        issue_sample_count=int(args.issue_sample_count),
        back_weight=float(args.back_weight),
    )
    random_summary = {name: _distribution_summary(values) for name, values in random_totals.items()}
    comparison = {
        f"{name}_percentile_vs_random": _percentile_rank(random_totals[name], float(strategy_summary[name]))
        for name in METRIC_NAMES
    }
    comparison.update(
        {
            f"p_value_random_{name}_ge_strategy": _p_value_random_ge(random_totals[name], float(strategy_summary[name]))
            for name in METRIC_NAMES
        }
    )

    payload = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "config": {
            "source_file": str(source_path),
            "source_hash": source_hash,
            "issue_count": len(issue_rows),
            "ticket_count": 1,
            "simulations": int(args.simulations),
            "issue_sample_count": int(args.issue_sample_count),
            "back_weight": float(args.back_weight),
            "back_method": "pair_dirichlet_window_pool_full_space" if bool(single_space_cfg.get("enabled", False)) else "pair_dirichlet_window_pool",
            "front_method": "front_dirichlet_window_pool_full_space" if bool(single_space_cfg.get("enabled", False)) else "front_dirichlet_window_pool",
            "single_space": dict(single_space_cfg),
        },
        "strategy_summary": strategy_summary,
        "finance_summary": finance_summary,
        "random_summary": random_summary,
        "comparison": comparison,
        "window_pool": {
            "enabled": True,
            "score_mode": str(args.score_mode),
            "case_names": list(window_pool_cfg["case_names"]),
            "fallback_name": str(window_pool_cfg["fallback_name"]),
            "lookback": int(window_pool_cfg["lookback"]),
            "min_history": int(window_pool_cfg["min_history"]),
            "priority_bonus": float(window_pool_cfg["priority_bonus"]),
            "same_rule_only": bool(window_pool_cfg["same_rule_only"]),
            "chosen_counts": dict(pool_result["chosen_counts"]),
            "tier7_chosen_counts": dict(pool_result["tier7_chosen_counts"]),
            "next_prediction": dict(pool_result["next_prediction"]),
            "case_table": case_table,
        },
        "pool30_profit_reference": _load_pool30_profit(paths),
    }

    report_root = paths.reports_dir / "front_back_single_compare"
    report_root.mkdir(parents=True, exist_ok=True)
    run_dir = report_root / f"front_back_single_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    json_path, rows_path = _save_single_outputs(payload, issue_rows, report_dir=run_dir)
    latest_json = report_root / "front_back_single_compare_latest.json"
    latest_rows = report_root / "front_back_single_issue_rows_latest.jsonl"
    latest_json.write_text(json_path.read_text(encoding="utf-8"), encoding="utf-8")
    latest_rows.write_text(rows_path.read_text(encoding="utf-8"), encoding="utf-8")

    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
