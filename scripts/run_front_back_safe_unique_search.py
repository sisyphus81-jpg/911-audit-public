from __future__ import annotations

import argparse
import math
import json
import os
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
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
    _save_outputs,
    _simulate_random_totals,
    _summarize_finance,
)
from src.dlt_back.backtest.issue_state_cache import build_front_back_issue_states, resolve_state_workers
from src.dlt_back.clean import attach_rule_versions, normalize_back_draw_rows
from src.dlt_back.generate import build_ranked_full_tickets
from src.dlt_back.io import file_sha256, load_clean_rows, resolve_source_file
from src.utils import AppConfig, PathManager, setup_logging


def _load_mainline_profit(paths: PathManager) -> float | None:
    latest_path = paths.reports_dir / "front_back_pool_compare" / "front_back_pool30_compare_latest.json"
    if not latest_path.exists():
        return None
    try:
        payload = json.loads(latest_path.read_text(encoding="utf-8"))
        return float(payload["finance_summary"]["total_profit"])
    except Exception:
        return None


def _candidate_configs(pool_size: int) -> list[dict[str, object]]:
    configs: list[dict[str, object]] = []
    for front_count in [8, 12, 20, 30]:
        for score_back_weight in [1.0, 2.0, 3.0]:
            for rank_penalty in [0.0, 0.01]:
                for front_cap in [None, 4, 2]:
                    if front_cap is not None and int(front_cap) * int(front_count) < int(pool_size):
                        continue
                    for front_number_penalty in [0.0, 0.05]:
                        configs.append(
                            {
                                "name": (
                                    "safe_joint_unique_"
                                    f"f{front_count}_bw{score_back_weight:g}_"
                                    f"rp{rank_penalty:g}_"
                                    f"fc{front_cap if front_cap is not None else 'none'}_"
                                    f"fnp{front_number_penalty:g}"
                                ),
                                "candidate_front_count": int(front_count),
                                "candidate_back_count": int(pool_size),
                                "score_back_weight": float(score_back_weight),
                                "rank_penalty": float(rank_penalty),
                                "front_cap": None if front_cap is None else int(front_cap),
                                "back_cap": 1,
                                "front_number_penalty": float(front_number_penalty),
                                "back_number_penalty": 0.0,
                            }
                        )
    return configs


def _evaluate_config(
    states,
    *,
    config_item: dict[str, object],
    pool_size: int,
    back_weight: float,
    payout_fallback_cache: dict[str, dict[str, float]],
    include_issue_rows: bool,
) -> dict[str, object]:
    totals = {name: 0.0 for name in METRIC_NAMES}
    total_cost = 0.0
    total_revenue = 0.0
    winning_ticket_count = 0
    issues_with_any_prize = 0
    positive_profit_issue_count = 0
    unpriced_prize_ticket_count = 0
    issue_rows: list[dict[str, object]] = []

    for state in states:
        tickets = build_ranked_full_tickets(
            state.front_prediction,
            state.back_prediction,
            ticket_count=int(pool_size),
            strategy="joint_top",
            candidate_front_count=int(config_item["candidate_front_count"]),
            candidate_back_count=int(config_item["candidate_back_count"]),
            score_back_weight=float(config_item["score_back_weight"]),
            rank_penalty=float(config_item["rank_penalty"]),
            front_cap=config_item["front_cap"],
            back_cap=int(config_item["back_cap"]),
            front_number_penalty=float(config_item["front_number_penalty"]),
            back_number_penalty=float(config_item["back_number_penalty"]),
        )
        issue_result = _evaluate_ticket_block(
            state.truth_draw,
            tickets,
            back_weight=float(back_weight),
            payout_fallback_cache=payout_fallback_cache,
            include_details=bool(include_issue_rows),
        )
        for name in METRIC_NAMES:
            totals[name] += float(issue_result[name])
        total_cost += float(issue_result["ticket_cost"])
        total_revenue += float(issue_result["ticket_revenue"])
        winning_ticket_count += int(issue_result["winning_ticket_count"])
        unpriced_prize_ticket_count += int(issue_result["unpriced_prize_ticket_count"])
        if int(issue_result["winning_ticket_count"]) > 0:
            issues_with_any_prize += 1
        if float(issue_result["ticket_profit"]) > 0:
            positive_profit_issue_count += 1

        if include_issue_rows:
            issue_rows.append(
                {
                    "issue_id": state.truth_draw.issue_id,
                    "draw_date": state.truth_draw.draw_date,
                    "prize_rule_mode": state.truth_draw.prize_rule_mode,
                    "truth_front": list(state.truth_draw.front_numbers),
                    "truth_back": list(state.truth_draw.back_numbers),
                    "front_top1": list(state.front_prediction.top1_front),
                    "back_top1": list(state.back_prediction.top1_pair),
                    "selected_variant_name": str(config_item["name"]),
                    "selected_variant_config": dict(config_item),
                    "selection_recent_avgs": {},
                    **issue_result,
                }
            )

    total_profit = total_revenue - total_cost
    finance_summary = {
        "ticket_price": 2.0,
        "pool_size": int(pool_size),
        "issue_count": len(states),
        "total_cost": round(float(total_cost), 2),
        "total_revenue": round(float(total_revenue), 2),
        "total_profit": round(float(total_profit), 2),
        "roi": round(float(total_profit / total_cost), 6) if total_cost else 0.0,
        "winning_ticket_count": int(winning_ticket_count),
        "issues_with_any_prize": int(issues_with_any_prize),
        "positive_profit_issue_count": int(positive_profit_issue_count),
        "unpriced_prize_ticket_count": int(unpriced_prize_ticket_count),
        "profit_is_lower_bound": bool(unpriced_prize_ticket_count > 0),
    }
    strategy_summary = {name: round(float(totals[name]), 6) for name in METRIC_NAMES}
    strategy_summary["avg_front_hits_per_issue"] = round(
        float(totals["total_front_hit_count"]) / max(1, len(states)),
        6,
    )
    strategy_summary["avg_back_atomic_hits_per_issue"] = round(
        float(totals["total_back_atomic_hit_count"]) / max(1, len(states)),
        6,
    )
    strategy_summary["back_full_cover_rate"] = round(
        float(totals["issues_with_back_full_cover"]) / max(1, len(states)),
        6,
    )
    if include_issue_rows:
        finance_summary = _summarize_finance(issue_rows)
    return {
        "config_item": dict(config_item),
        "strategy_summary": strategy_summary,
        "finance_summary": finance_summary,
        "issue_rows": issue_rows,
    }


def _chunked(items: list[dict[str, object]], chunk_size: int) -> list[list[dict[str, object]]]:
    return [items[index : index + chunk_size] for index in range(0, len(items), max(1, int(chunk_size)))]


def _write_worker_cache(cache_path: Path, payload: object) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("wb") as handle:
        pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)


def _read_worker_cache(cache_path: str | Path):
    with Path(cache_path).open("rb") as handle:
        return pickle.load(handle)


def _evaluate_config_batch(
    *,
    states,
    configs: list[dict[str, object]],
    pool_size: int,
    back_weight: float,
) -> list[dict[str, object]]:
    payout_fallback_cache: dict[str, dict[str, float]] = {}
    results: list[dict[str, object]] = []
    for config_item in configs:
        try:
            result = _evaluate_config(
                states,
                config_item=config_item,
                pool_size=int(pool_size),
                back_weight=float(back_weight),
                payout_fallback_cache=payout_fallback_cache,
                include_issue_rows=False,
            )
        except ValueError:
            continue
        results.append(result)
    return results


def _evaluate_config_batch_entry(task: dict[str, object]) -> list[dict[str, object]]:
    if "states_cache" in task:
        states = _read_worker_cache(task["states_cache"])
    else:
        states = list(task["states"])
    return _evaluate_config_batch(
        states=states,
        configs=list(task["configs"]),
        pool_size=int(task["pool_size"]),
        back_weight=float(task["back_weight"]),
    )


def _resolve_search_workers(config, *, config_count: int) -> int:
    configured = config.get("backtest.search_workers")
    if configured is not None:
        workers = int(configured)
    else:
        workers = int(resolve_state_workers(config, default_value=max(1, (os.cpu_count() or 1) - 1)))
    return max(1, min(int(config_count), int(workers)))


def main() -> None:
    parser = argparse.ArgumentParser(description="search safe unique-back front assignment for 30 tickets")
    parser.add_argument("--source-file", default=None)
    parser.add_argument("--pool-size", type=int, default=30)
    parser.add_argument("--simulations", type=int, default=3000)
    parser.add_argument("--issue-sample-count", type=int, default=4096)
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

    min_train_draws = int(config.get("backtest.min_train_draws", 300))
    pair_cfg = config.get("backtest.pair", {})
    front_cfg = config.get("backtest.front", {})
    configs = _candidate_configs(int(args.pool_size))
    max_front_count = max(int(item["candidate_front_count"]) for item in configs)

    states = build_front_back_issue_states(
        draws=draws,
        source_hash=source_hash,
        min_train_draws=int(min_train_draws),
        max_back_count=int(args.pool_size),
        max_front_count=int(max_front_count),
        pair_cfg=pair_cfg,
        front_cfg=front_cfg,
        cache_dir=paths.processed_dir / "state_cache",
        cache_name="front_back_safe_unique",
        enable_cache=bool(config.get("backtest.state_cache_enabled", True)),
        workers=int(resolve_state_workers(config, default_value=1)),
    )

    search_workers = _resolve_search_workers(config, config_count=len(configs))
    if search_workers <= 1 or len(configs) <= 1:
        scan_results = _evaluate_config_batch(
            states=states,
            configs=configs,
            pool_size=int(args.pool_size),
            back_weight=float(args.back_weight),
        )
    else:
        chunk_size = max(1, math.ceil(len(configs) / search_workers))
        worker_cache_path = paths.processed_dir / "search_cache" / f"front_back_safe_unique_{source_hash[:16]}_{args.pool_size}.pkl"
        _write_worker_cache(worker_cache_path, states)
        tasks = [
            {
                "states_cache": str(worker_cache_path),
                "configs": config_chunk,
                "pool_size": int(args.pool_size),
                "back_weight": float(args.back_weight),
            }
            for config_chunk in _chunked(configs, chunk_size)
        ]
        with ProcessPoolExecutor(max_workers=search_workers) as executor:
            parts = list(executor.map(_evaluate_config_batch_entry, tasks))
        scan_results = [item for part in parts for item in part]

    payout_fallback_cache: dict[str, dict[str, float]] = {}
    combo_table: list[dict[str, object]] = []
    best_result: dict[str, object] | None = None

    for result in scan_results:
        config_item = dict(result["config_item"])
        finance_summary = result["finance_summary"]
        strategy_summary = result["strategy_summary"]
        combo_table.append(
            {
                **dict(config_item),
                "total_profit": float(finance_summary["total_profit"]),
                "roi": float(finance_summary["roi"]),
                "total_front_hit_count": float(strategy_summary["total_front_hit_count"]),
                "issues_with_back_full_cover": float(strategy_summary["issues_with_back_full_cover"]),
                "total_back_atomic_hit_count": float(strategy_summary["total_back_atomic_hit_count"]),
                "unpriced_prize_ticket_count": int(finance_summary["unpriced_prize_ticket_count"]),
            }
        )
        if best_result is None:
            best_result = result
            continue

        current_profit = float(finance_summary["total_profit"])
        best_profit = float(best_result["finance_summary"]["total_profit"])
        current_front = float(strategy_summary["total_front_hit_count"])
        best_front = float(best_result["strategy_summary"]["total_front_hit_count"])
        if current_profit > best_profit:
            best_result = result
        elif current_profit == best_profit and current_front > best_front:
            best_result = result

    if best_result is None:
        raise RuntimeError("no valid safe unique-back config found")

    best_result = _evaluate_config(
        states,
        config_item=best_result["config_item"],
        pool_size=int(args.pool_size),
        back_weight=float(args.back_weight),
        payout_fallback_cache=payout_fallback_cache,
        include_issue_rows=True,
    )

    combo_table.sort(key=lambda item: (float(item["total_profit"]), float(item["total_front_hit_count"])), reverse=True)
    random_totals = _simulate_random_totals(
        issue_count=len(states),
        pool_size=int(args.pool_size),
        simulations=int(args.simulations),
        seed=int(config.get("backtest.random_seed", 42)),
        issue_sample_count=int(args.issue_sample_count),
        back_weight=float(args.back_weight),
    )
    comparison = {
        f"{name}_percentile_vs_random": _percentile_rank(
            random_totals[name],
            float(best_result["strategy_summary"][name]),
        )
        for name in METRIC_NAMES
    }
    comparison.update(
        {
            f"p_value_random_{name}_ge_strategy": _p_value_random_ge(
                random_totals[name],
                float(best_result["strategy_summary"][name]),
            )
            for name in METRIC_NAMES
        }
    )

    current_mainline_profit = _load_mainline_profit(paths)
    payload = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "config": {
            "source_file": str(source_path),
            "source_hash": source_hash,
            "issue_count": len(states),
            "pool_size": int(args.pool_size),
            "simulations": int(args.simulations),
            "issue_sample_count": int(args.issue_sample_count),
            "back_weight": float(args.back_weight),
            "back_method": "pair_dirichlet",
            "front_method": "front_dirichlet",
            "search_workers": int(search_workers),
        },
        "search_space": {
            "candidate_front_counts": sorted({int(item["candidate_front_count"]) for item in configs}),
            "score_back_weights": sorted({float(item["score_back_weight"]) for item in configs}),
            "rank_penalties": sorted({float(item["rank_penalty"]) for item in configs}),
            "front_caps": sorted(
                {
                    "none" if item["front_cap"] is None else int(item["front_cap"])
                    for item in configs
                },
                key=lambda value: (value == "none", value),
            ),
            "front_number_penalties": sorted({float(item["front_number_penalty"]) for item in configs}),
        },
        "best_config": best_result["config_item"],
        "strategy_summary": best_result["strategy_summary"],
        "finance_summary": best_result["finance_summary"],
        "random_summary": {name: _distribution_summary(values) for name, values in random_totals.items()},
        "comparison": comparison,
        "combo_table_top20": combo_table[:20],
        "current_mainline_profit": current_mainline_profit,
        "beats_current_mainline": (
            None
            if current_mainline_profit is None
            else bool(float(best_result["finance_summary"]["total_profit"]) > float(current_mainline_profit))
        ),
    }

    report_root = paths.reports_dir / "front_back_safe_unique_search"
    report_root.mkdir(parents=True, exist_ok=True)
    run_dir = report_root / f"front_back_safe_unique_search_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    json_path, rows_path, md_path = _save_outputs(payload, best_result["issue_rows"], report_dir=run_dir)
    latest_json = report_root / "front_back_safe_unique_search_latest.json"
    latest_md = report_root / "front_back_safe_unique_search_latest.md"
    latest_rows = report_root / "front_back_safe_unique_issue_rows_latest.jsonl"
    latest_json.write_text(json_path.read_text(encoding="utf-8"), encoding="utf-8")
    latest_md.write_text(md_path.read_text(encoding="utf-8"), encoding="utf-8")
    latest_rows.write_text(rows_path.read_text(encoding="utf-8"), encoding="utf-8")

    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
