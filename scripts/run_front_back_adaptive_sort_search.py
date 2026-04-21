from __future__ import annotations

import argparse
import math
import json
import os
import pickle
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path
from statistics import mean

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.dlt_back.backtest.issue_state_cache import build_front_back_issue_states, resolve_state_workers
from scripts.run_front_back_pool30_compare import (
    METRIC_NAMES,
    TICKET_PRICE,
    _distribution_summary,
    _fetch_basic_payouts_from_500,
    _issue_metrics,
    _p_value_random_ge,
    _percentile_rank,
    _save_outputs,
    _simulate_random_totals,
    _summarize_finance,
)
from src.dlt_back.clean import attach_rule_versions, normalize_back_draw_rows
from src.dlt_back.generate import build_ranked_full_tickets, variant_list
from src.dlt_back.io import file_sha256, load_clean_rows, resolve_source_file
from src.dlt_back.metrics import combined_priority_score, evaluate_basic_ticket_prize, infer_prize_rule_mode, resolve_prize_rule_mode
from src.utils import AppConfig, PathManager, setup_logging


def _recent_mean(values: list[float], *, lookback: int, min_history: int) -> float | None:
    tail = list(values[-max(1, int(lookback)) :])
    if len(tail) < int(min_history):
        return None
    return float(mean(tail))


def _choice_value(issue_row: dict[str, object], *, priority_bonus: float) -> float:
    return float(issue_row["ticket_profit"]) + float(priority_bonus) * float(issue_row["sum_best_ticket_priority_score"])


def _choose_variant(
    histories: dict[str, list[float]],
    *,
    fallback_name: str,
    lookback: int,
    min_history: int,
) -> tuple[str, dict[str, float | None]]:
    stats: dict[str, float | None] = {}
    best_name = str(fallback_name)
    best_value: float | None = None

    for name, values in histories.items():
        recent_avg = _recent_mean(values, lookback=int(lookback), min_history=int(min_history))
        stats[name] = recent_avg
        if recent_avg is None:
            continue
        if best_value is None or recent_avg > best_value:
            best_name = str(name)
            best_value = float(recent_avg)

    return best_name, stats


def _build_issue_variant_rows(
    draws,
    *,
    source_hash: str,
    cache_dir: Path,
    state_cache_enabled: bool,
    state_cache_workers: int,
    min_train_draws: int,
    pool_size: int,
    variant_names: list[str] | None,
    pair_cfg: dict[str, object],
    front_cfg: dict[str, object],
    back_weight: float,
) -> list[dict[str, object]]:
    variants = variant_list(int(pool_size))
    if variant_names:
        allowed = {str(name).strip() for name in variant_names if str(name).strip()}
        variants = [variant for variant in variants if str(variant["name"]) in allowed]
    if not variants:
        raise ValueError("no ranking variants selected")
    max_front_count = max(int(variant.get("candidate_front_count", pool_size)) for variant in variants)
    max_back_count = max(int(variant.get("candidate_back_count", pool_size)) for variant in variants)
    payout_fallback_cache: dict[str, dict[str, float]] = {}
    issue_rows: list[dict[str, object]] = []
    issue_states = build_front_back_issue_states(
        draws=draws,
        source_hash=source_hash,
        min_train_draws=int(min_train_draws),
        pair_cfg=pair_cfg,
        front_cfg=front_cfg,
        max_front_count=int(max_front_count),
        max_back_count=int(max_back_count),
        cache_dir=cache_dir,
        cache_name="front_back_adaptive_sort",
        enable_cache=bool(state_cache_enabled),
        workers=int(state_cache_workers),
    )

    for state in issue_states:
        truth_draw = state.truth_draw
        back_prediction = state.back_prediction
        front_prediction = state.front_prediction

        variant_rows: dict[str, dict[str, object]] = {}
        for variant in variants:
            tickets = build_ranked_full_tickets(
                front_prediction,
                back_prediction,
                ticket_count=int(pool_size),
                strategy=str(variant.get("strategy", "same_rank")),
                candidate_front_count=int(variant.get("candidate_front_count", pool_size)),
                candidate_back_count=int(variant.get("candidate_back_count", pool_size)),
                score_back_weight=float(variant.get("score_back_weight", back_weight)),
                rank_penalty=float(variant.get("rank_penalty", 0.01)),
                front_cap=variant.get("front_cap"),
                back_cap=variant.get("back_cap"),
                front_number_penalty=float(variant.get("front_number_penalty", 0.0)),
                back_number_penalty=float(variant.get("back_number_penalty", 0.0)),
                grid_front_count=int(variant.get("grid_front_count", 10)),
                grid_back_count=int(variant.get("grid_back_count", 3)),
                grid_order=str(variant.get("grid_order", "front_first")),
                front_rank_map=variant.get("front_rank_map"),
            )
            metrics = _issue_metrics(
                truth_draw.front_numbers,
                truth_draw.back_numbers,
                tickets,
                back_weight=float(back_weight),
            )
            winning_ticket_rows: list[dict[str, object]] = []
            issue_prize_counts: Counter[str] = Counter()
            issue_atomic_counts: Counter[str] = Counter()
            issue_revenue = 0.0
            unpriced_prize_ticket_count = 0

            for ticket_index, ticket in enumerate(tickets, start=1):
                prize_item = evaluate_basic_ticket_prize(
                    truth_draw,
                    ticket.front_numbers,
                    ticket.back_numbers,
                )
                if prize_item["prize_level"] is not None and not bool(prize_item["payout_known"]):
                    fallback_payouts = _fetch_basic_payouts_from_500(
                        truth_draw.issue_id,
                        payout_fallback_cache,
                    )
                    prize_level_key = str(prize_item["prize_level"])
                    if prize_level_key in fallback_payouts:
                        truth_draw.prize_basic_payouts[prize_level_key] = float(fallback_payouts[prize_level_key])
                        prize_item = evaluate_basic_ticket_prize(
                            truth_draw,
                            ticket.front_numbers,
                            ticket.back_numbers,
                        )
                if prize_item["prize_level"] is None:
                    continue
                issue_prize_counts.update([str(prize_item["prize_level"])])
                issue_atomic_counts.update([str(prize_item["atomic"])])
                issue_revenue += float(prize_item["payout"])
                if not bool(prize_item["payout_known"]):
                    unpriced_prize_ticket_count += 1
                winning_ticket_rows.append(
                    {
                        "ticket_index": ticket_index,
                        "front": list(ticket.front_numbers),
                        "back": list(ticket.back_numbers),
                        "front_rank": ticket.front_rank,
                        "back_rank": ticket.back_rank,
                        **prize_item,
                    }
                )

            ticket_cost = float(pool_size) * TICKET_PRICE
            ticket_profit = issue_revenue - ticket_cost
            variant_rows[str(variant["name"])] = {
                "variant_name": str(variant["name"]),
                "variant_config": variant,
                "ticket_count": int(pool_size),
                "ticket_cost": round(ticket_cost, 2),
                "ticket_revenue": round(issue_revenue, 2),
                "ticket_profit": round(ticket_profit, 2),
                "winning_ticket_count": len(winning_ticket_rows),
                "unpriced_prize_ticket_count": int(unpriced_prize_ticket_count),
                "prize_counts": dict(sorted(issue_prize_counts.items(), key=lambda item: int(item[0]))),
                "atomic_counts": dict(sorted(issue_atomic_counts.items())),
                "winning_tickets": winning_ticket_rows,
                "tickets": [
                    {
                        "front": list(ticket.front_numbers),
                        "back": list(ticket.back_numbers),
                        "front_rank": ticket.front_rank,
                        "back_rank": ticket.back_rank,
                    }
                    for ticket in tickets
                ],
                **metrics,
            }

        issue_rows.append(
            {
                "issue_id": truth_draw.issue_id,
                "draw_date": truth_draw.draw_date,
                "prize_rule_mode": resolve_prize_rule_mode(truth_draw),
                "truth_front": list(truth_draw.front_numbers),
                "truth_back": list(truth_draw.back_numbers),
                "front_top1": list(front_prediction.top1_front),
                "back_top1": list(back_prediction.top1_pair),
                "variants": variant_rows,
            }
        )

    return issue_rows


def _evaluate_combo(
    issue_rows: list[dict[str, object]],
    *,
    lookback: int,
    min_history: int,
    priority_bonus: float,
    same_rule_only: bool,
    fallback_name: str,
) -> dict[str, object]:
    variant_names = list(issue_rows[0]["variants"].keys()) if issue_rows else []
    history_all: dict[str, list[float]] = {name: [] for name in variant_names}
    history_by_rule: dict[str, dict[str, list[float]]] = defaultdict(lambda: {name: [] for name in variant_names})
    chosen_issue_rows: list[dict[str, object]] = []
    chosen_counts: Counter[str] = Counter()
    tier7_counts: Counter[str] = Counter()

    for issue_row in issue_rows:
        rule_mode = str(issue_row["prize_rule_mode"])
        score_histories = history_by_rule[rule_mode] if same_rule_only else history_all
        chosen_name, stats = _choose_variant(
            score_histories,
            fallback_name=str(fallback_name),
            lookback=int(lookback),
            min_history=int(min_history),
        )
        chosen_variant_row = dict(issue_row["variants"][chosen_name])
        chosen_variant_row.update(
            {
                "issue_id": issue_row["issue_id"],
                "draw_date": issue_row["draw_date"],
                "prize_rule_mode": rule_mode,
                "truth_front": issue_row["truth_front"],
                "truth_back": issue_row["truth_back"],
                "front_top1": issue_row["front_top1"],
                "back_top1": issue_row["back_top1"],
                "chosen_variant": chosen_name,
                "selection_recent_avgs": stats,
            }
        )
        chosen_issue_rows.append(chosen_variant_row)
        chosen_counts.update([chosen_name])
        if rule_mode == "tier7":
            tier7_counts.update([chosen_name])

        for variant_name, variant_row in issue_row["variants"].items():
            value = _choice_value(variant_row, priority_bonus=float(priority_bonus))
            history_all[variant_name].append(value)
            history_by_rule[rule_mode][variant_name].append(value)

    totals = {name: 0.0 for name in METRIC_NAMES}
    for issue_row in chosen_issue_rows:
        for metric_name in METRIC_NAMES:
            totals[metric_name] += float(issue_row[metric_name])

    strategy_summary = {name: round(float(value), 6) for name, value in totals.items()}
    strategy_summary["avg_front_hits_per_issue"] = round(
        float(totals["total_front_hit_count"]) / max(1, len(chosen_issue_rows)),
        6,
    )
    strategy_summary["avg_back_atomic_hits_per_issue"] = round(
        float(totals["total_back_atomic_hit_count"]) / max(1, len(chosen_issue_rows)),
        6,
    )
    strategy_summary["back_full_cover_rate"] = round(
        float(totals["issues_with_back_full_cover"]) / max(1, len(chosen_issue_rows)),
        6,
    )
    finance_summary = _summarize_finance(chosen_issue_rows)

    next_rule_mode = infer_prize_rule_mode(str(int(str(issue_rows[-1]["issue_id"])) + 1).zfill(len(str(issue_rows[-1]["issue_id"]))))
    next_histories = history_by_rule[next_rule_mode] if same_rule_only else history_all
    next_variant, next_stats = _choose_variant(
        next_histories,
        fallback_name=str(fallback_name),
        lookback=int(lookback),
        min_history=int(min_history),
    )

    return {
        "combo": {
            "lookback": int(lookback),
            "min_history": int(min_history),
            "priority_bonus": float(priority_bonus),
            "same_rule_only": bool(same_rule_only),
            "fallback_name": str(fallback_name),
        },
        "strategy_summary": strategy_summary,
        "finance_summary": finance_summary,
        "chosen_counts": dict(sorted(chosen_counts.items())),
        "tier7_chosen_counts": dict(sorted(tier7_counts.items())),
        "issue_rows": chosen_issue_rows,
        "next_prediction": {
            "rule_mode": next_rule_mode,
            "chosen_variant": next_variant,
            "recent_avgs": next_stats,
        },
    }


def _build_combo_grid() -> list[dict[str, object]]:
    lookback_values = [4, 6, 8, 10, 12, 16, 20, 24]
    min_history_values = [3, 4, 6]
    priority_bonus_values = [0.0, 1.0, 2.0, 4.0, 6.0, 8.0]
    same_rule_only_values = [True, False]

    combos: list[dict[str, object]] = []
    for lookback in lookback_values:
        for min_history in min_history_values:
            if min_history > lookback:
                continue
            for priority_bonus in priority_bonus_values:
                for same_rule_only in same_rule_only_values:
                    combos.append(
                        {
                            "lookback": int(lookback),
                            "min_history": int(min_history),
                            "priority_bonus": float(priority_bonus),
                            "same_rule_only": bool(same_rule_only),
                        }
                    )
    return combos


def _chunked(items: list[dict[str, object]], chunk_size: int) -> list[list[dict[str, object]]]:
    return [items[index : index + chunk_size] for index in range(0, len(items), max(1, int(chunk_size)))]


def _build_search_issue_rows(issue_rows: list[dict[str, object]]) -> list[dict[str, object]]:
    slim_rows: list[dict[str, object]] = []
    keep_variant_keys = {
        "variant_name",
        "variant_config",
        "ticket_count",
        "ticket_cost",
        "ticket_revenue",
        "ticket_profit",
        "winning_ticket_count",
        "unpriced_prize_ticket_count",
        "prize_counts",
        "atomic_counts",
        *METRIC_NAMES,
    }
    for issue_row in issue_rows:
        slim_rows.append(
            {
                "issue_id": issue_row["issue_id"],
                "draw_date": issue_row["draw_date"],
                "prize_rule_mode": issue_row["prize_rule_mode"],
                "truth_front": issue_row["truth_front"],
                "truth_back": issue_row["truth_back"],
                "front_top1": issue_row["front_top1"],
                "back_top1": issue_row["back_top1"],
                "variants": {
                    name: {
                        key: value
                        for key, value in variant_row.items()
                        if key in keep_variant_keys
                    }
                    for name, variant_row in issue_row["variants"].items()
                },
            }
        )
    return slim_rows


def _write_worker_cache(cache_path: Path, payload: object) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("wb") as handle:
        pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)


def _read_worker_cache(cache_path: str | Path):
    with Path(cache_path).open("rb") as handle:
        return pickle.load(handle)


def _evaluate_combo_batch(
    *,
    issue_rows: list[dict[str, object]],
    combos: list[dict[str, object]],
    fallback_name: str,
) -> list[dict[str, object]]:
    results: list[dict[str, object]] = []
    for combo in combos:
        results.append(
            _evaluate_combo(
                issue_rows,
                lookback=int(combo["lookback"]),
                min_history=int(combo["min_history"]),
                priority_bonus=float(combo["priority_bonus"]),
                same_rule_only=bool(combo["same_rule_only"]),
                fallback_name=str(fallback_name),
            )
        )
    return results


def _evaluate_combo_batch_entry(task: dict[str, object]) -> list[dict[str, object]]:
    if "issue_rows_cache" in task:
        issue_rows = _read_worker_cache(task["issue_rows_cache"])
    else:
        issue_rows = list(task["issue_rows"])
    return _evaluate_combo_batch(
        issue_rows=issue_rows,
        combos=list(task["combos"]),
        fallback_name=str(task["fallback_name"]),
    )


def _resolve_search_workers(config, *, combo_count: int) -> int:
    configured = config.get("backtest.search_workers")
    if configured is not None:
        workers = int(configured)
    else:
        workers = int(resolve_state_workers(config, default_value=max(1, (os.cpu_count() or 1) - 1)))
    return max(1, min(int(combo_count), int(workers)))


def main() -> None:
    parser = argparse.ArgumentParser(description="search adaptive full-ticket ranking for front/back 30 tickets")
    parser.add_argument("--source-file", default=None)
    parser.add_argument("--pool-size", type=int, default=30)
    parser.add_argument("--simulations", type=int, default=3000)
    parser.add_argument("--issue-sample-count", type=int, default=4096)
    parser.add_argument("--back-weight", type=float, default=3.0)
    parser.add_argument("--variant-names", default="")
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
    ticket_ranking_cfg = config.get("backtest.ticket_ranking", {})
    ticket_strategy = str(ticket_ranking_cfg.get("strategy", "same_rank"))
    fallback_name = str(ticket_ranking_cfg.get("fallback_name", "same_rank"))
    if ticket_strategy != "adaptive_recent":
        fallback_name = str(ticket_strategy)

    issue_variant_rows = _build_issue_variant_rows(
        draws,
        source_hash=source_hash,
        cache_dir=paths.processed_dir / "state_cache",
        state_cache_enabled=bool(config.get("backtest.state_cache_enabled", True)),
        state_cache_workers=int(resolve_state_workers(config, default_value=1)),
        min_train_draws=int(min_train_draws),
        pool_size=int(args.pool_size),
        variant_names=[item.strip() for item in str(args.variant_names).split(",") if item.strip()],
        pair_cfg=pair_cfg,
        front_cfg=front_cfg,
        back_weight=float(args.back_weight),
    )
    search_issue_rows = _build_search_issue_rows(issue_variant_rows)

    combo_inputs = _build_combo_grid()
    search_workers = _resolve_search_workers(config, combo_count=len(combo_inputs))

    if search_workers <= 1 or len(combo_inputs) <= 1:
        combo_results = _evaluate_combo_batch(
            issue_rows=search_issue_rows,
            combos=combo_inputs,
            fallback_name=fallback_name,
        )
    else:
        chunk_size = max(1, math.ceil(len(combo_inputs) / search_workers))
        worker_cache_path = paths.processed_dir / "search_cache" / f"front_back_adaptive_sort_{source_hash[:16]}_{args.pool_size}.pkl"
        _write_worker_cache(worker_cache_path, search_issue_rows)
        tasks = [
            {
                "issue_rows_cache": str(worker_cache_path),
                "combos": combo_chunk,
                "fallback_name": fallback_name,
            }
            for combo_chunk in _chunked(combo_inputs, chunk_size)
        ]
        with ProcessPoolExecutor(max_workers=search_workers) as executor:
            parts = list(executor.map(_evaluate_combo_batch_entry, tasks))
        combo_results = [item for part in parts for item in part]

    best_result: dict[str, object] | None = None
    for result in combo_results:
        if best_result is None:
            best_result = result
            continue
        best_profit = float(best_result["finance_summary"]["total_profit"])
        current_profit = float(result["finance_summary"]["total_profit"])
        best_back_full = float(best_result["strategy_summary"]["issues_with_back_full_cover"])
        current_back_full = float(result["strategy_summary"]["issues_with_back_full_cover"])
        best_back_atomic = float(best_result["strategy_summary"]["total_back_atomic_hit_count"])
        current_back_atomic = float(result["strategy_summary"]["total_back_atomic_hit_count"])
        if current_profit > best_profit:
            best_result = result
        elif current_profit == best_profit and current_back_full > best_back_full:
            best_result = result
        elif (
            current_profit == best_profit
            and current_back_full == best_back_full
            and current_back_atomic > best_back_atomic
        ):
            best_result = result

    assert best_result is not None
    best_combo = dict(best_result["combo"])
    best_result = _evaluate_combo(
        issue_variant_rows,
        lookback=int(best_combo["lookback"]),
        min_history=int(best_combo["min_history"]),
        priority_bonus=float(best_combo["priority_bonus"]),
        same_rule_only=bool(best_combo["same_rule_only"]),
        fallback_name=fallback_name,
    )

    random_totals = _simulate_random_totals(
        issue_count=len(best_result["issue_rows"]),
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

    sorted_combos = sorted(
        combo_results,
        key=lambda item: (
            float(item["finance_summary"]["total_profit"]),
            float(item["strategy_summary"]["issues_with_back_full_cover"]),
            float(item["strategy_summary"]["total_back_atomic_hit_count"]),
        ),
        reverse=True,
    )
    combo_table = [
        {
            **item["combo"],
            "total_profit": float(item["finance_summary"]["total_profit"]),
            "roi": float(item["finance_summary"]["roi"]),
            "issues_with_back_full_cover": float(item["strategy_summary"]["issues_with_back_full_cover"]),
            "total_back_atomic_hit_count": float(item["strategy_summary"]["total_back_atomic_hit_count"]),
            "sum_best_ticket_priority_score": float(item["strategy_summary"]["sum_best_ticket_priority_score"]),
            "next_variant": str(item["next_prediction"]["chosen_variant"]),
        }
        for item in sorted_combos
    ]

    payload = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "config": {
            "source_file": str(source_path),
            "source_hash": source_hash,
            "issue_count": len(best_result["issue_rows"]),
            "pool_size": int(args.pool_size),
            "simulations": int(args.simulations),
            "issue_sample_count": int(args.issue_sample_count),
            "back_weight": float(args.back_weight),
            "back_method": "pair_dirichlet",
            "front_method": "front_dirichlet",
            "back_params": {
                "window": int(pair_cfg.get("window", 300)),
                "decay": float(pair_cfg.get("decay", 0.01)),
                "gamma": float(pair_cfg.get("gamma", 1.0)),
            },
            "front_params": {
                "window": int(front_cfg.get("window", 300)),
                "decay": float(front_cfg.get("decay", 0.01)),
                "alpha": float(front_cfg.get("alpha", 1.0)),
                "gap_beta": float(front_cfg.get("gap_beta", 0.2)),
                "number_pool_size": int(front_cfg.get("number_pool_size", 8)),
            },
            "ticket_ranking": {
                "strategy": "adaptive_sort",
                "fallback_name": fallback_name,
            },
            "search_workers": int(search_workers),
        },
        "search_space": {
            "lookback_values": sorted({int(item["lookback"]) for item in combo_inputs}),
            "min_history_values": sorted({int(item["min_history"]) for item in combo_inputs}),
            "priority_bonus_values": sorted({float(item["priority_bonus"]) for item in combo_inputs}),
            "same_rule_only_values": sorted({bool(item["same_rule_only"]) for item in combo_inputs}),
            "fallback_name": fallback_name,
            "variant_names": [name for name in [item.strip() for item in str(args.variant_names).split(",") if item.strip()]],
        },
        "best_combo": best_result["combo"],
        "next_prediction": best_result["next_prediction"],
        "strategy_summary": best_result["strategy_summary"],
        "finance_summary": best_result["finance_summary"],
        "chosen_counts": best_result["chosen_counts"],
        "tier7_chosen_counts": best_result["tier7_chosen_counts"],
        "random_summary": {name: _distribution_summary(values) for name, values in random_totals.items()},
        "comparison": comparison,
        "combo_table": combo_table,
    }

    report_root = paths.reports_dir / "front_back_adaptive_sort"
    report_root.mkdir(parents=True, exist_ok=True)
    run_dir = report_root / f"front_back_adaptive_sort_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    json_path, rows_path, md_path = _save_outputs(
        payload,
        best_result["issue_rows"],
        report_dir=run_dir,
    )
    latest_json = report_root / "front_back_adaptive_sort_latest.json"
    latest_md = report_root / "front_back_adaptive_sort_latest.md"
    latest_rows = report_root / "front_back_adaptive_sort_issue_rows_latest.jsonl"
    latest_json.write_text(json_path.read_text(encoding="utf-8"), encoding="utf-8")
    latest_md.write_text(md_path.read_text(encoding="utf-8"), encoding="utf-8")
    latest_rows.write_text(rows_path.read_text(encoding="utf-8"), encoding="utf-8")

    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
