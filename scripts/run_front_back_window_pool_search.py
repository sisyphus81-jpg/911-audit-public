from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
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
from src.dlt_back.generate import (
    build_ranked_full_tickets,
    choose_recent_variant,
    choice_value,
    init_histories,
    resolve_adaptive_ranking_config,
)
from src.dlt_back.io import file_sha256, load_clean_rows, resolve_source_file
from src.dlt_back.metrics import infer_prize_rule_mode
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


def _recency_layers(main_window: int, mid_window: int = 300, *, short_window: int | None = None) -> list[dict[str, float]]:
    layers: list[dict[str, float]] = []
    if short_window is not None:
        layers.append({"window": int(short_window), "weight": 1.6})
    layers.append({"window": int(main_window), "weight": 1.0})
    layers.append({"window": int(mid_window), "weight": 0.35})
    return layers


def _build_case_catalog(
    base_pair_cfg: dict[str, object],
    base_front_cfg: dict[str, object],
) -> list[dict[str, object]]:
    def clone_pair() -> dict[str, object]:
        return dict(base_pair_cfg)

    def clone_front() -> dict[str, object]:
        return dict(base_front_cfg)

    cases: list[dict[str, object]] = []

    pair_cfg = clone_pair()
    front_cfg = clone_front()
    cases.append({"name": "base_300", "pair_cfg": pair_cfg, "front_cfg": front_cfg})

    pair_cfg = clone_pair()
    pair_cfg["recency_layers"] = _recency_layers(150)
    cases.append({"name": "back_main150", "pair_cfg": pair_cfg, "front_cfg": clone_front()})

    pair_cfg = clone_pair()
    pair_cfg["recency_layers"] = _recency_layers(120)
    cases.append({"name": "back_main120", "pair_cfg": pair_cfg, "front_cfg": clone_front()})

    front_cfg = clone_front()
    front_cfg["recency_layers"] = _recency_layers(150)
    cases.append({"name": "front_main150", "pair_cfg": clone_pair(), "front_cfg": front_cfg})

    pair_cfg = clone_pair()
    front_cfg = clone_front()
    pair_cfg["recency_layers"] = _recency_layers(150)
    front_cfg["recency_layers"] = _recency_layers(150)
    cases.append({"name": "both_main150", "pair_cfg": pair_cfg, "front_cfg": front_cfg})

    pair_cfg = clone_pair()
    pair_cfg["recency_layers"] = _recency_layers(150, short_window=50)
    cases.append({"name": "back_short50_main150", "pair_cfg": pair_cfg, "front_cfg": clone_front()})

    front_cfg = clone_front()
    front_cfg["recency_layers"] = _recency_layers(150, short_window=50)
    cases.append({"name": "front_short50_main150", "pair_cfg": clone_pair(), "front_cfg": front_cfg})

    pair_cfg = clone_pair()
    front_cfg = clone_front()
    pair_cfg["recency_layers"] = _recency_layers(150, short_window=50)
    front_cfg["recency_layers"] = _recency_layers(150, short_window=50)
    cases.append({"name": "both_short50_main150", "pair_cfg": pair_cfg, "front_cfg": front_cfg})

    return cases


def _evaluate_case_rows(
    *,
    case_name: str,
    states,
    adaptive_ranking_cfg: dict[str, object],
    ticket_count: int,
    back_weight: float,
) -> dict[str, object]:
    histories_all, histories_by_rule = init_histories(list(adaptive_ranking_cfg["variant_names"]))
    payout_fallback_cache: dict[str, dict[str, float]] = {}
    issue_rows: list[dict[str, object]] = []
    chosen_counts: Counter[str] = Counter()
    tier7_counts: Counter[str] = Counter()
    totals = {name: 0.0 for name in METRIC_NAMES}

    for state in states:
        truth_draw = state.truth_draw
        back_prediction = state.back_prediction
        front_prediction = state.front_prediction
        score_histories = histories_by_rule[str(truth_draw.prize_rule_mode)] if bool(adaptive_ranking_cfg["same_rule_only"]) else histories_all
        selected_variant_name, selection_recent_avgs = choose_recent_variant(
            score_histories,
            fallback_name=str(adaptive_ranking_cfg["fallback_name"]),
            lookback=int(adaptive_ranking_cfg["lookback"]),
            min_history=int(adaptive_ranking_cfg["min_history"]),
        )

        selected_variant_cfg = None
        selected_issue_result = None
        for variant in adaptive_ranking_cfg["variants"]:
            tickets = build_ranked_full_tickets(
                front_prediction,
                back_prediction,
                ticket_count=int(ticket_count),
                strategy=str(variant.get("strategy", "same_rank")),
                candidate_front_count=int(variant.get("candidate_front_count", ticket_count)),
                candidate_back_count=int(variant.get("candidate_back_count", ticket_count)),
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
            variant_result = _evaluate_ticket_block(
                truth_draw,
                tickets,
                back_weight=float(back_weight),
                payout_fallback_cache=payout_fallback_cache,
                include_details=False,
            )
            score_value = choice_value(
                ticket_profit=float(variant_result["ticket_profit"]),
                sum_best_ticket_priority_score=float(variant_result["sum_best_ticket_priority_score"]),
                priority_bonus=float(adaptive_ranking_cfg["priority_bonus"]),
            )
            histories_all[str(variant["name"])].append(score_value)
            histories_by_rule[str(truth_draw.prize_rule_mode)][str(variant["name"])].append(score_value)
            if str(variant["name"]) == selected_variant_name:
                selected_variant_cfg = dict(variant)
                selected_issue_result = variant_result

        assert selected_variant_cfg is not None
        assert selected_issue_result is not None

        chosen_counts.update([selected_variant_name])
        if str(truth_draw.prize_rule_mode) == "tier7":
            tier7_counts.update([selected_variant_name])
        for name in METRIC_NAMES:
            totals[name] += float(selected_issue_result[name])
        issue_rows.append(
            {
                "issue_id": truth_draw.issue_id,
                "draw_date": truth_draw.draw_date,
                "prize_rule_mode": truth_draw.prize_rule_mode,
                "truth_front": list(truth_draw.front_numbers),
                "truth_back": list(truth_draw.back_numbers),
                "front_top1": list(front_prediction.top1_front),
                "back_top1": list(back_prediction.top1_pair),
                "case_name": str(case_name),
                "selected_variant_name": selected_variant_name,
                "selected_variant_config": selected_variant_cfg,
                "selection_recent_avgs": selection_recent_avgs,
                **selected_issue_result,
            }
        )

    next_issue_id = str(int(issue_rows[-1]["issue_id"]) + 1).zfill(len(str(issue_rows[-1]["issue_id"])))
    next_rule_mode = infer_prize_rule_mode(next_issue_id)
    next_histories = histories_by_rule[next_rule_mode] if bool(adaptive_ranking_cfg["same_rule_only"]) else histories_all
    next_variant, next_recent_avgs = choose_recent_variant(
        next_histories,
        fallback_name=str(adaptive_ranking_cfg["fallback_name"]),
        lookback=int(adaptive_ranking_cfg["lookback"]),
        min_history=int(adaptive_ranking_cfg["min_history"]),
    )

    strategy_summary = {name: round(float(totals[name]), 6) for name in METRIC_NAMES}
    strategy_summary["avg_front_hits_per_issue"] = round(float(totals["total_front_hit_count"]) / max(1, len(issue_rows)), 6)
    strategy_summary["avg_back_atomic_hits_per_issue"] = round(float(totals["total_back_atomic_hit_count"]) / max(1, len(issue_rows)), 6)
    strategy_summary["back_full_cover_rate"] = round(float(totals["issues_with_back_full_cover"]) / max(1, len(issue_rows)), 6)

    return {
        "case_name": str(case_name),
        "issue_rows": issue_rows,
        "strategy_summary": strategy_summary,
        "finance_summary": _summarize_finance(issue_rows),
        "chosen_counts": dict(sorted(chosen_counts.items())),
        "tier7_chosen_counts": dict(sorted(tier7_counts.items())),
        "next_prediction": {
            "issue_id": next_issue_id,
            "rule_mode": next_rule_mode,
            "chosen_variant": next_variant,
            "recent_avgs": next_recent_avgs,
        },
    }


def _evaluate_case_pool(
    *,
    case_results_by_name: dict[str, dict[str, object]],
    case_names: list[str],
    lookback: int,
    min_history: int,
    priority_bonus: float,
    same_rule_only: bool,
    fallback_name: str,
) -> dict[str, object]:
    case_histories_all, case_histories_by_rule = init_histories(case_names)
    issue_count = len(case_results_by_name[case_names[0]]["issue_rows"])
    totals = {name: 0.0 for name in METRIC_NAMES}
    chosen_counts: Counter[str] = Counter()
    tier7_counts: Counter[str] = Counter()
    selected_issue_rows: list[dict[str, object]] = []

    for issue_index in range(issue_count):
        probe_row = case_results_by_name[case_names[0]]["issue_rows"][issue_index]
        rule_mode = str(probe_row["prize_rule_mode"])
        score_histories = case_histories_by_rule[rule_mode] if bool(same_rule_only) else case_histories_all
        chosen_case, case_recent_avgs = choose_recent_variant(
            score_histories,
            fallback_name=str(fallback_name),
            lookback=int(lookback),
            min_history=int(min_history),
        )

        for case_name in case_names:
            case_row = case_results_by_name[case_name]["issue_rows"][issue_index]
            score_value = choice_value(
                ticket_profit=float(case_row["ticket_profit"]),
                sum_best_ticket_priority_score=float(case_row["sum_best_ticket_priority_score"]),
                priority_bonus=float(priority_bonus),
            )
            case_histories_all[case_name].append(score_value)
            case_histories_by_rule[rule_mode][case_name].append(score_value)

            if case_name == chosen_case:
                chosen_counts.update([case_name])
                if rule_mode == "tier7":
                    tier7_counts.update([case_name])
                selected_issue_row = dict(case_row)
                selected_issue_row["pool_selected_case"] = case_name
                selected_issue_row["pool_recent_avgs"] = case_recent_avgs
                selected_issue_rows.append(selected_issue_row)
                for metric_name in METRIC_NAMES:
                    totals[metric_name] += float(case_row[metric_name])

    next_issue_id = str(int(selected_issue_rows[-1]["issue_id"]) + 1).zfill(len(str(selected_issue_rows[-1]["issue_id"])))
    next_rule_mode = infer_prize_rule_mode(next_issue_id)
    next_histories = case_histories_by_rule[next_rule_mode] if bool(same_rule_only) else case_histories_all
    next_case, next_case_recent_avgs = choose_recent_variant(
        next_histories,
        fallback_name=str(fallback_name),
        lookback=int(lookback),
        min_history=int(min_history),
    )
    strategy_summary = {name: round(float(totals[name]), 6) for name in METRIC_NAMES}
    strategy_summary["avg_front_hits_per_issue"] = round(float(totals["total_front_hit_count"]) / max(1, len(selected_issue_rows)), 6)
    strategy_summary["avg_back_atomic_hits_per_issue"] = round(float(totals["total_back_atomic_hit_count"]) / max(1, len(selected_issue_rows)), 6)
    strategy_summary["back_full_cover_rate"] = round(float(totals["issues_with_back_full_cover"]) / max(1, len(selected_issue_rows)), 6)
    finance_summary = _summarize_finance(selected_issue_rows)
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
        "issue_rows": selected_issue_rows,
        "next_prediction": {
            "issue_id": next_issue_id,
            "rule_mode": next_rule_mode,
            "chosen_case": next_case,
            "recent_avgs": next_case_recent_avgs,
            "chosen_variant": case_results_by_name[next_case]["next_prediction"]["chosen_variant"],
            "variant_recent_avgs": case_results_by_name[next_case]["next_prediction"]["recent_avgs"],
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="search front/back predictor window pool for 30-ticket mainline")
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
    base_pair_cfg = dict(config.get("backtest.pair", {}))
    base_front_cfg = dict(config.get("backtest.front", {}))
    ticket_ranking_cfg = dict(config.get("backtest.ticket_ranking", {}))
    adaptive_ranking_cfg = resolve_adaptive_ranking_config(ticket_ranking_cfg, pool_size=int(args.pool_size))
    state_cache_workers = int(resolve_state_workers(config, default_value=1))
    cache_enabled = bool(config.get("backtest.state_cache_enabled", True))
    case_catalog = _build_case_catalog(base_pair_cfg, base_front_cfg)

    case_results_by_name: dict[str, dict[str, object]] = {}
    case_table: list[dict[str, object]] = []
    for case in case_catalog:
        case_name = str(case["name"])
        states = build_front_back_issue_states(
            draws=draws,
            source_hash=source_hash,
            min_train_draws=int(min_train_draws),
            pair_cfg=dict(case["pair_cfg"]),
            front_cfg=dict(case["front_cfg"]),
            max_front_count=max(
                int(args.pool_size),
                max(int(item.get("candidate_front_count", args.pool_size)) for item in adaptive_ranking_cfg["variants"]),
            ),
            max_back_count=max(
                int(args.pool_size),
                max(int(item.get("candidate_back_count", args.pool_size)) for item in adaptive_ranking_cfg["variants"]),
            ),
            cache_dir=paths.processed_dir / "state_cache",
            cache_name=f"front_back_window_pool_{case_name}",
            enable_cache=cache_enabled,
            workers=int(state_cache_workers),
        )
        case_result = _evaluate_case_rows(
            case_name=case_name,
            states=states,
            adaptive_ranking_cfg=adaptive_ranking_cfg,
            ticket_count=int(args.pool_size),
            back_weight=float(args.back_weight),
        )
        case_results_by_name[case_name] = case_result
        case_table.append(
            {
                "case_name": case_name,
                "total_profit": float(case_result["finance_summary"]["total_profit"]),
                "roi": float(case_result["finance_summary"]["roi"]),
                "total_back_atomic_hit_count": float(case_result["strategy_summary"]["total_back_atomic_hit_count"]),
                "issues_with_back_full_cover": float(case_result["strategy_summary"]["issues_with_back_full_cover"]),
                "total_front_hit_count": float(case_result["strategy_summary"]["total_front_hit_count"]),
                "next_variant": str(case_result["next_prediction"]["chosen_variant"]),
            }
        )

    case_names = [str(item["name"]) for item in case_catalog]
    lookback_values = [6, 8, 12, 16, 20, 24, 30]
    min_history_values = [3, 4, 6]
    priority_bonus_values = [0.0, 2.0, 4.0, 8.0]
    same_rule_only_values = [False, True]
    fallback_name = case_names[0]

    combo_results: list[dict[str, object]] = []
    best_result: dict[str, object] | None = None
    for lookback in lookback_values:
        for min_history in min_history_values:
            if min_history > lookback:
                continue
            for priority_bonus in priority_bonus_values:
                for same_rule_only in same_rule_only_values:
                    result = _evaluate_case_pool(
                        case_results_by_name=case_results_by_name,
                        case_names=case_names,
                        lookback=int(lookback),
                        min_history=int(min_history),
                        priority_bonus=float(priority_bonus),
                        same_rule_only=bool(same_rule_only),
                        fallback_name=fallback_name,
                    )
                    combo_results.append(result)
                    if best_result is None:
                        best_result = result
                        continue
                    current_profit = float(result["finance_summary"]["total_profit"])
                    best_profit = float(best_result["finance_summary"]["total_profit"])
                    current_back_full = float(result["strategy_summary"]["issues_with_back_full_cover"])
                    best_back_full = float(best_result["strategy_summary"]["issues_with_back_full_cover"])
                    current_back_atomic = float(result["strategy_summary"]["total_back_atomic_hit_count"])
                    best_back_atomic = float(best_result["strategy_summary"]["total_back_atomic_hit_count"])
                    if current_profit > best_profit:
                        best_result = result
                    elif current_profit == best_profit and current_back_full > best_back_full:
                        best_result = result
                    elif current_profit == best_profit and current_back_full == best_back_full and current_back_atomic > best_back_atomic:
                        best_result = result

    assert best_result is not None
    random_totals = _simulate_random_totals(
        issue_count=len(best_result["issue_rows"]),
        pool_size=int(args.pool_size),
        simulations=int(args.simulations),
        seed=int(config.get("backtest.random_seed", 42)),
        issue_sample_count=int(args.issue_sample_count),
        back_weight=float(args.back_weight),
    )
    comparison = {
        f"{name}_percentile_vs_random": _percentile_rank(random_totals[name], float(best_result["strategy_summary"][name]))
        for name in METRIC_NAMES
    }
    comparison.update(
        {
            f"p_value_random_{name}_ge_strategy": _p_value_random_ge(random_totals[name], float(best_result["strategy_summary"][name]))
            for name in METRIC_NAMES
        }
    )

    combo_table = [
        {
            **result["combo"],
            "total_profit": float(result["finance_summary"]["total_profit"]),
            "roi": float(result["finance_summary"]["roi"]),
            "issues_with_back_full_cover": float(result["strategy_summary"]["issues_with_back_full_cover"]),
            "total_back_atomic_hit_count": float(result["strategy_summary"]["total_back_atomic_hit_count"]),
            "total_front_hit_count": float(result["strategy_summary"]["total_front_hit_count"]),
            "next_case": str(result["next_prediction"]["chosen_case"]),
        }
        for result in sorted(
            combo_results,
            key=lambda item: (
                float(item["finance_summary"]["total_profit"]),
                float(item["strategy_summary"]["issues_with_back_full_cover"]),
                float(item["strategy_summary"]["total_back_atomic_hit_count"]),
            ),
            reverse=True,
        )
    ]

    current_mainline_profit = _load_mainline_profit(paths)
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
            "state_cache_workers": int(state_cache_workers),
            "back_method": "pair_dirichlet_window_pool",
            "front_method": "front_dirichlet_window_pool",
        },
        "case_table": case_table,
        "search_space": {
            "lookback_values": lookback_values,
            "min_history_values": min_history_values,
            "priority_bonus_values": priority_bonus_values,
            "same_rule_only_values": same_rule_only_values,
            "fallback_name": fallback_name,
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
        "current_mainline_profit": current_mainline_profit,
        "beats_current_mainline": (
            None
            if current_mainline_profit is None
            else bool(float(best_result["finance_summary"]["total_profit"]) > float(current_mainline_profit))
        ),
    }

    report_root = paths.reports_dir / "front_back_window_pool"
    report_root.mkdir(parents=True, exist_ok=True)
    run_dir = report_root / f"front_back_window_pool_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    json_path, rows_path, md_path = _save_outputs(payload, best_result["issue_rows"], report_dir=run_dir)
    latest_json = report_root / "front_back_window_pool_latest.json"
    latest_md = report_root / "front_back_window_pool_latest.md"
    latest_rows = report_root / "front_back_window_pool_issue_rows_latest.jsonl"
    latest_json.write_text(json_path.read_text(encoding="utf-8"), encoding="utf-8")
    latest_md.write_text(md_path.read_text(encoding="utf-8"), encoding="utf-8")
    latest_rows.write_text(rows_path.read_text(encoding="utf-8"), encoding="utf-8")

    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
