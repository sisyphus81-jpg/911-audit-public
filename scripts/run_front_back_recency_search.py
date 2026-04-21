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
from src.utils import AppConfig, PathManager, setup_logging


def _build_recency_cases() -> list[dict[str, object]]:
    cases = [
        {"name": "base_300", "pair_layers": [], "front_layers": []},
        {"name": "main120_mid300", "pair_layers": [{"window": 120, "weight": 1.0}, {"window": 300, "weight": 0.35}], "front_layers": [{"window": 120, "weight": 1.0}, {"window": 300, "weight": 0.35}]},
        {"name": "main150_mid300", "pair_layers": [{"window": 150, "weight": 1.0}, {"window": 300, "weight": 0.35}], "front_layers": [{"window": 150, "weight": 1.0}, {"window": 300, "weight": 0.35}]},
        {"name": "short30_main120_mid300", "pair_layers": [{"window": 30, "weight": 1.6}, {"window": 120, "weight": 1.0}, {"window": 300, "weight": 0.35}], "front_layers": [{"window": 30, "weight": 1.6}, {"window": 120, "weight": 1.0}, {"window": 300, "weight": 0.35}]},
        {"name": "short50_main120_mid300", "pair_layers": [{"window": 50, "weight": 1.6}, {"window": 120, "weight": 1.0}, {"window": 300, "weight": 0.35}], "front_layers": [{"window": 50, "weight": 1.6}, {"window": 120, "weight": 1.0}, {"window": 300, "weight": 0.35}]},
        {"name": "short80_main120_mid300", "pair_layers": [{"window": 80, "weight": 1.6}, {"window": 120, "weight": 1.0}, {"window": 300, "weight": 0.35}], "front_layers": [{"window": 80, "weight": 1.6}, {"window": 120, "weight": 1.0}, {"window": 300, "weight": 0.35}]},
        {"name": "short30_main150_mid300", "pair_layers": [{"window": 30, "weight": 1.6}, {"window": 150, "weight": 1.0}, {"window": 300, "weight": 0.35}], "front_layers": [{"window": 30, "weight": 1.6}, {"window": 150, "weight": 1.0}, {"window": 300, "weight": 0.35}]},
        {"name": "short50_main150_mid300", "pair_layers": [{"window": 50, "weight": 1.6}, {"window": 150, "weight": 1.0}, {"window": 300, "weight": 0.35}], "front_layers": [{"window": 50, "weight": 1.6}, {"window": 150, "weight": 1.0}, {"window": 300, "weight": 0.35}]},
        {"name": "short80_main150_mid300", "pair_layers": [{"window": 80, "weight": 1.6}, {"window": 150, "weight": 1.0}, {"window": 300, "weight": 0.35}], "front_layers": [{"window": 80, "weight": 1.6}, {"window": 150, "weight": 1.0}, {"window": 300, "weight": 0.35}]},
    ]
    return cases


def _evaluate_case(
    *,
    case_name: str,
    draws,
    source_hash: str,
    min_train_draws: int,
    pair_cfg: dict[str, object],
    front_cfg: dict[str, object],
    ticket_ranking_cfg: dict[str, object],
    pool_size: int,
    back_weight: float,
    cache_dir: Path,
    cache_enabled: bool,
    workers: int,
) -> dict[str, object]:
    adaptive_ranking_cfg = resolve_adaptive_ranking_config(ticket_ranking_cfg, pool_size=int(pool_size))
    candidate_front_count = max(
        int(pool_size),
        max(int(item.get("candidate_front_count", pool_size)) for item in adaptive_ranking_cfg["variants"]),
    )
    candidate_back_count = max(
        int(pool_size),
        max(int(item.get("candidate_back_count", pool_size)) for item in adaptive_ranking_cfg["variants"]),
    )
    states = build_front_back_issue_states(
        draws=draws,
        source_hash=source_hash,
        min_train_draws=int(min_train_draws),
        pair_cfg=pair_cfg,
        front_cfg=front_cfg,
        max_front_count=int(candidate_front_count),
        max_back_count=int(candidate_back_count),
        cache_dir=cache_dir,
        cache_name=f"front_back_recency_{case_name}",
        enable_cache=bool(cache_enabled),
        workers=int(workers),
    )

    histories_all, histories_by_rule = init_histories(list(adaptive_ranking_cfg["variant_names"]))
    payout_fallback_cache: dict[str, dict[str, float]] = {}
    totals = {name: 0.0 for name in METRIC_NAMES}
    issue_rows: list[dict[str, object]] = []
    chosen_counts: Counter[str] = Counter()
    tier7_counts: Counter[str] = Counter()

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
            variant_tickets = build_ranked_full_tickets(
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
            variant_result = _evaluate_ticket_block(
                truth_draw,
                variant_tickets,
                back_weight=float(back_weight),
                payout_fallback_cache=payout_fallback_cache,
                include_details=str(variant["name"]) == selected_variant_name,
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
                "selected_variant_name": selected_variant_name,
                "selected_variant_config": selected_variant_cfg,
                "selection_recent_avgs": selection_recent_avgs,
                **selected_issue_result,
            }
        )

    strategy_summary = {name: round(float(totals[name]), 6) for name in METRIC_NAMES}
    strategy_summary["avg_front_hits_per_issue"] = round(float(totals["total_front_hit_count"]) / max(1, len(issue_rows)), 6)
    strategy_summary["avg_back_atomic_hits_per_issue"] = round(float(totals["total_back_atomic_hit_count"]) / max(1, len(issue_rows)), 6)
    strategy_summary["back_full_cover_rate"] = round(float(totals["issues_with_back_full_cover"]) / max(1, len(issue_rows)), 6)
    finance_summary = _summarize_finance(issue_rows)
    return {
        "case_name": case_name,
        "pair_layers": pair_cfg.get("recency_layers", []),
        "front_layers": front_cfg.get("recency_layers", []),
        "strategy_summary": strategy_summary,
        "finance_summary": finance_summary,
        "chosen_counts": dict(sorted(chosen_counts.items())),
        "tier7_chosen_counts": dict(sorted(tier7_counts.items())),
        "issue_rows": issue_rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="search front/back recency layer windows for current 30-ticket mainline")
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
    workers = int(resolve_state_workers(config, default_value=1))
    cache_enabled = bool(config.get("backtest.state_cache_enabled", True))
    cache_dir = paths.processed_dir / "state_cache"

    case_results: list[dict[str, object]] = []
    best_result: dict[str, object] | None = None
    for case in _build_recency_cases():
        pair_cfg = dict(base_pair_cfg)
        front_cfg = dict(base_front_cfg)
        if case["pair_layers"]:
            pair_cfg["recency_layers"] = list(case["pair_layers"])
        else:
            pair_cfg.pop("recency_layers", None)
        if case["front_layers"]:
            front_cfg["recency_layers"] = list(case["front_layers"])
        else:
            front_cfg.pop("recency_layers", None)

        result = _evaluate_case(
            case_name=str(case["name"]),
            draws=draws,
            source_hash=source_hash,
            min_train_draws=int(min_train_draws),
            pair_cfg=pair_cfg,
            front_cfg=front_cfg,
            ticket_ranking_cfg=ticket_ranking_cfg,
            pool_size=int(args.pool_size),
            back_weight=float(args.back_weight),
            cache_dir=cache_dir,
            cache_enabled=cache_enabled,
            workers=workers,
        )
        case_results.append(result)
        if best_result is None:
            best_result = result
            continue
        current_profit = float(result["finance_summary"]["total_profit"])
        best_profit = float(best_result["finance_summary"]["total_profit"])
        current_back_full = float(result["strategy_summary"]["issues_with_back_full_cover"])
        best_back_full = float(best_result["strategy_summary"]["issues_with_back_full_cover"])
        if current_profit > best_profit:
            best_result = result
        elif current_profit == best_profit and current_back_full > best_back_full:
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

    case_table = [
        {
            "case_name": str(item["case_name"]),
            "total_profit": float(item["finance_summary"]["total_profit"]),
            "roi": float(item["finance_summary"]["roi"]),
            "total_back_atomic_hit_count": float(item["strategy_summary"]["total_back_atomic_hit_count"]),
            "issues_with_back_full_cover": float(item["strategy_summary"]["issues_with_back_full_cover"]),
            "total_front_hit_count": float(item["strategy_summary"]["total_front_hit_count"]),
        }
        for item in sorted(
            case_results,
            key=lambda item: (
                float(item["finance_summary"]["total_profit"]),
                float(item["strategy_summary"]["issues_with_back_full_cover"]),
                float(item["strategy_summary"]["total_front_hit_count"]),
            ),
            reverse=True,
        )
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
        },
        "best_case": {
            "case_name": best_result["case_name"],
            "pair_layers": best_result["pair_layers"],
            "front_layers": best_result["front_layers"],
        },
        "strategy_summary": best_result["strategy_summary"],
        "finance_summary": best_result["finance_summary"],
        "chosen_counts": best_result["chosen_counts"],
        "tier7_chosen_counts": best_result["tier7_chosen_counts"],
        "random_summary": {name: _distribution_summary(values) for name, values in random_totals.items()},
        "comparison": comparison,
        "case_table": case_table,
    }

    report_root = paths.reports_dir / "front_back_recency_search"
    report_root.mkdir(parents=True, exist_ok=True)
    run_dir = report_root / f"front_back_recency_search_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    json_path, rows_path, md_path = _save_outputs(payload, best_result["issue_rows"], report_dir=run_dir)
    latest_json = report_root / "front_back_recency_search_latest.json"
    latest_md = report_root / "front_back_recency_search_latest.md"
    latest_rows = report_root / "front_back_recency_issue_rows_latest.jsonl"
    latest_json.write_text(json_path.read_text(encoding="utf-8"), encoding="utf-8")
    latest_md.write_text(md_path.read_text(encoding="utf-8"), encoding="utf-8")
    latest_rows.write_text(rows_path.read_text(encoding="utf-8"), encoding="utf-8")

    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
