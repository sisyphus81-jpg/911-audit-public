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

from scripts.run_front_back_pool30_compare import _fetch_basic_payouts_from_500
from src.dlt_back.backtest.issue_state_cache import build_front_back_issue_states, resolve_state_workers
from src.dlt_back.clean import attach_rule_versions, normalize_back_draw_rows
from src.dlt_back.generate import build_ranked_full_tickets, variant_list
from src.dlt_back.io import file_sha256, load_clean_rows, resolve_source_file
from src.dlt_back.metrics import (
    PRIZE_LEVEL_LABELS,
    combined_priority_score,
    evaluate_basic_ticket_prize,
    resolve_prize_rule_mode,
)
from src.dlt_back.models import predict_front_dirichlet, predict_pair_dirichlet
from src.utils import AppConfig, PathManager, setup_logging


TICKET_PRICE = 2.0


def _empty_bucket() -> dict[str, object]:
    return {
        "issue_count": 0,
        "total_priority_score": 0.0,
        "sum_best_ticket_priority_score": 0.0,
        "total_revenue": 0.0,
        "total_cost": 0.0,
        "winning_ticket_count": 0,
        "prize_counts": Counter(),
    }


def _finalize_bucket(bucket: dict[str, object]) -> dict[str, object]:
    total_cost = float(bucket["total_cost"])
    total_revenue = float(bucket["total_revenue"])
    total_profit = total_revenue - total_cost
    prize_counts = bucket["prize_counts"]
    return {
        "issue_count": int(bucket["issue_count"]),
        "total_priority_score": round(float(bucket["total_priority_score"]), 6),
        "sum_best_ticket_priority_score": round(float(bucket["sum_best_ticket_priority_score"]), 6),
        "total_revenue": round(total_revenue, 2),
        "total_cost": round(total_cost, 2),
        "total_profit": round(total_profit, 2),
        "roi": round(float(total_profit / total_cost), 6) if total_cost else 0.0,
        "winning_ticket_count": int(bucket["winning_ticket_count"]),
        "prize_counts": dict(sorted(prize_counts.items(), key=lambda item: int(item[0]))),
        "prize_counts_named": {
            PRIZE_LEVEL_LABELS.get(prize_level, prize_level): count
            for prize_level, count in sorted(prize_counts.items(), key=lambda item: int(item[0]))
        },
    }


def _variant_list(pool_size: int) -> list[dict[str, object]]:
    return variant_list(int(pool_size))


def main() -> None:
    parser = argparse.ArgumentParser(description="search full-ticket ranking strategies for front/back 30 tickets")
    parser.add_argument("--source-file", default=None)
    parser.add_argument("--pool-size", type=int, default=30)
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
    back_weight = 3.0
    variants = _variant_list(int(args.pool_size))
    max_front_count = max(int(variant.get("candidate_front_count", args.pool_size)) for variant in variants)
    max_back_count = max(int(variant.get("candidate_back_count", args.pool_size)) for variant in variants)
    issue_states = build_front_back_issue_states(
        draws=draws,
        source_hash=source_hash,
        min_train_draws=int(min_train_draws),
        pair_cfg=pair_cfg,
        front_cfg=front_cfg,
        max_front_count=int(max_front_count),
        max_back_count=int(max_back_count),
        cache_dir=paths.processed_dir / "state_cache",
        cache_name="front_back_sort_search",
        enable_cache=bool(config.get("backtest.state_cache_enabled", True)),
        workers=int(resolve_state_workers(config, default_value=1)),
    )

    buckets = {
        variant["name"]: {
            "all_history": _empty_bucket(),
            "tier7_period": _empty_bucket(),
            "config": variant,
        }
        for variant in variants
    }
    payout_fallback_cache: dict[str, dict[str, float]] = {}

    for state in issue_states:
        truth_draw = state.truth_draw
        back_prediction = state.back_prediction
        front_prediction = state.front_prediction
        truth_rule_mode = resolve_prize_rule_mode(truth_draw)

        for variant in variants:
            tickets = build_ranked_full_tickets(
                front_prediction,
                back_prediction,
                ticket_count=int(args.pool_size),
                strategy=str(variant.get("strategy", "same_rank")),
                candidate_front_count=int(variant.get("candidate_front_count", args.pool_size)),
                candidate_back_count=int(variant.get("candidate_back_count", args.pool_size)),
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
            variant_bucket = buckets[str(variant["name"])]
            bucket_names = ["all_history"]
            if truth_rule_mode == "tier7":
                bucket_names.append("tier7_period")

            best_ticket_score = 0.0
            issue_revenue = 0.0
            issue_prize_counts: Counter[str] = Counter()
            issue_winning_ticket_count = 0
            for ticket in tickets:
                ticket_score = combined_priority_score(
                    truth_draw.front_numbers,
                    truth_draw.back_numbers,
                    ticket.front_numbers,
                    ticket.back_numbers,
                    back_weight=back_weight,
                )
                if ticket_score > best_ticket_score:
                    best_ticket_score = float(ticket_score)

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
                if prize_item["prize_level"] is not None:
                    issue_winning_ticket_count += 1
                    issue_revenue += float(prize_item["payout"])
                    issue_prize_counts.update([str(prize_item["prize_level"])])

            issue_priority = 0.0
            for ticket in tickets:
                issue_priority += combined_priority_score(
                    truth_draw.front_numbers,
                    truth_draw.back_numbers,
                    ticket.front_numbers,
                    ticket.back_numbers,
                    back_weight=back_weight,
                )

            for bucket_name in bucket_names:
                bucket = variant_bucket[bucket_name]
                bucket["issue_count"] += 1
                bucket["total_priority_score"] += issue_priority
                bucket["sum_best_ticket_priority_score"] += best_ticket_score
                bucket["total_revenue"] += issue_revenue
                bucket["total_cost"] += float(args.pool_size) * TICKET_PRICE
                bucket["winning_ticket_count"] += issue_winning_ticket_count
                bucket["prize_counts"].update(issue_prize_counts)

    result_payload = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "source_file": str(source_path),
        "source_hash": source_hash,
        "pool_size": int(args.pool_size),
        "front_params": {
            "window": int(front_cfg.get("window", 300)),
            "decay": float(front_cfg.get("decay", 0.01)),
            "alpha": float(front_cfg.get("alpha", 1.0)),
            "gap_beta": float(front_cfg.get("gap_beta", 0.2)),
            "number_pool_size": int(front_cfg.get("number_pool_size", 8)),
        },
        "back_params": {
            "window": int(pair_cfg.get("window", 300)),
            "decay": float(pair_cfg.get("decay", 0.01)),
            "gamma": float(pair_cfg.get("gamma", 1.0)),
        },
        "variants": {},
    }
    for name, variant_bucket in buckets.items():
        result_payload["variants"][name] = {
            "config": variant_bucket["config"],
            "all_history": _finalize_bucket(variant_bucket["all_history"]),
            "tier7_period": _finalize_bucket(variant_bucket["tier7_period"]),
        }

    report_dir = paths.reports_dir / "front_back_sort_search"
    report_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = report_dir / f"front_back_sort_search_{timestamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    json_path = run_dir / "front_back_sort_search.json"
    md_path = run_dir / "front_back_sort_search.md"
    json_path.write_text(json.dumps(result_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# Front Back Sort Search",
        "",
        f"- pool_size: `{args.pool_size}`",
        f"- source_file: `{source_path}`",
        "",
    ]
    for name, variant_payload in result_payload["variants"].items():
        all_history = variant_payload["all_history"]
        tier7_period = variant_payload["tier7_period"]
        lines.extend(
            [
                f"## {name}",
                f"- total_profit: `{all_history['total_profit']}`",
                f"- roi: `{all_history['roi']}`",
                f"- sum_best_ticket_priority_score: `{all_history['sum_best_ticket_priority_score']}`",
                f"- tier7_total_profit: `{tier7_period['total_profit']}`",
                f"- tier7_sum_best_ticket_priority_score: `{tier7_period['sum_best_ticket_priority_score']}`",
                "",
            ]
        )
    md_path.write_text("\n".join(lines), encoding="utf-8")

    latest_json = report_dir / "front_back_sort_search_latest.json"
    latest_md = report_dir / "front_back_sort_search_latest.md"
    latest_json.write_text(json_path.read_text(encoding="utf-8"), encoding="utf-8")
    latest_md.write_text(md_path.read_text(encoding="utf-8"), encoding="utf-8")

    print(json.dumps(result_payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
