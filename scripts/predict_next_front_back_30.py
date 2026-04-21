from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.run_front_back_pool30_compare import _evaluate_ticket_block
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
from src.dlt_back.models import predict_front_dirichlet, predict_pair_dirichlet
from src.dlt_back.window_pool import evaluate_window_case_pool, evaluate_window_case_rows, resolve_window_pool_config
from src.utils import AppConfig, PathManager, setup_logging


def next_issue_id(current_issue_id: str) -> str:
    return str(int(current_issue_id) + 1).zfill(len(current_issue_id))


def main() -> None:
    parser = argparse.ArgumentParser(description="生成下一期前后区 30 注整票")
    parser.add_argument("--source-file", default=None)
    parser.add_argument("--ticket-count", type=int, default=30)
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
    window_pool_cfg = resolve_window_pool_config(
        config.get("backtest.window_pool", {}),
        base_pair_cfg=dict(pair_cfg),
        base_front_cfg=dict(front_cfg),
    )
    state_cache_workers = resolve_state_workers(config, default_value=1)
    ticket_strategy = str(ticket_ranking_cfg.get("strategy", "same_rank"))
    adaptive_ranking_cfg: dict[str, object] | None = None
    selected_variant_name = ticket_strategy
    selected_variant_cfg = {
        "name": ticket_strategy,
        "strategy": ticket_strategy,
        "candidate_front_count": int(max(int(args.ticket_count), int(ticket_ranking_cfg.get("candidate_front_count", args.ticket_count)))),
        "candidate_back_count": int(max(int(args.ticket_count), int(ticket_ranking_cfg.get("candidate_back_count", args.ticket_count)))),
        "score_back_weight": float(ticket_ranking_cfg.get("score_back_weight", 3.0)),
        "rank_penalty": float(ticket_ranking_cfg.get("rank_penalty", 0.01)),
        "front_cap": ticket_ranking_cfg.get("front_cap"),
        "back_cap": ticket_ranking_cfg.get("back_cap"),
        "front_number_penalty": float(ticket_ranking_cfg.get("front_number_penalty", 0.0)),
        "back_number_penalty": float(ticket_ranking_cfg.get("back_number_penalty", 0.0)),
        "grid_front_count": int(ticket_ranking_cfg.get("grid_front_count", 10)),
        "grid_back_count": int(ticket_ranking_cfg.get("grid_back_count", 3)),
        "grid_order": str(ticket_ranking_cfg.get("grid_order", "front_first")),
    }
    recent_avgs: dict[str, float | None] = {}
    window_pool_payload: dict[str, object] | None = None
    runtime_pair_cfg = dict(pair_cfg)
    runtime_front_cfg = dict(front_cfg)

    if ticket_strategy == "adaptive_recent":
        adaptive_ranking_cfg = resolve_adaptive_ranking_config(
            ticket_ranking_cfg,
            pool_size=int(args.ticket_count),
        )
        candidate_front_count = max(
            int(args.ticket_count),
            max(int(item.get("candidate_front_count", args.ticket_count)) for item in adaptive_ranking_cfg["variants"]),
        )
        candidate_back_count = max(
            int(args.ticket_count),
            max(int(item.get("candidate_back_count", args.ticket_count)) for item in adaptive_ranking_cfg["variants"]),
        )
        if bool(window_pool_cfg["enabled"]):
            case_results_by_name: dict[str, dict[str, object]] = {}
            case_table: list[dict[str, object]] = []
            for case in window_pool_cfg["cases"]:
                case_name = str(case["name"])
                issue_states = build_front_back_issue_states(
                    draws=draws,
                    source_hash=source_hash,
                    min_train_draws=int(min_train_draws),
                    pair_cfg=dict(case["pair_cfg"]),
                    front_cfg=dict(case["front_cfg"]),
                    max_front_count=int(candidate_front_count),
                    max_back_count=int(candidate_back_count),
                    cache_dir=paths.processed_dir / "state_cache",
                    cache_name=f"predict_front_back_30_{case_name}",
                    enable_cache=bool(config.get("backtest.state_cache_enabled", True)),
                    workers=int(state_cache_workers),
                )
                case_result = evaluate_window_case_rows(
                    case_name=case_name,
                    states=issue_states,
                    adaptive_ranking_cfg=adaptive_ranking_cfg,
                    ticket_count=int(args.ticket_count),
                    back_weight=3.0,
                    evaluate_ticket_block=_evaluate_ticket_block,
                    metric_names=(
                        "total_back_atomic_hit_count",
                        "total_back_full_hit_count",
                        "issues_with_back_full_cover",
                        "total_front_hit_count",
                        "total_priority_score",
                        "sum_best_ticket_priority_score",
                    ),
                )
                case_results_by_name[case_name] = case_result
                case_table.append(
                    {
                        "case_name": case_name,
                        "next_variant": str(case_result["next_prediction"]["chosen_variant"]),
                    }
                )
            pool_result = evaluate_window_case_pool(
                case_results_by_name=case_results_by_name,
                case_names=list(window_pool_cfg["case_names"]),
                lookback=int(window_pool_cfg["lookback"]),
                min_history=int(window_pool_cfg["min_history"]),
                priority_bonus=float(window_pool_cfg["priority_bonus"]),
                same_rule_only=bool(window_pool_cfg["same_rule_only"]),
                fallback_name=str(window_pool_cfg["fallback_name"]),
                metric_names=(
                    "total_back_atomic_hit_count",
                    "total_back_full_hit_count",
                    "issues_with_back_full_cover",
                    "total_front_hit_count",
                    "total_priority_score",
                    "sum_best_ticket_priority_score",
                ),
            )
            selected_case_name = str(pool_result["next_prediction"]["chosen_case"])
            recent_avgs = dict(pool_result["next_prediction"]["variant_recent_avgs"])
            selected_variant_name = str(pool_result["next_prediction"]["chosen_variant"])
            selected_variant_cfg = next(
                dict(item)
                for item in adaptive_ranking_cfg["variants"]
                if str(item["name"]) == selected_variant_name
            )
            selected_case_cfg = next(
                dict(item)
                for item in window_pool_cfg["cases"]
                if str(item["name"]) == selected_case_name
            )
            runtime_pair_cfg = dict(selected_case_cfg["pair_cfg"])
            runtime_front_cfg = dict(selected_case_cfg["front_cfg"])
            window_pool_payload = {
                "enabled": True,
                "case_names": list(window_pool_cfg["case_names"]),
                "fallback_name": str(window_pool_cfg["fallback_name"]),
                "lookback": int(window_pool_cfg["lookback"]),
                "min_history": int(window_pool_cfg["min_history"]),
                "priority_bonus": float(window_pool_cfg["priority_bonus"]),
                "same_rule_only": bool(window_pool_cfg["same_rule_only"]),
                "chosen_case": selected_case_name,
                "recent_avgs": dict(pool_result["next_prediction"]["recent_avgs"]),
                "case_table": case_table,
            }
        else:
            histories_all, histories_by_rule = init_histories(list(adaptive_ranking_cfg["variant_names"]))
            payout_fallback_cache: dict[str, dict[str, float]] = {}
            issue_states = build_front_back_issue_states(
                draws=draws,
                source_hash=source_hash,
                min_train_draws=int(min_train_draws),
                pair_cfg=pair_cfg,
                front_cfg=front_cfg,
                max_front_count=int(candidate_front_count),
                max_back_count=int(candidate_back_count),
                cache_dir=paths.processed_dir / "state_cache",
                cache_name="predict_front_back_30_history",
                enable_cache=bool(config.get("backtest.state_cache_enabled", True)),
                workers=int(state_cache_workers),
            )

            for state in issue_states:
                truth_draw = state.truth_draw
                back_prediction_hist = state.back_prediction
                front_prediction_hist = state.front_prediction
                score_histories = histories_by_rule[str(truth_draw.prize_rule_mode)] if bool(adaptive_ranking_cfg["same_rule_only"]) else histories_all
                _, _ = choose_recent_variant(
                    score_histories,
                    fallback_name=str(adaptive_ranking_cfg["fallback_name"]),
                    lookback=int(adaptive_ranking_cfg["lookback"]),
                    min_history=int(adaptive_ranking_cfg["min_history"]),
                )

                for variant in adaptive_ranking_cfg["variants"]:
                    variant_tickets = build_ranked_full_tickets(
                        front_prediction_hist,
                        back_prediction_hist,
                        ticket_count=int(args.ticket_count),
                        strategy=str(variant.get("strategy", "same_rank")),
                        candidate_front_count=int(variant.get("candidate_front_count", args.ticket_count)),
                        candidate_back_count=int(variant.get("candidate_back_count", args.ticket_count)),
                        score_back_weight=float(variant.get("score_back_weight", 3.0)),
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
                        back_weight=3.0,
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
    else:
        candidate_front_count = int(selected_variant_cfg["candidate_front_count"])
        candidate_back_count = int(selected_variant_cfg["candidate_back_count"])

    back_history = [draw.back_numbers for draw in draws]
    front_history = [draw.front_numbers for draw in draws if len(draw.front_numbers) == 5]

    back_prediction = predict_pair_dirichlet(
        back_history,
        window=int(runtime_pair_cfg.get("window", 300)),
        decay=float(runtime_pair_cfg.get("decay", 0.01)),
        gamma=float(runtime_pair_cfg.get("gamma", 1.0)),
        topk=int(candidate_back_count),
        recency_layers=runtime_pair_cfg.get("recency_layers"),
    )
    front_prediction = predict_front_dirichlet(
        front_history,
        window=int(runtime_front_cfg.get("window", 300)),
        decay=float(runtime_front_cfg.get("decay", 0.01)),
        alpha=float(runtime_front_cfg.get("alpha", 1.0)),
        gap_beta=float(runtime_front_cfg.get("gap_beta", 0.2)),
        number_pool_size=int(runtime_front_cfg.get("number_pool_size", 8)),
        topk=int(candidate_front_count),
        recency_layers=runtime_front_cfg.get("recency_layers"),
    )
    latest_issue_id = draws[-1].issue_id
    prediction_issue_id = next_issue_id(latest_issue_id)
    current_rule_mode = infer_prize_rule_mode(prediction_issue_id)
    if adaptive_ranking_cfg is not None:
        if window_pool_payload is None:
            next_histories = histories_by_rule[current_rule_mode] if bool(adaptive_ranking_cfg["same_rule_only"]) else histories_all
            selected_variant_name, recent_avgs = choose_recent_variant(
                next_histories,
                fallback_name=str(adaptive_ranking_cfg["fallback_name"]),
                lookback=int(adaptive_ranking_cfg["lookback"]),
                min_history=int(adaptive_ranking_cfg["min_history"]),
            )
            selected_variant_cfg = next(
                dict(item)
                for item in adaptive_ranking_cfg["variants"]
                if str(item["name"]) == selected_variant_name
            )
    tickets = build_ranked_full_tickets(
        front_prediction,
        back_prediction,
        ticket_count=int(args.ticket_count),
        strategy=str(selected_variant_cfg.get("strategy", "same_rank")),
        candidate_front_count=int(selected_variant_cfg.get("candidate_front_count", candidate_front_count)),
        candidate_back_count=int(selected_variant_cfg.get("candidate_back_count", candidate_back_count)),
        score_back_weight=float(selected_variant_cfg.get("score_back_weight", 3.0)),
        rank_penalty=float(selected_variant_cfg.get("rank_penalty", 0.01)),
        front_cap=selected_variant_cfg.get("front_cap"),
        back_cap=selected_variant_cfg.get("back_cap"),
        front_number_penalty=float(selected_variant_cfg.get("front_number_penalty", 0.0)),
        back_number_penalty=float(selected_variant_cfg.get("back_number_penalty", 0.0)),
        grid_front_count=int(selected_variant_cfg.get("grid_front_count", 10)),
        grid_back_count=int(selected_variant_cfg.get("grid_back_count", 3)),
        grid_order=str(selected_variant_cfg.get("grid_order", "front_first")),
        front_rank_map=selected_variant_cfg.get("front_rank_map"),
    )

    payload = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "source_file": str(source_path),
        "source_hash": source_hash,
        "latest_issue_id": latest_issue_id,
        "prediction_issue_id": prediction_issue_id,
        "current_prize_rule_mode": current_rule_mode,
        "ticket_count": int(args.ticket_count),
        "back_model": {
            "name": back_prediction.model_name,
            "top1_pair": list(back_prediction.top1_pair),
            "topk_pairs": [{"pair": list(item.pair), "score": item.score} for item in back_prediction.topk_pairs],
            "params": back_prediction.meta,
        },
        "front_model": {
            "name": front_prediction.model_name,
            "top1_front": list(front_prediction.top1_front),
            "topk_fronts": [{"front": list(item.front), "score": item.score} for item in front_prediction.topk_fronts],
            "top_numbers": [
                {"number": number, "score": score}
                for number, score in sorted(
                    front_prediction.number_scores.items(),
                    key=lambda item: (-float(item[1]), int(item[0])),
                )[:12]
            ],
            "params": front_prediction.meta,
        },
        "ticket_ranking": {
            "strategy": ticket_strategy,
            "resolved_variant_name": selected_variant_name,
            "candidate_front_count": int(selected_variant_cfg.get("candidate_front_count", candidate_front_count)),
            "candidate_back_count": int(selected_variant_cfg.get("candidate_back_count", candidate_back_count)),
            "score_back_weight": float(selected_variant_cfg.get("score_back_weight", 3.0)),
            "rank_penalty": float(selected_variant_cfg.get("rank_penalty", 0.01)),
            "front_cap": selected_variant_cfg.get("front_cap"),
            "back_cap": selected_variant_cfg.get("back_cap"),
            "front_number_penalty": float(selected_variant_cfg.get("front_number_penalty", 0.0)),
            "back_number_penalty": float(selected_variant_cfg.get("back_number_penalty", 0.0)),
            "grid_front_count": int(selected_variant_cfg.get("grid_front_count", 10)),
            "grid_back_count": int(selected_variant_cfg.get("grid_back_count", 3)),
            "grid_order": str(selected_variant_cfg.get("grid_order", "front_first")),
        },
        "tickets30": [
            {
                "rank": index + 1,
                "front": list(ticket.front_numbers),
                "back": list(ticket.back_numbers),
                "front_rank": ticket.front_rank,
                "back_rank": ticket.back_rank,
            }
            for index, ticket in enumerate(tickets)
        ],
    }
    if adaptive_ranking_cfg is not None:
        payload["adaptive_ranking"] = {
            "variant_names": list(adaptive_ranking_cfg["variant_names"]),
            "fallback_name": str(adaptive_ranking_cfg["fallback_name"]),
            "lookback": int(adaptive_ranking_cfg["lookback"]),
            "min_history": int(adaptive_ranking_cfg["min_history"]),
            "priority_bonus": float(adaptive_ranking_cfg["priority_bonus"]),
            "same_rule_only": bool(adaptive_ranking_cfg["same_rule_only"]),
            "recent_avgs": recent_avgs,
        }
    if window_pool_payload is not None:
        payload["window_pool"] = window_pool_payload

    output_path = paths.reports_dir / "predictions" / f"predict_{prediction_issue_id}_front_back_30.json"
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
