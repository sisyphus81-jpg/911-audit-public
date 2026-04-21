from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.run_front_back_pool30_compare import METRIC_NAMES, _evaluate_ticket_block
from src.dlt_back.backtest.issue_state_cache import build_front_back_issue_states, resolve_state_workers
from src.dlt_back.clean import attach_rule_versions, normalize_back_draw_rows
from src.dlt_back.io import file_sha256, load_clean_rows, resolve_source_file
from src.dlt_back.metrics import infer_prize_rule_mode
from src.dlt_back.models import predict_front_dirichlet, predict_pair_dirichlet
from src.dlt_back.generate.exhaustive_single import build_exhaustive_single_ticket, build_front_valid_mask
from src.dlt_back.single_ticket import evaluate_single_case_pool, evaluate_single_case_rows
from src.dlt_back.window_pool import resolve_window_pool_config
from src.utils import AppConfig, PathManager, setup_logging


def next_issue_id(current_issue_id: str) -> str:
    return str(int(current_issue_id) + 1).zfill(len(current_issue_id))


def main() -> None:
    parser = argparse.ArgumentParser(description="生成下一期前后区单注预测")
    parser.add_argument("--source-file", default=None)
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
            cache_name=f"predict_front_back_single_{case_name}",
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
        case_results_by_name[case_name] = case_result
        case_table.append(
            {
                "case_name": case_name,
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

    selected_case_name = str(pool_result["next_prediction"]["chosen_case"])
    selected_case_cfg = next(
        dict(item)
        for item in window_pool_cfg["cases"]
        if str(item["name"]) == selected_case_name
    )

    back_history = [draw.back_numbers for draw in draws]
    front_history = [draw.front_numbers for draw in draws if len(draw.front_numbers) == 5]
    exclude_history_fronts_in_prediction = bool(single_space_cfg.get("exclude_history_fronts_in_prediction", True))
    back_prediction = predict_pair_dirichlet(
        back_history,
        window=int(selected_case_cfg["pair_cfg"].get("window", 300)),
        decay=float(selected_case_cfg["pair_cfg"].get("decay", 0.01)),
        gamma=float(selected_case_cfg["pair_cfg"].get("gamma", 1.0)),
        topk=1,
        recency_layers=selected_case_cfg["pair_cfg"].get("recency_layers"),
    )
    front_prediction = predict_front_dirichlet(
        front_history,
        window=int(selected_case_cfg["front_cfg"].get("window", 300)),
        decay=float(selected_case_cfg["front_cfg"].get("decay", 0.01)),
        alpha=float(selected_case_cfg["front_cfg"].get("alpha", 1.0)),
        gap_beta=float(selected_case_cfg["front_cfg"].get("gap_beta", 0.2)),
        number_pool_size=int(selected_case_cfg["front_cfg"].get("number_pool_size", 8)),
        topk=1,
        recency_layers=selected_case_cfg["front_cfg"].get("recency_layers"),
        include_history_fronts=exclude_history_fronts_in_prediction,
    )
    if bool(single_space_cfg.get("enabled", False)):
        ticket, ticket_selection_meta = build_exhaustive_single_ticket(
            front_prediction,
            back_prediction,
            history_fronts=front_history,
            front_valid_mask=build_front_valid_mask(
                front_history,
                include_history_fronts=exclude_history_fronts_in_prediction,
            ),
            back_weight=float(args.back_weight),
            require_combined_tail_digit_run=bool(single_space_cfg.get("require_combined_tail_digit_run", False)),
            include_history_fronts=exclude_history_fronts_in_prediction,
        )
    else:
        from src.dlt_back.generate import build_ranked_full_tickets

        ticket = build_ranked_full_tickets(
            front_prediction,
            back_prediction,
            ticket_count=1,
            strategy="same_rank",
            candidate_front_count=1,
            candidate_back_count=1,
        )[0]
        ticket_selection_meta = {"mode": "same_rank_top1"}

    latest_issue_id = draws[-1].issue_id
    prediction_issue_id = next_issue_id(latest_issue_id)
    payload = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "source_file": str(source_path),
        "source_hash": source_hash,
        "latest_issue_id": latest_issue_id,
        "prediction_issue_id": prediction_issue_id,
        "current_prize_rule_mode": infer_prize_rule_mode(prediction_issue_id),
        "ticket_count": 1,
        "chosen_case": selected_case_name,
        "ticket_selection": {
            "mode": "full_space" if bool(single_space_cfg.get("enabled", False)) else "same_rank_top1",
            "config": dict(single_space_cfg),
            "meta": dict(ticket_selection_meta),
        },
        "window_pool": {
            "enabled": True,
            "score_mode": str(args.score_mode),
            "case_names": list(window_pool_cfg["case_names"]),
            "fallback_name": str(window_pool_cfg["fallback_name"]),
            "lookback": int(window_pool_cfg["lookback"]),
            "min_history": int(window_pool_cfg["min_history"]),
            "priority_bonus": float(window_pool_cfg["priority_bonus"]),
            "same_rule_only": bool(window_pool_cfg["same_rule_only"]),
            "recent_avgs": dict(pool_result["next_prediction"]["recent_avgs"]),
            "chosen_counts": dict(pool_result["chosen_counts"]),
            "tier7_chosen_counts": dict(pool_result["tier7_chosen_counts"]),
            "case_table": case_table,
        },
        "back_model": {
            "name": back_prediction.model_name,
            "top1_pair": list(back_prediction.top1_pair),
            "params": back_prediction.meta,
        },
        "front_model": {
            "name": front_prediction.model_name,
            "top1_front": list(front_prediction.top1_front),
            "params": front_prediction.meta,
        },
        "ticket1": {
            "front": list(ticket.front_numbers),
            "back": list(ticket.back_numbers),
            "front_rank": ticket.front_rank,
            "back_rank": ticket.back_rank,
        },
    }

    output_path = paths.reports_dir / "predictions" / f"predict_{prediction_issue_id}_front_back_single.json"
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
