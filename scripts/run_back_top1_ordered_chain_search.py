from __future__ import annotations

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
    _simulate_random_totals,
    _summarize_finance,
)
from src.dlt_back.clean import attach_rule_versions, normalize_back_draw_rows
from src.dlt_back.io import file_sha256, load_clean_rows, resolve_source_file
from src.dlt_back.metrics import back_hit_count
from src.dlt_back.models import predict_front_dirichlet, predict_pair_ordered_chain
from src.dlt_back.types import FullTicket
from src.utils import AppConfig, PathManager, setup_logging


def make_layers(short_window: int, main_window: int, mid_window: int = 300) -> list[dict[str, float]]:
    return [
        {"window": float(short_window), "weight": 1.8},
        {"window": float(main_window), "weight": 1.0},
        {"window": float(mid_window), "weight": 0.3},
    ]


def selection_key(row: dict[str, object]) -> tuple[float, ...]:
    recent100 = dict(row["recent100"])
    recent30 = dict(row["recent30"])
    recent10 = dict(row["recent10"])
    return (
        float(row["total_back_full_hit_count"]),
        float(recent100["back_full"]),
        float(recent30["back_full"]),
        float(recent10["back_full"]),
        float(row["total_back_atomic_hit_count"]),
        float(recent100["back_atomic"]),
        float(row.get("total_profit", 0.0)),
    )


def recent_back_summary(rows: list[dict[str, object]], recent_n: int) -> dict[str, float]:
    part = rows[-recent_n:] if recent_n > 0 else rows
    return {
        "back_atomic": float(sum(float(row["back_atomic"]) for row in part)),
        "back_full": float(sum(float(row["back_full"]) for row in part)),
    }


def evaluate_back_only_case(
    draws,
    *,
    min_train_draws: int,
    params: dict[str, object],
) -> dict[str, object]:
    history_draws = []
    rows: list[dict[str, object]] = []
    total_back_atomic = 0.0
    total_back_full = 0.0

    for index, truth_draw in enumerate(draws):
        if index >= int(min_train_draws):
            prediction = predict_pair_ordered_chain(
                history_draws,
                window=int(params["main_window"]),
                decay=float(params["decay"]),
                gamma=float(params["gamma"]),
                first_alpha=float(params["first_alpha"]),
                second_alpha=float(params["second_alpha"]),
                transition_alpha=float(params["transition_alpha"]),
                conditional_blend=float(params["conditional_blend"]),
                ordered_blend=float(params["ordered_blend"]),
                min_ordered_support=int(params["min_ordered_support"]),
                topk=1,
                recency_layers=list(params["recency_layers"]),
            )
            back_atomic = float(back_hit_count(truth_draw.back_numbers, prediction.top1_pair))
            back_full = 1.0 if tuple(sorted(truth_draw.back_numbers)) == tuple(sorted(prediction.top1_pair)) else 0.0
            total_back_atomic += back_atomic
            total_back_full += back_full
            rows.append(
                {
                    "issue_id": truth_draw.issue_id,
                    "draw_date": truth_draw.draw_date,
                    "truth_back": list(truth_draw.back_numbers),
                    "truth_back_order": list(truth_draw.back_order),
                    "pred_back": list(prediction.top1_pair),
                    "back_atomic": back_atomic,
                    "back_full": back_full,
                    "effective_ordered_blend": float(prediction.meta["effective_ordered_blend"]),
                    "ordered_history_count": int(prediction.meta["ordered_history_count"]),
                }
            )
        history_draws.append(truth_draw)

    return {
        "rows": rows,
        "summary": {
            "total_back_atomic_hit_count": float(total_back_atomic),
            "total_back_full_hit_count": float(total_back_full),
            "avg_back_atomic_hits_per_issue": float(total_back_atomic / max(1, len(rows))),
            "back_full_cover_rate": float(total_back_full / max(1, len(rows))),
        },
    }


def evaluate_best_case_full(
    draws,
    *,
    min_train_draws: int,
    front_cfg: dict[str, object],
    params: dict[str, object],
) -> dict[str, object]:
    totals = {name: 0.0 for name in METRIC_NAMES}
    issue_rows: list[dict[str, object]] = []
    payout_fallback_cache: dict[str, dict[str, float]] = {}
    history_draws = []
    history_front = []

    for index, truth_draw in enumerate(draws):
        if len(truth_draw.front_numbers) == 5 and index >= int(min_train_draws):
            back_prediction = predict_pair_ordered_chain(
                history_draws,
                window=int(params["main_window"]),
                decay=float(params["decay"]),
                gamma=float(params["gamma"]),
                first_alpha=float(params["first_alpha"]),
                second_alpha=float(params["second_alpha"]),
                transition_alpha=float(params["transition_alpha"]),
                conditional_blend=float(params["conditional_blend"]),
                ordered_blend=float(params["ordered_blend"]),
                min_ordered_support=int(params["min_ordered_support"]),
                topk=1,
                recency_layers=list(params["recency_layers"]),
            )
            front_prediction = predict_front_dirichlet(
                history_front,
                window=int(front_cfg.get("window", 300)),
                decay=float(front_cfg.get("decay", 0.01)),
                alpha=float(front_cfg.get("alpha", 1.0)),
                gap_beta=float(front_cfg.get("gap_beta", 0.2)),
                number_pool_size=int(front_cfg.get("number_pool_size", 8)),
                topk=1,
                recency_layers=front_cfg.get("recency_layers"),
            )
            ticket = FullTicket(
                front_numbers=front_prediction.top1_front,
                back_numbers=back_prediction.top1_pair,
                front_rank=1,
                back_rank=1,
            )
            issue_result = _evaluate_ticket_block(
                truth_draw,
                [ticket],
                back_weight=3.0,
                payout_fallback_cache=payout_fallback_cache,
                include_details=True,
            )
            for name in METRIC_NAMES:
                totals[name] += float(issue_result[name])
            issue_rows.append(
                {
                    "issue_id": truth_draw.issue_id,
                    "draw_date": truth_draw.draw_date,
                    "truth_front": list(truth_draw.front_numbers),
                    "truth_back": list(truth_draw.back_numbers),
                    "truth_back_order": list(truth_draw.back_order),
                    "ticket_front": list(ticket.front_numbers),
                    "ticket_back": list(ticket.back_numbers),
                    "model_name": back_prediction.model_name,
                    "model_params": dict(back_prediction.meta),
                    **issue_result,
                }
            )

        history_draws.append(truth_draw)
        if len(truth_draw.front_numbers) == 5:
            history_front.append(truth_draw.front_numbers)

    strategy_summary = {name: round(float(totals[name]), 6) for name in METRIC_NAMES}
    strategy_summary["avg_front_hits_per_issue"] = round(float(totals["total_front_hit_count"]) / max(1, len(issue_rows)), 6)
    strategy_summary["avg_back_atomic_hits_per_issue"] = round(
        float(totals["total_back_atomic_hit_count"]) / max(1, len(issue_rows)),
        6,
    )
    strategy_summary["back_full_cover_rate"] = round(
        float(totals["issues_with_back_full_cover"]) / max(1, len(issue_rows)),
        6,
    )
    return {
        "issue_rows": issue_rows,
        "strategy_summary": strategy_summary,
        "finance_summary": _summarize_finance(issue_rows),
    }


def main() -> None:
    config = AppConfig(ROOT_DIR)
    paths = PathManager(config)
    paths.ensure_dirs()
    setup_logging(paths.logs_dir, level=str(config.get("app.log_level", "INFO")))

    source_path = resolve_source_file(
        ROOT_DIR,
        source_file=None,
        pattern=str(config.get("backtest.source_pattern", "data/raw/dlt_clean_*.json")),
    )
    source_hash = file_sha256(source_path)
    rows = load_clean_rows(source_path)
    draws = normalize_back_draw_rows(rows, source_path, source_hash)
    draws = attach_rule_versions(draws, config.get("backtest.rule_versions", []))

    min_train_draws = int(config.get("backtest.min_train_draws", 300))
    front_cfg = dict(config.get("backtest.front", {}))

    cases: list[dict[str, object]] = []
    for short_window in (20, 30, 50):
        for main_window in (80, 100, 150):
            for ordered_blend in (0.45, 0.7):
                for conditional_blend in (0.6, 0.85):
                    for min_ordered_support in (30, 60):
                        cases.append(
                            {
                                "short_window": int(short_window),
                                "main_window": int(main_window),
                                "mid_window": 300,
                                "decay": 0.01,
                                "gamma": 1.0,
                                "first_alpha": 1.0,
                                "second_alpha": 1.0,
                                "transition_alpha": 0.25,
                                "conditional_blend": float(conditional_blend),
                                "ordered_blend": float(ordered_blend),
                                "min_ordered_support": int(min_ordered_support),
                                "recency_layers": make_layers(int(short_window), int(main_window), 300),
                            }
                        )

    case_rows: list[dict[str, object]] = []
    best_payload: dict[str, object] | None = None
    best_back_rows: list[dict[str, object]] = []

    for params in cases:
        result = evaluate_back_only_case(
            draws,
            min_train_draws=min_train_draws,
            params=params,
        )
        row = {
            "params": dict(params),
            "total_back_atomic_hit_count": float(result["summary"]["total_back_atomic_hit_count"]),
            "total_back_full_hit_count": float(result["summary"]["total_back_full_hit_count"]),
            "avg_back_atomic_hits_per_issue": float(result["summary"]["avg_back_atomic_hits_per_issue"]),
            "back_full_cover_rate": float(result["summary"]["back_full_cover_rate"]),
            "recent10": recent_back_summary(result["rows"], 10),
            "recent30": recent_back_summary(result["rows"], 30),
            "recent100": recent_back_summary(result["rows"], 100),
        }
        case_rows.append(row)
        if best_payload is None or selection_key(row) > selection_key(best_payload):
            best_payload = row
            best_back_rows = result["rows"]

    assert best_payload is not None

    full_result = evaluate_best_case_full(
        draws,
        min_train_draws=min_train_draws,
        front_cfg=front_cfg,
        params=best_payload["params"],
    )
    best_payload = dict(best_payload)
    best_payload["total_front_hit_count"] = float(full_result["strategy_summary"]["total_front_hit_count"])
    best_payload["total_profit"] = float(full_result["finance_summary"]["total_profit"])
    best_payload["roi"] = float(full_result["finance_summary"]["roi"])

    random_totals = _simulate_random_totals(
        issue_count=len(best_back_rows),
        pool_size=1,
        simulations=3000,
        seed=int(config.get("backtest.random_seed", 42)),
        issue_sample_count=4096,
        back_weight=3.0,
    )
    best_payload["random_compare"] = {
        "total_back_atomic_hit_count": {
            "strategy": float(best_payload["total_back_atomic_hit_count"]),
            "random_mean": _distribution_summary(random_totals["total_back_atomic_hit_count"])["mean"],
            "p_value_random_ge_strategy": _p_value_random_ge(
                random_totals["total_back_atomic_hit_count"],
                float(best_payload["total_back_atomic_hit_count"]),
            ),
        },
        "total_back_full_hit_count": {
            "strategy": float(best_payload["total_back_full_hit_count"]),
            "random_mean": _distribution_summary(random_totals["total_back_full_hit_count"])["mean"],
            "p_value_random_ge_strategy": _p_value_random_ge(
                random_totals["total_back_full_hit_count"],
                float(best_payload["total_back_full_hit_count"]),
            ),
        },
    }

    history_draws = list(draws)
    history_front = [draw.front_numbers for draw in draws if len(draw.front_numbers) == 5]
    next_back_prediction = predict_pair_ordered_chain(
        history_draws,
        window=int(best_payload["params"]["main_window"]),
        decay=float(best_payload["params"]["decay"]),
        gamma=float(best_payload["params"]["gamma"]),
        first_alpha=float(best_payload["params"]["first_alpha"]),
        second_alpha=float(best_payload["params"]["second_alpha"]),
        transition_alpha=float(best_payload["params"]["transition_alpha"]),
        conditional_blend=float(best_payload["params"]["conditional_blend"]),
        ordered_blend=float(best_payload["params"]["ordered_blend"]),
        min_ordered_support=int(best_payload["params"]["min_ordered_support"]),
        topk=1,
        recency_layers=list(best_payload["params"]["recency_layers"]),
    )
    next_front_prediction = predict_front_dirichlet(
        history_front,
        window=int(front_cfg.get("window", 300)),
        decay=float(front_cfg.get("decay", 0.01)),
        alpha=float(front_cfg.get("alpha", 1.0)),
        gap_beta=float(front_cfg.get("gap_beta", 0.2)),
        number_pool_size=int(front_cfg.get("number_pool_size", 8)),
        topk=1,
        recency_layers=front_cfg.get("recency_layers"),
    )
    latest_issue_id = draws[-1].issue_id
    prediction_issue_id = str(int(latest_issue_id) + 1).zfill(len(latest_issue_id))

    payload = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "source_file": str(source_path),
        "source_hash": source_hash,
        "issue_count": len(best_back_rows),
        "search_goal": "back_top1_ordered_chain",
        "case_count": len(case_rows),
        "best_case": best_payload,
        "case_table": sorted(case_rows, key=selection_key, reverse=True),
        "prediction_issue_id": prediction_issue_id,
        "prediction_ticket1": {
            "front": list(next_front_prediction.top1_front),
            "back": list(next_back_prediction.top1_pair),
        },
    }

    report_root = paths.reports_dir / "back_top1_ordered_chain_search"
    report_root.mkdir(parents=True, exist_ok=True)
    run_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_path = report_root / f"back_top1_ordered_chain_search_{run_stamp}.json"
    latest_path = report_root / "back_top1_ordered_chain_search_latest.json"
    rows_path = report_root / "back_top1_ordered_chain_best_rows_latest.jsonl"
    run_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    latest_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    with rows_path.open("w", encoding="utf-8") as handle:
        for row in full_result["issue_rows"]:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    prediction_path = paths.reports_dir / "predictions" / f"predict_{prediction_issue_id}_back_top1_ordered_chain_best.json"
    prediction_path.write_text(
        json.dumps(
            {
                "created_at": payload["created_at"],
                "prediction_issue_id": prediction_issue_id,
                "best_case_params": best_payload["params"],
                "ticket1": payload["prediction_ticket1"],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
