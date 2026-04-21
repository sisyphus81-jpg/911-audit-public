from __future__ import annotations

import argparse
import json
import sys
from datetime import date, datetime
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.run_front_back_pool30_compare import METRIC_NAMES, _evaluate_ticket_block, _summarize_finance  # noqa: E402
from src.dlt_back.clean import attach_rule_versions, normalize_back_draw_rows  # noqa: E402
from src.dlt_back.generate.exhaustive_single import build_exhaustive_single_ticket, build_front_valid_mask, front_lex_rank  # noqa: E402
from src.dlt_back.generate.front_pool import front_scores_from_number_weights, normalize_front_number_scores, topk_front_scores  # noqa: E402
from src.dlt_back.generate.hard_exclusions import build_back_hard_exclusions, build_front_hard_exclusions, serialize_fronts, serialize_pairs  # noqa: E402
from src.dlt_back.generate.topk_pairs import ALL_BACK_PAIRS, marginal_number_scores_from_pair_scores, normalize_pair_scores, topk_pair_scores  # noqa: E402
from src.dlt_back.io import file_sha256, load_clean_rows, resolve_source_file  # noqa: E402
from src.dlt_back.models.front_dirichlet import predict_front_dirichlet  # noqa: E402
from src.dlt_back.models.pair_dirichlet import predict_pair_dirichlet  # noqa: E402
from src.dlt_back.types import BackDraw, FrontPrediction, ModelPrediction  # noqa: E402
from src.utils import AppConfig, PathManager, setup_logging  # noqa: E402


TIME_WINDOW_DAY_MAP = {
    "week": 7,
    "half_year": 183,
    "year": 365,
}

TIME_WINDOW_WEIGHT_MAP = {
    "week": 1.8,
    "half_year": 1.0,
    "year": 0.35,
}

DRAW_WINDOW_COUNT_MAP = {
    "draw30": 30,
    "draw100": 100,
}

DRAW_WINDOW_WEIGHT_MAP = {
    "draw30": 1.6,
    "draw100": 1.0,
}


def _case_catalog() -> list[dict[str, object]]:
    return [
        {"name": "base_no_month", "time_keys": ["week", "half_year", "year"], "draw_keys": []},
        {"name": "base_plus_draw30", "time_keys": ["week", "half_year", "year"], "draw_keys": ["draw30"]},
        {"name": "base_plus_draw100", "time_keys": ["week", "half_year", "year"], "draw_keys": ["draw100"]},
        {"name": "base_plus_draw30_draw100", "time_keys": ["week", "half_year", "year"], "draw_keys": ["draw30", "draw100"]},
    ]


def _draw_date(value: str) -> date:
    return date.fromisoformat(str(value))


def _history_indices_within_days(draw_dates: list[date], current_index: int, window_days: int) -> list[int]:
    current_date = draw_dates[current_index]
    matched: list[int] = []
    for prior_index in range(current_index):
        delta_days = (current_date - draw_dates[prior_index]).days
        if delta_days <= 0:
            continue
        if delta_days <= int(window_days):
            matched.append(prior_index)
    return matched


def _history_indices_within_draws(current_index: int, draw_count: int) -> list[int]:
    start = max(0, int(current_index) - int(draw_count))
    return list(range(start, int(current_index)))


def _build_combined_predictions(
    *,
    draws: list[BackDraw],
    draw_dates: list[date],
    current_index: int,
    time_keys: list[str],
    draw_keys: list[str],
    pair_cfg: dict[str, object],
    front_cfg: dict[str, object],
    full_history_pairs: list[tuple[int, int]],
    full_history_fronts: list[tuple[int, int, int, int, int]],
) -> tuple[ModelPrediction, FrontPrediction]:
    pair_weighted_scores = {pair: 0.0 for pair in ALL_BACK_PAIRS}
    front_weighted_scores = {number: 0.0 for number in range(1, 36)}

    for key in time_keys:
        indices = _history_indices_within_days(draw_dates, current_index, TIME_WINDOW_DAY_MAP[key])
        history_pairs = [draws[index].back_numbers for index in indices]
        history_fronts = [draws[index].front_numbers for index in indices if len(draws[index].front_numbers) == 5]
        pair_prediction = predict_pair_dirichlet(
            history_pairs,
            window=max(1, len(history_pairs)),
            decay=float(pair_cfg.get("decay", 0.01)),
            gamma=float(pair_cfg.get("gamma", 1.0)),
            topk=len(ALL_BACK_PAIRS),
            recency_layers=None,
        )
        front_prediction = predict_front_dirichlet(
            history_fronts,
            window=max(1, len(history_fronts)),
            decay=float(front_cfg.get("decay", 0.01)),
            alpha=float(front_cfg.get("alpha", 1.0)),
            gap_beta=0.0,
            number_pool_size=int(front_cfg.get("number_pool_size", 8)),
            topk=1,
            recency_layers=None,
        )
        weight = float(TIME_WINDOW_WEIGHT_MAP[key])
        for pair in ALL_BACK_PAIRS:
            pair_weighted_scores[pair] += weight * float(pair_prediction.pair_scores.get(pair, 0.0))
        for number in range(1, 36):
            front_weighted_scores[number] += weight * float(front_prediction.number_scores.get(number, 0.0))

    for key in draw_keys:
        indices = _history_indices_within_draws(current_index, DRAW_WINDOW_COUNT_MAP[key])
        history_pairs = [draws[index].back_numbers for index in indices]
        history_fronts = [draws[index].front_numbers for index in indices if len(draws[index].front_numbers) == 5]
        pair_prediction = predict_pair_dirichlet(
            history_pairs,
            window=max(1, len(history_pairs)),
            decay=float(pair_cfg.get("decay", 0.01)),
            gamma=float(pair_cfg.get("gamma", 1.0)),
            topk=len(ALL_BACK_PAIRS),
            recency_layers=None,
        )
        front_prediction = predict_front_dirichlet(
            history_fronts,
            window=max(1, len(history_fronts)),
            decay=float(front_cfg.get("decay", 0.01)),
            alpha=float(front_cfg.get("alpha", 1.0)),
            gap_beta=0.0,
            number_pool_size=int(front_cfg.get("number_pool_size", 8)),
            topk=1,
            recency_layers=None,
        )
        weight = float(DRAW_WINDOW_WEIGHT_MAP[key])
        for pair in ALL_BACK_PAIRS:
            pair_weighted_scores[pair] += weight * float(pair_prediction.pair_scores.get(pair, 0.0))
        for number in range(1, 36):
            front_weighted_scores[number] += weight * float(front_prediction.number_scores.get(number, 0.0))

    excluded_pairs = build_back_hard_exclusions(full_history_pairs)
    pair_scores = normalize_pair_scores(pair_weighted_scores, excluded_pairs=excluded_pairs)
    ranked_pairs = topk_pair_scores(pair_scores, 1, excluded_pairs=excluded_pairs)
    back_prediction = ModelPrediction(
        model_name="time_draw_hybrid_pair_dirichlet",
        top1_pair=ranked_pairs[0].pair,
        topk_pairs=ranked_pairs,
        number_scores=marginal_number_scores_from_pair_scores(pair_scores),
        pair_scores=pair_scores,
        meta={
            "time_window_keys": list(time_keys),
            "time_window_days": {key: int(TIME_WINDOW_DAY_MAP[key]) for key in time_keys},
            "time_window_weights": {key: float(TIME_WINDOW_WEIGHT_MAP[key]) for key in time_keys},
            "draw_window_keys": list(draw_keys),
            "draw_window_counts": {key: int(DRAW_WINDOW_COUNT_MAP[key]) for key in draw_keys},
            "draw_window_weights": {key: float(DRAW_WINDOW_WEIGHT_MAP[key]) for key in draw_keys},
            "hard_excluded_pairs": serialize_pairs(excluded_pairs),
        },
    )

    number_scores = normalize_front_number_scores(front_weighted_scores)
    excluded_fronts = build_front_hard_exclusions(
        full_history_fronts,
        include_history_fronts=False,
    )
    front_scores = front_scores_from_number_weights(
        number_scores,
        topk=1,
        number_pool_size=int(front_cfg.get("number_pool_size", 8)),
        excluded_fronts=excluded_fronts,
    )
    ranked_fronts = topk_front_scores(front_scores, 1, excluded_fronts=excluded_fronts)
    front_prediction = FrontPrediction(
        model_name="time_draw_hybrid_front_dirichlet",
        top1_front=ranked_fronts[0].front,
        topk_fronts=ranked_fronts,
        number_scores=number_scores,
        front_scores=front_scores,
        meta={
            "time_window_keys": list(time_keys),
            "time_window_days": {key: int(TIME_WINDOW_DAY_MAP[key]) for key in time_keys},
            "time_window_weights": {key: float(TIME_WINDOW_WEIGHT_MAP[key]) for key in time_keys},
            "draw_window_keys": list(draw_keys),
            "draw_window_counts": {key: int(DRAW_WINDOW_COUNT_MAP[key]) for key in draw_keys},
            "draw_window_weights": {key: float(DRAW_WINDOW_WEIGHT_MAP[key]) for key in draw_keys},
            "gap_beta": 0.0,
            "gap_bonus_disabled": True,
            "hard_excluded_fronts_count": len(excluded_fronts),
            "hard_excluded_fronts_preview": serialize_fronts(excluded_fronts, limit=12),
        },
    )
    return back_prediction, front_prediction


def _run_case(
    *,
    draws: list[BackDraw],
    draw_dates: list[date],
    time_keys: list[str],
    draw_keys: list[str],
    pair_cfg: dict[str, object],
    front_cfg: dict[str, object],
    single_space_cfg: dict[str, object],
    period_start: date,
    period_end: date,
    back_weight: float,
) -> dict[str, object]:
    issue_rows: list[dict[str, object]] = []
    totals = {name: 0.0 for name in METRIC_NAMES}
    payout_fallback_cache: dict[str, dict[str, float]] = {}

    full_history_fronts = [draw.front_numbers for draw, draw_date in zip(draws, draw_dates) if draw_date < period_start and len(draw.front_numbers) == 5]
    full_history_pairs = [draw.back_numbers for draw, draw_date in zip(draws, draw_dates) if draw_date < period_start]
    exclude_history_fronts = bool(single_space_cfg.get("exclude_history_fronts_in_backtest", False))
    front_valid_mask = build_front_valid_mask(
        full_history_fronts,
        include_history_fronts=exclude_history_fronts,
    )

    for index, (truth_draw, truth_date) in enumerate(zip(draws, draw_dates)):
        if truth_date < period_start or truth_date > period_end:
            if truth_date < period_start:
                continue
            break

        back_prediction, front_prediction = _build_combined_predictions(
            draws=draws,
            draw_dates=draw_dates,
            current_index=index,
            time_keys=list(time_keys),
            draw_keys=list(draw_keys),
            pair_cfg=pair_cfg,
            front_cfg=front_cfg,
            full_history_pairs=full_history_pairs,
            full_history_fronts=full_history_fronts,
        )
        ticket, ticket_meta = build_exhaustive_single_ticket(
            front_prediction,
            back_prediction,
            history_fronts=full_history_fronts,
            front_valid_mask=front_valid_mask,
            back_weight=float(back_weight),
            require_combined_tail_digit_run=bool(single_space_cfg.get("require_combined_tail_digit_run", False)),
            include_history_fronts=exclude_history_fronts,
        )
        issue_result = _evaluate_ticket_block(
            truth_draw,
            [ticket],
            back_weight=float(back_weight),
            payout_fallback_cache=payout_fallback_cache,
            include_details=True,
        )
        for metric_name in METRIC_NAMES:
            totals[metric_name] += float(issue_result[metric_name])
        issue_rows.append(
            {
                "issue_id": truth_draw.issue_id,
                "draw_date": truth_draw.draw_date,
                "prize_rule_mode": truth_draw.prize_rule_mode,
                "truth_front": list(truth_draw.front_numbers),
                "truth_back": list(truth_draw.back_numbers),
                "front_top1": list(front_prediction.top1_front),
                "back_top1": list(back_prediction.top1_pair),
                "ticket_front": list(ticket.front_numbers),
                "ticket_back": list(ticket.back_numbers),
                "ticket_selection_mode": "full_space",
                "ticket_selection_meta": dict(ticket_meta),
                "time_window_keys": list(time_keys),
                "draw_window_keys": list(draw_keys),
                **issue_result,
            }
        )

        full_history_pairs.append(truth_draw.back_numbers)
        if len(truth_draw.front_numbers) == 5:
            normalized_front = tuple(truth_draw.front_numbers)
            full_history_fronts.append(normalized_front)
            if exclude_history_fronts:
                front_valid_mask[front_lex_rank(normalized_front)] = False

    finance_summary = _summarize_finance(issue_rows)
    strategy_summary = {name: round(float(totals[name]), 6) for name in METRIC_NAMES}
    strategy_summary["avg_front_hits_per_issue"] = round(float(totals["total_front_hit_count"]) / max(1, len(issue_rows)), 6)
    strategy_summary["avg_back_atomic_hits_per_issue"] = round(float(totals["total_back_atomic_hit_count"]) / max(1, len(issue_rows)), 6)
    strategy_summary["back_full_cover_rate"] = round(float(totals["issues_with_back_full_cover"]) / max(1, len(issue_rows)), 6)
    return {
        "strategy_summary": strategy_summary,
        "finance_summary": finance_summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="周+半年+一年 与 30期/100期混合消融实验")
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
    draw_dates = [_draw_date(draw.draw_date) for draw in draws]

    pair_cfg = dict(config.get("backtest.pair", {}))
    front_cfg = dict(config.get("backtest.front", {}))
    single_space_cfg = dict(config.get("backtest.single_space", {}))
    period_start = date(2021, 1, 1)
    period_end = date(2025, 12, 31)

    case_summaries: list[dict[str, object]] = []
    for case in _case_catalog():
        case_result = _run_case(
            draws=draws,
            draw_dates=draw_dates,
            time_keys=list(case["time_keys"]),
            draw_keys=list(case["draw_keys"]),
            pair_cfg=pair_cfg,
            front_cfg=front_cfg,
            single_space_cfg=single_space_cfg,
            period_start=period_start,
            period_end=period_end,
            back_weight=float(args.back_weight),
        )
        case_summaries.append(
            {
                "case_name": str(case["name"]),
                "time_window_keys": list(case["time_keys"]),
                "draw_window_keys": list(case["draw_keys"]),
                "time_window_days": {key: int(TIME_WINDOW_DAY_MAP[key]) for key in case["time_keys"]},
                "draw_window_counts": {key: int(DRAW_WINDOW_COUNT_MAP[key]) for key in case["draw_keys"]},
                "time_window_weights": {key: float(TIME_WINDOW_WEIGHT_MAP[key]) for key in case["time_keys"]},
                "draw_window_weights": {key: float(DRAW_WINDOW_WEIGHT_MAP[key]) for key in case["draw_keys"]},
                **case_result["strategy_summary"],
                "total_profit": float(case_result["finance_summary"]["total_profit"]),
                "roi": float(case_result["finance_summary"]["roi"]),
                "winning_ticket_count": int(case_result["finance_summary"]["winning_ticket_count"]),
                "issues_with_any_prize": int(case_result["finance_summary"]["issues_with_any_prize"]),
                "prize_counts_named": dict(case_result["finance_summary"]["prize_counts_named"]),
                "atomic_counts": dict(case_result["finance_summary"]["atomic_counts"]),
                "best_issue": dict(case_result["finance_summary"]["best_issue"]) if case_result["finance_summary"].get("best_issue") else None,
            }
        )

    by_profit = sorted(case_summaries, key=lambda item: float(item["total_profit"]), reverse=True)
    by_priority = sorted(case_summaries, key=lambda item: float(item["total_priority_score"]), reverse=True)
    by_back_full = sorted(case_summaries, key=lambda item: float(item["total_back_full_hit_count"]), reverse=True)

    payload = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "source_file": str(source_path),
        "source_hash": source_hash,
        "period_start": period_start.isoformat(),
        "period_end": period_end.isoformat(),
        "issue_count": len([item for item in draw_dates if period_start <= item <= period_end]),
        "ticket_count": 1,
        "cases": case_summaries,
        "rankings": {
            "by_profit": [str(item["case_name"]) for item in by_profit],
            "by_priority_score": [str(item["case_name"]) for item in by_priority],
            "by_back_full": [str(item["case_name"]) for item in by_back_full],
        },
        "best_cases": {
            "profit": by_profit[0] if by_profit else None,
            "priority_score": by_priority[0] if by_priority else None,
            "back_full": by_back_full[0] if by_back_full else None,
        },
    }

    report_root = paths.reports_dir / "time_draw_hybrid_ablation"
    report_root.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = report_root / f"time_draw_hybrid_ablation_{timestamp}"
    run_dir.mkdir(parents=True, exist_ok=True)

    json_path = run_dir / "time_draw_hybrid_ablation.json"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    latest_json = report_root / "time_draw_hybrid_ablation_latest.json"
    latest_json.write_text(json_path.read_text(encoding="utf-8"), encoding="utf-8")

    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
