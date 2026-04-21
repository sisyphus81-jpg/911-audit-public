from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from datetime import date, datetime
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.run_front_back_pool30_compare import METRIC_NAMES, _evaluate_ticket_block, _summarize_finance  # noqa: E402
from src.dlt_back.clean import attach_rule_versions, normalize_back_draw_rows  # noqa: E402
from src.dlt_back.generate.exhaustive_single import build_exhaustive_single_ticket, build_front_valid_mask, front_lex_rank  # noqa: E402
from src.dlt_back.generate.front_pool import front_scores_from_number_weights, normalize_front_number_scores, topk_front_scores  # noqa: E402
from src.dlt_back.generate.hard_exclusions import build_back_hard_exclusions, build_front_hard_exclusions, serialize_fronts  # noqa: E402
from src.dlt_back.generate.topk_pairs import ALL_BACK_PAIRS, marginal_number_scores_from_pair_scores, normalize_pair_scores, topk_pair_scores  # noqa: E402
from src.dlt_back.io import file_sha256, load_clean_rows, resolve_source_file  # noqa: E402
from src.dlt_back.models.front_dirichlet import predict_front_dirichlet  # noqa: E402
from src.dlt_back.models.pair_dirichlet import predict_pair_dirichlet  # noqa: E402
from src.dlt_back.types import BackDraw, FrontPrediction, ModelPrediction  # noqa: E402
from src.utils import AppConfig, PathManager, setup_logging  # noqa: E402


HIGH_GRADE_ATOMICS = ("5+2", "5+1", "5+0", "4+2", "4+1")
WORKER_CONTEXT: dict[str, object] = {}


def _draw_date(value: str) -> date:
    return date.fromisoformat(str(value))


def _max_prior_draws_in_year(draw_dates: list[date], *, period_start: date, period_end: date) -> int:
    max_count = 0
    left = 0
    for index, current_date in enumerate(draw_dates):
        if current_date < period_start or current_date > period_end:
            continue
        while left < index and (current_date - draw_dates[left]).days > 365:
            left += 1
        prior_count = index - left
        if prior_count > max_count:
            max_count = prior_count
    return max_count


def _high_grade_counts(atomic_counts: dict[str, int]) -> dict[str, int]:
    return {atomic: int(atomic_counts.get(atomic, 0)) for atomic in HIGH_GRADE_ATOMICS}


def _high_grade_total(atomic_counts: dict[str, int]) -> int:
    return int(sum(int(atomic_counts.get(atomic, 0)) for atomic in HIGH_GRADE_ATOMICS))


def _ranking_tuple(summary: dict[str, object]) -> tuple[float, ...]:
    atomic_counts = dict(summary.get("atomic_counts", {}))
    return (
        float(atomic_counts.get("5+2", 0)),
        float(atomic_counts.get("5+1", 0)),
        float(atomic_counts.get("5+0", 0)),
        float(atomic_counts.get("4+2", 0)),
        float(atomic_counts.get("4+1", 0)),
        float(summary.get("total_profit", 0.0)),
        float(summary.get("winning_ticket_count", 0)),
        float(summary.get("issues_with_any_prize", 0)),
        float(summary.get("total_priority_score", 0.0)),
        float(summary.get("total_back_full_hit_count", 0.0)),
        float(summary.get("total_front_hit_count", 0.0)),
    )


def _sort_summaries(items: list[dict[str, object]]) -> list[dict[str, object]]:
    return sorted(items, key=_ranking_tuple, reverse=True)


def _init_worker(
    source_file: str,
    source_hash: str,
    rule_versions: list[dict[str, object]],
    period_start: str,
    period_end: str,
    pair_cfg: dict[str, object],
    front_cfg: dict[str, object],
    single_space_cfg: dict[str, object],
    back_weight: float,
) -> None:
    rows = load_clean_rows(Path(source_file))
    draws = normalize_back_draw_rows(rows, Path(source_file), source_hash)
    draws = attach_rule_versions(draws, rule_versions)
    draw_dates = [_draw_date(draw.draw_date) for draw in draws]
    period_start_date = date.fromisoformat(period_start)
    period_end_date = date.fromisoformat(period_end)
    eval_indices = [
        index
        for index, current_date in enumerate(draw_dates)
        if period_start_date <= current_date <= period_end_date
    ]
    initial_fronts = [
        draw.front_numbers
        for draw, current_date in zip(draws, draw_dates)
        if current_date < period_start_date and len(draw.front_numbers) == 5
    ]
    initial_pairs = [
        draw.back_numbers
        for draw, current_date in zip(draws, draw_dates)
        if current_date < period_start_date
    ]
    WORKER_CONTEXT.clear()
    WORKER_CONTEXT.update(
        {
            "draws": draws,
            "draw_dates": draw_dates,
            "eval_indices": eval_indices,
            "initial_fronts": initial_fronts,
            "initial_pairs": initial_pairs,
            "pair_cfg": dict(pair_cfg),
            "front_cfg": dict(front_cfg),
            "single_space_cfg": dict(single_space_cfg),
            "back_weight": float(back_weight),
        }
    )


def _strategy_summary_from_totals(totals: dict[str, float], issue_count: int) -> dict[str, float]:
    summary = {name: round(float(totals[name]), 6) for name in METRIC_NAMES}
    summary["avg_front_hits_per_issue"] = round(float(totals["total_front_hit_count"]) / max(1, issue_count), 6)
    summary["avg_back_atomic_hits_per_issue"] = round(float(totals["total_back_atomic_hit_count"]) / max(1, issue_count), 6)
    summary["back_full_cover_rate"] = round(float(totals["issues_with_back_full_cover"]) / max(1, issue_count), 6)
    return summary


def _combine_window_predictions(
    *,
    history_fronts: list[tuple[int, int, int, int, int]],
    history_pairs: list[tuple[int, int]],
    window_counts: list[int],
    pair_cfg: dict[str, object],
    front_cfg: dict[str, object],
) -> tuple[FrontPrediction, ModelPrediction]:
    combined_pair_scores = {pair: 0.0 for pair in ALL_BACK_PAIRS}
    combined_front_number_scores = {number: 0.0 for number in range(1, 36)}

    for window_count in window_counts:
        pair_history = history_pairs[-int(window_count) :] if int(window_count) > 0 else []
        front_history = history_fronts[-int(window_count) :] if int(window_count) > 0 else []

        pair_prediction = predict_pair_dirichlet(
            pair_history,
            window=max(1, int(window_count)),
            decay=float(pair_cfg.get("decay", 0.01)),
            gamma=float(pair_cfg.get("gamma", 1.0)),
            topk=len(ALL_BACK_PAIRS),
            recency_layers=None,
        )
        front_prediction = predict_front_dirichlet(
            front_history,
            window=max(1, int(window_count)),
            decay=float(front_cfg.get("decay", 0.01)),
            alpha=float(front_cfg.get("alpha", 1.0)),
            gap_beta=0.0,
            number_pool_size=int(front_cfg.get("number_pool_size", 8)),
            topk=1,
            recency_layers=None,
        )

        for pair in ALL_BACK_PAIRS:
            combined_pair_scores[pair] += float(pair_prediction.pair_scores.get(pair, 0.0))
        for number in range(1, 36):
            combined_front_number_scores[number] += float(front_prediction.number_scores.get(number, 0.0))

    excluded_pairs = build_back_hard_exclusions(history_pairs)
    pair_scores = normalize_pair_scores(
        combined_pair_scores,
        excluded_pairs=excluded_pairs,
    )
    ranked_pairs = topk_pair_scores(pair_scores, 1, excluded_pairs=excluded_pairs)
    back_prediction = ModelPrediction(
        model_name="incremental_window_combo_pair",
        top1_pair=ranked_pairs[0].pair,
        topk_pairs=ranked_pairs,
        number_scores=marginal_number_scores_from_pair_scores(pair_scores),
        pair_scores=pair_scores,
        meta={
            "window_counts": list(window_counts),
            "hard_excluded_pairs": [list(pair) for pair in sorted(excluded_pairs)],
        },
    )

    number_scores = normalize_front_number_scores(combined_front_number_scores)
    excluded_fronts = build_front_hard_exclusions(
        history_fronts,
        include_history_fronts=False,
    )
    front_scores = front_scores_from_number_weights(
        number_scores,
        topk=1,
        number_pool_size=int(front_cfg.get("number_pool_size", 8)),
        excluded_fronts=excluded_fronts,
    )
    ranked_fronts = topk_front_scores(front_scores, 1, excluded_fronts=excluded_fronts)
    front_prediction_final = FrontPrediction(
        model_name="incremental_window_combo_front",
        top1_front=ranked_fronts[0].front,
        topk_fronts=ranked_fronts,
        number_scores=number_scores,
        front_scores=front_scores,
        meta={
            "window_counts": list(window_counts),
            "gap_bonus_disabled": True,
            "hard_excluded_fronts_count": len(excluded_fronts),
            "hard_excluded_fronts_preview": serialize_fronts(excluded_fronts, limit=12),
        },
    )
    return front_prediction_final, back_prediction


def _run_window_case(window_counts: list[int], case_name: str) -> dict[str, object]:
    draws: list[BackDraw] = list(WORKER_CONTEXT["draws"])
    eval_indices: list[int] = list(WORKER_CONTEXT["eval_indices"])
    initial_fronts: list[tuple[int, int, int, int, int]] = list(WORKER_CONTEXT["initial_fronts"])
    initial_pairs: list[tuple[int, int]] = list(WORKER_CONTEXT["initial_pairs"])
    pair_cfg = dict(WORKER_CONTEXT["pair_cfg"])
    front_cfg = dict(WORKER_CONTEXT["front_cfg"])
    single_space_cfg = dict(WORKER_CONTEXT["single_space_cfg"])
    back_weight = float(WORKER_CONTEXT["back_weight"])

    history_fronts = [tuple(front) for front in initial_fronts]
    history_pairs = [tuple(pair) for pair in initial_pairs]
    exclude_history_fronts = bool(single_space_cfg.get("exclude_history_fronts_in_backtest", False))
    front_valid_mask = build_front_valid_mask(
        history_fronts,
        include_history_fronts=exclude_history_fronts,
    )
    payout_fallback_cache: dict[str, dict[str, float]] = {}
    issue_rows: list[dict[str, object]] = []
    totals = {name: 0.0 for name in METRIC_NAMES}
    started_at = time.perf_counter()

    for index in eval_indices:
        truth_draw = draws[index]
        front_prediction, back_prediction = _combine_window_predictions(
            history_fronts=history_fronts,
            history_pairs=history_pairs,
            window_counts=list(window_counts),
            pair_cfg=pair_cfg,
            front_cfg=front_cfg,
        )
        ticket, ticket_meta = build_exhaustive_single_ticket(
            front_prediction,
            back_prediction,
            history_fronts=history_fronts,
            front_valid_mask=front_valid_mask,
            back_weight=back_weight,
            require_combined_tail_digit_run=bool(single_space_cfg.get("require_combined_tail_digit_run", False)),
            include_history_fronts=exclude_history_fronts,
        )
        issue_result = _evaluate_ticket_block(
            truth_draw,
            [ticket],
            back_weight=back_weight,
            payout_fallback_cache=payout_fallback_cache,
            include_details=True,
        )
        for metric_name in METRIC_NAMES:
            totals[metric_name] += float(issue_result[metric_name])
        issue_rows.append(
            {
                "issue_id": truth_draw.issue_id,
                "draw_date": truth_draw.draw_date,
                "ticket_front": list(ticket.front_numbers),
                "ticket_back": list(ticket.back_numbers),
                "ticket_selection_meta": dict(ticket_meta),
                **issue_result,
            }
        )
        history_pairs.append(tuple(truth_draw.back_numbers))
        normalized_front = tuple(truth_draw.front_numbers)
        history_fronts.append(normalized_front)
        if exclude_history_fronts:
            front_valid_mask[front_lex_rank(normalized_front)] = False

    finance_summary = _summarize_finance(issue_rows)
    strategy_summary = _strategy_summary_from_totals(totals, len(issue_rows))
    atomic_counts = dict(finance_summary.get("atomic_counts", {}))
    return {
        "case_name": str(case_name),
        "window_counts": list(window_counts),
        "window_count_label": ",".join(str(item) for item in window_counts),
        "window_count_size": len(window_counts),
        "high_grade_atomic_counts": _high_grade_counts(atomic_counts),
        "high_grade_hit_count": _high_grade_total(atomic_counts),
        "total_profit": float(finance_summary["total_profit"]),
        "roi": float(finance_summary["roi"]),
        "winning_ticket_count": int(finance_summary["winning_ticket_count"]),
        "issues_with_any_prize": int(finance_summary["issues_with_any_prize"]),
        "prize_counts_named": dict(finance_summary["prize_counts_named"]),
        "atomic_counts": atomic_counts,
        "best_issue": dict(finance_summary["best_issue"]) if finance_summary.get("best_issue") else None,
        "runtime_seconds": round(time.perf_counter() - started_at, 3),
        **strategy_summary,
    }


def _run_single_window_task(window_count: int) -> dict[str, object]:
    return _run_window_case([int(window_count)], f"window_{int(window_count)}")


def _run_ablation_task(case_name: str, window_counts: list[int]) -> dict[str, object]:
    return _run_window_case([int(item) for item in window_counts], str(case_name))


def _worker_single_window(window_count: int) -> dict[str, object]:
    return _run_single_window_task(int(window_count))


def _worker_ablation(case_name: str, window_counts: list[int]) -> dict[str, object]:
    return _run_ablation_task(str(case_name), list(window_counts))


def _execute_tasks(
    *,
    task_items: list[object],
    task_runner,
    max_workers: int,
    init_args: tuple[object, ...],
) -> tuple[list[dict[str, object]], str]:
    safe_workers = max(1, int(max_workers))
    try:
        with ProcessPoolExecutor(
            max_workers=safe_workers,
            initializer=_init_worker,
            initargs=init_args,
        ) as executor:
            future_map = {executor.submit(task_runner, item): item for item in task_items}
            results: list[dict[str, object]] = []
            for future in as_completed(future_map):
                results.append(future.result())
            return results, "process"
    except Exception as exc:
        if "WinError 5" not in str(exc) and "拒绝访问" not in str(exc):
            raise

    _init_worker(*init_args)
    if safe_workers <= 1:
        return [task_runner(item) for item in task_items], "serial"

    thread_workers = max(1, min(safe_workers, 4))
    with ThreadPoolExecutor(max_workers=thread_workers) as executor:
        future_map = {executor.submit(task_runner, item): item for item in task_items}
        results = []
        for future in as_completed(future_map):
            results.append(future.result())
        return results, "thread"


def _run_ablation_item(item: tuple[str, list[int]]) -> dict[str, object]:
    case_name, window_counts = item
    return _worker_ablation(case_name, window_counts)


def main() -> None:
    parser = argparse.ArgumentParser(description="2021-2025 鍓?1鏈熷埌鍓?骞寸獥鍙ｇ殑鍏ㄩ潰璋冩煡涓庡墠鍗佸悕娑堣瀺")
    parser.add_argument("--source-file", default=None)
    parser.add_argument("--period-start", default="2021-01-01")
    parser.add_argument("--period-end", default="2025-12-31")
    parser.add_argument("--topn", type=int, default=10)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--back-weight", type=float, default=3.0)
    parser.add_argument("--max-window", type=int, default=0)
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
    rule_versions = list(config.get("backtest.rule_versions", []))
    draws = attach_rule_versions(draws, rule_versions)
    draw_dates = [_draw_date(draw.draw_date) for draw in draws]

    period_start = date.fromisoformat(str(args.period_start))
    period_end = date.fromisoformat(str(args.period_end))
    max_window_count = int(args.max_window)
    if max_window_count <= 0:
        max_window_count = _max_prior_draws_in_year(
            draw_dates,
            period_start=period_start,
            period_end=period_end,
        )

    pair_cfg = dict(config.get("backtest.pair", {}))
    front_cfg = dict(config.get("backtest.front", {}))
    single_space_cfg = dict(config.get("backtest.single_space", {}))

    init_args = (
        str(source_path),
        source_hash,
        rule_versions,
        period_start.isoformat(),
        period_end.isoformat(),
        pair_cfg,
        front_cfg,
        single_space_cfg,
        float(args.back_weight),
    )

    survey_started_at = time.perf_counter()
    survey_cases, survey_execution_mode = _execute_tasks(
        task_items=list(range(1, max_window_count + 1)),
        task_runner=_worker_single_window,
        max_workers=int(args.workers),
        init_args=init_args,
    )

    ranked_survey_cases = _sort_summaries(survey_cases)
    top_window_cases = ranked_survey_cases[: max(1, int(args.topn))]
    top_window_counts = [int(case["window_counts"][0]) for case in top_window_cases]

    ablation_started_at = time.perf_counter()
    ablation_inputs: list[tuple[str, list[int]]] = [("top10_all", list(top_window_counts))]
    for window_count in top_window_counts:
        kept = [item for item in top_window_counts if int(item) != int(window_count)]
        if kept:
            ablation_inputs.append((f"drop_{int(window_count)}", kept))

    ablation_cases: list[dict[str, object]] = []
    ablation_cases, ablation_execution_mode = _execute_tasks(
        task_items=ablation_inputs,
        task_runner=_run_ablation_item,
        max_workers=min(int(args.workers), len(ablation_inputs)),
        init_args=init_args,
    )

    ranked_ablation_cases = _sort_summaries(ablation_cases)

    payload = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "source_file": str(source_path),
        "source_hash": source_hash,
        "period_start": period_start.isoformat(),
        "period_end": period_end.isoformat(),
        "issue_count": len([draw for draw_date, draw in zip(draw_dates, draws) if period_start <= draw_date <= period_end]),
        "window_count_min": 1,
        "window_count_max": int(max_window_count),
        "ranking_rule": {
            "high_grade_threshold": "4+1_or_better",
            "high_grade_priority_order": list(HIGH_GRADE_ATOMICS),
            "tie_break_order": [
                "total_profit",
                "winning_ticket_count",
                "issues_with_any_prize",
                "total_priority_score",
                "total_back_full_hit_count",
                "total_front_hit_count",
            ],
        },
        "execution_mode": {
            "survey": survey_execution_mode,
            "ablation": ablation_execution_mode,
        },
        "survey_runtime_seconds": round(time.perf_counter() - survey_started_at, 3),
        "survey_top10_window_counts": list(top_window_counts),
        "survey_cases": ranked_survey_cases,
        "survey_top10": top_window_cases,
        "ablation_runtime_seconds": round(time.perf_counter() - ablation_started_at, 3),
        "ablation_cases": ranked_ablation_cases,
    }

    report_root = paths.reports_dir / "incremental_window_survey"
    run_dir = report_root / f"incremental_window_survey_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    run_dir.mkdir(parents=True, exist_ok=True)
    run_json_path = run_dir / "incremental_window_survey.json"
    run_json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    latest_json_path = report_root / "incremental_window_survey_latest.json"
    latest_json_path.write_text(run_json_path.read_text(encoding="utf-8"), encoding="utf-8")

    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
