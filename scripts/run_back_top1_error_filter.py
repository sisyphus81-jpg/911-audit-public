from __future__ import annotations

import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.run_back_top1_feedback_search import build_base_cases
from scripts.run_back_top1_meta_judge import (
    _build_candidate_predictions,
    _load_feedback_candidate_configs,
    _load_ordered_params,
    _normalize_pair,
)
from src.dlt_back.clean import attach_rule_versions, normalize_back_draw_rows
from src.dlt_back.io import file_sha256, load_clean_rows, resolve_source_file
from src.dlt_back.metrics import infer_prize_rule_mode
from src.dlt_back.types import Pair
from src.utils import AppConfig, PathManager, setup_logging


POOL_TOPK = 5


def _topk_pairs(prediction, limit: int) -> list[Pair]:
    return [_normalize_pair(item.pair) for item in prediction.topk_pairs[: int(limit)]]


def _pair_rank(prediction, pair: Pair, limit: int) -> int:
    for index, item in enumerate(prediction.topk_pairs[: int(limit)], start=1):
        if _normalize_pair(item.pair) == pair:
            return index
    return int(limit) + 1


def _pair_score_norm(prediction, pair: Pair) -> float:
    top1_score = float(prediction.topk_pairs[0].score) if prediction.topk_pairs else 0.0
    if top1_score <= 0.0:
        return 0.0
    return float(prediction.pair_scores.get(pair, 0.0)) / top1_score


def _build_pool(issue_candidate_predictions: dict[str, dict[str, object]], pool_topk: int) -> list[Pair]:
    pairs: set[Pair] = set()
    for payload in issue_candidate_predictions.values():
        pairs.update(_topk_pairs(payload["prediction"], pool_topk))
    return sorted(pairs)


def _positive_parts(issue_candidate_predictions: dict[str, dict[str, object]], pair: Pair, pool_topk: int) -> dict[str, float]:
    rank_points = 0.0
    score_norm_sum = 0.0
    top1_votes = 0.0
    present_count = 0.0
    for payload in issue_candidate_predictions.values():
        prediction = payload["prediction"]
        rank = _pair_rank(prediction, pair, pool_topk)
        if rank <= int(pool_topk):
            present_count += 1.0
            rank_points += float(int(pool_topk) + 1 - rank)
        score_norm_sum += _pair_score_norm(prediction, pair)
        if _normalize_pair(prediction.top1_pair) == pair:
            top1_votes += 1.0
    return {
        "rank_points": rank_points,
        "score_norm_sum": score_norm_sum,
        "top1_votes": top1_votes,
        "present_count": present_count,
    }


def _history_entry(issue_candidate_predictions: dict[str, dict[str, object]], truth_pair: Pair, pool_topk: int) -> dict[str, object]:
    candidate_topk: dict[str, list[Pair]] = {}
    candidate_top1: dict[str, Pair] = {}
    false_topk_pairs: list[Pair] = []
    false_top1_pairs: list[Pair] = []
    for name, payload in issue_candidate_predictions.items():
        prediction = payload["prediction"]
        topk_pairs = _topk_pairs(prediction, pool_topk)
        candidate_topk[name] = topk_pairs
        top1_pair = _normalize_pair(prediction.top1_pair)
        candidate_top1[name] = top1_pair
        for pair in topk_pairs:
            if pair != truth_pair:
                false_topk_pairs.append(pair)
        if top1_pair != truth_pair:
            false_top1_pairs.append(top1_pair)
    return {
        "truth_pair": truth_pair,
        "candidate_topk": candidate_topk,
        "candidate_top1": candidate_top1,
        "false_topk_pairs": false_topk_pairs,
        "false_top1_pairs": false_top1_pairs,
    }


def _window_rows(history_rows: list[dict[str, object]], window: int) -> list[dict[str, object]]:
    if window <= 0:
        return history_rows
    return history_rows[-int(window) :]


def _history_pair_stats(history_rows: list[dict[str, object]], pair: Pair, window: int) -> dict[str, float]:
    rows = _window_rows(history_rows, window)
    false_topk = 0.0
    false_top1 = 0.0
    truth_exact = 0.0
    truth_atomic = 0.0
    false_topk_numbers: Counter[int] = Counter()
    false_top1_numbers: Counter[int] = Counter()
    for row in rows:
        truth_pair = _normalize_pair(row["truth_pair"])
        truth_exact += float(truth_pair == pair)
        truth_atomic += float(len(set(pair) & set(truth_pair)))
        for false_pair in list(row["false_topk_pairs"]):
            false_pair = _normalize_pair(false_pair)
            if false_pair == pair:
                false_topk += 1.0
            false_topk_numbers.update(false_pair)
        for false_pair in list(row["false_top1_pairs"]):
            false_pair = _normalize_pair(false_pair)
            if false_pair == pair:
                false_top1 += 1.0
            false_top1_numbers.update(false_pair)
    false_number_topk = float(false_topk_numbers[pair[0]] + false_topk_numbers[pair[1]])
    false_number_top1 = float(false_top1_numbers[pair[0]] + false_top1_numbers[pair[1]])
    return {
        "false_topk": false_topk,
        "false_top1": false_top1,
        "false_number_topk": false_number_topk,
        "false_number_top1": false_number_top1,
        "truth_exact": truth_exact,
        "truth_atomic": truth_atomic,
    }


def _pair_repeat_fail_streak(history_rows: list[dict[str, object]], pair: Pair) -> float:
    streak = 0.0
    for row in reversed(history_rows):
        top1_pairs = {_normalize_pair(value) for value in row["candidate_top1"].values()}
        if pair not in top1_pairs:
            break
        if _normalize_pair(row["truth_pair"]) == pair:
            break
        streak += 1.0
    return streak


def _positive_score(positive_parts: dict[str, float], case: dict[str, float]) -> float:
    return (
        positive_parts["rank_points"] * float(case["pos_rank_weight"])
        + positive_parts["score_norm_sum"] * float(case["pos_score_weight"])
        + positive_parts["top1_votes"] * float(case["pos_vote_weight"])
    )


def _error_score(error_parts: dict[str, float], case: dict[str, float]) -> float:
    danger = max(0.0, error_parts["danger_mass"])
    penalty = (
        error_parts["false_topk"] * float(case["false_topk_weight"])
        + error_parts["false_top1"] * float(case["false_top1_weight"])
        + error_parts["false_number_topk"] * float(case["false_num_topk_weight"])
        + error_parts["false_number_top1"] * float(case["false_num_top1_weight"])
        + error_parts["repeat_fail_streak"] * float(case["repeat_fail_weight"])
    )
    protect = (
        error_parts["truth_exact"] * float(case["truth_exact_protect"])
        + error_parts["truth_atomic"] * float(case["truth_atomic_protect"])
    )
    return float(danger * (1.0 + penalty) - protect)


def _case_name(case: dict[str, float]) -> str:
    return (
        "err_"
        f"n{int(case['exclude_count'])}_"
        f"fw{int(case['false_window'])}_"
        f"tw{int(case['truth_window'])}_"
        f"pr{case['pos_rank_weight']:.1f}_"
        f"ps{case['pos_score_weight']:.1f}_"
        f"pv{case['pos_vote_weight']:.1f}_"
        f"ftk{case['false_topk_weight']:.2f}_"
        f"ft1{case['false_top1_weight']:.2f}_"
        f"fnk{case['false_num_topk_weight']:.2f}_"
        f"fn1{case['false_num_top1_weight']:.2f}_"
        f"rf{case['repeat_fail_weight']:.2f}_"
        f"te{case['truth_exact_protect']:.2f}_"
        f"ta{case['truth_atomic_protect']:.2f}"
    )


def search_cases() -> list[dict[str, float]]:
    cases: list[dict[str, float]] = []
    false_profiles = (
        {"false_topk_weight": 0.12, "false_top1_weight": 0.35, "false_num_topk_weight": 0.03, "false_num_top1_weight": 0.08},
        {"false_topk_weight": 0.25, "false_top1_weight": 0.60, "false_num_topk_weight": 0.05, "false_num_top1_weight": 0.12},
    )
    protect_profiles = (
        {"truth_exact_protect": 0.80, "truth_atomic_protect": 0.20},
        {"truth_exact_protect": 1.10, "truth_atomic_protect": 0.30},
    )
    for exclude_count in (1, 2, 3):
        for false_window in (30, 100):
            for pos_rank_weight in (1.0, 2.0):
                for pos_vote_weight in (3.0, 5.0):
                    for repeat_fail_weight in (0.50, 1.00):
                        for false_profile in false_profiles:
                            for protect_profile in protect_profiles:
                                cases.append(
                                    {
                                        "exclude_count": float(exclude_count),
                                        "false_window": float(false_window),
                                        "truth_window": float(false_window),
                                        "pos_rank_weight": float(pos_rank_weight),
                                        "pos_score_weight": 1.0,
                                        "pos_vote_weight": float(pos_vote_weight),
                                        "repeat_fail_weight": float(repeat_fail_weight),
                                        **false_profile,
                                        **protect_profile,
                                    }
                                )
    return cases


def _selection_key(row: dict[str, object]) -> tuple[float, ...]:
    recent100 = dict(row["recent100"])
    recent30 = dict(row["recent30"])
    recent10 = dict(row["recent10"])
    survival = dict(row["truth_survival"])
    rescue = dict(row["rescue"])
    return (
        float(recent100["back_full"]),
        float(recent30["back_full"]),
        float(recent10["back_full"]),
        float(row["total_back_full_hit_count"]),
        float(survival["count_when_in_pool"]),
        float(rescue["net_gain"]),
        float(row["baseline_total_back_full_hit_count"]),
    )


def _random_survival_summary(issue_rows: list[dict[str, object]]) -> dict[str, float]:
    truth_in_pool = 0.0
    expected_survival_all = 0.0
    expected_survival_in_pool = 0.0
    for row in issue_rows:
        pool_size = int(row["pool_size"])
        exclude_count = int(row["exclude_count"])
        if not bool(row["truth_in_pool"]):
            expected_survival_all += 1.0
            continue
        truth_in_pool += 1.0
        effective_exclude = min(exclude_count, max(0, pool_size - 1))
        survive_prob = 1.0 - (effective_exclude / max(1, pool_size))
        expected_survival_all += survive_prob
        expected_survival_in_pool += survive_prob
    return {
        "truth_in_pool_count": truth_in_pool,
        "random_expected_survival_all": round(expected_survival_all, 6),
        "random_expected_survival_when_in_pool": round(expected_survival_in_pool, 6),
    }


def _recent_summary(issue_rows: list[dict[str, object]], recent_n: int) -> dict[str, float]:
    rows = issue_rows[-recent_n:] if recent_n > 0 else issue_rows
    return {
        "back_full": float(sum(float(row["filtered_exact"]) for row in rows)),
        "baseline_back_full": float(sum(float(row["baseline_exact"]) for row in rows)),
        "truth_survival": float(sum(float(row["truth_survived"]) for row in rows)),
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
    pair_cfg = dict(config.get("backtest.pair", {}))
    front_cfg = dict(config.get("backtest.front", {}))
    base_cases_by_name = {
        case["name"]: case for case in build_base_cases(pair_cfg, front_cfg)
    }
    feedback_configs = _load_feedback_candidate_configs()
    ordered_params = _load_ordered_params()
    history_draws = list(draws[:min_train_draws])
    front_history = [draw.front_numbers for draw in history_draws if len(draw.front_numbers) == 5]
    history_rows: list[dict[str, object]] = []
    recent_feedback_history: list[dict[str, object]] = []
    history_feedback_history: list[dict[str, object]] = []

    cases = search_cases()
    case_issue_rows: dict[str, list[dict[str, object]]] = { _case_name(case): [] for case in cases }

    for issue_index in range(min_train_draws, len(draws)):
        truth_draw = draws[issue_index]
        issue_candidate_predictions, front_prediction = _build_candidate_predictions(
            history_draws=history_draws,
            front_history=front_history,
            base_cases_by_name=base_cases_by_name,
            feedback_configs=feedback_configs,
            ordered_params=ordered_params,
            feedback_histories={
                "recent_best": recent_feedback_history,
                "history_best": history_feedback_history,
            },
        )
        truth_pair = _normalize_pair(truth_draw.back_numbers)
        pool_pairs = _build_pool(issue_candidate_predictions, POOL_TOPK)
        positive_parts = {
            pair: _positive_parts(issue_candidate_predictions, pair, POOL_TOPK)
            for pair in pool_pairs
        }
        pair_stats_by_window: dict[int, dict[Pair, dict[str, float]]] = {}
        for window in (30, 100):
            pair_stats_by_window[window] = {
                pair: _history_pair_stats(history_rows, pair, window)
                for pair in pool_pairs
            }
        pair_fail_streaks = {
            pair: _pair_repeat_fail_streak(history_rows, pair)
            for pair in pool_pairs
        }

        baseline_choice = max(
            pool_pairs,
            key=lambda pair: (
                positive_parts[pair]["rank_points"] * 2.0
                + positive_parts[pair]["score_norm_sum"]
                + positive_parts[pair]["top1_votes"] * 4.0,
                -pair[0],
                -pair[1],
            ),
        )
        baseline_exact = 1 if baseline_choice == truth_pair else 0
        history_entry = _history_entry(issue_candidate_predictions, truth_pair, POOL_TOPK)

        for case in cases:
            case_name = _case_name(case)
            pair_rows: list[dict[str, object]] = []
            for pair in pool_pairs:
                positive = positive_parts[pair]
                false_stats = pair_stats_by_window[int(case["false_window"])][pair]
                truth_stats = pair_stats_by_window[int(case["truth_window"])][pair]
                error_parts = {
                    "danger_mass": (
                        positive["rank_points"]
                        + positive["score_norm_sum"] * 2.0
                        + positive["top1_votes"] * 3.0
                    ),
                    "false_topk": false_stats["false_topk"],
                    "false_top1": false_stats["false_top1"],
                    "false_number_topk": false_stats["false_number_topk"],
                    "false_number_top1": false_stats["false_number_top1"],
                    "truth_exact": truth_stats["truth_exact"],
                    "truth_atomic": truth_stats["truth_atomic"],
                    "repeat_fail_streak": pair_fail_streaks[pair],
                }
                pair_rows.append(
                    {
                        "pair": pair,
                        "positive_score": _positive_score(positive, case),
                        "error_score": _error_score(error_parts, case),
                    }
                )
            pair_rows.sort(key=lambda item: (float(item["error_score"]), float(item["positive_score"])), reverse=True)
            exclude_count = min(int(case["exclude_count"]), max(0, len(pair_rows) - 1))
            excluded_pairs = [_normalize_pair(item["pair"]) for item in pair_rows[:exclude_count]]
            remaining_rows = [row for row in pair_rows if _normalize_pair(row["pair"]) not in set(excluded_pairs)]
            remaining_rows.sort(key=lambda item: float(item["positive_score"]), reverse=True)
            chosen_pair = _normalize_pair(remaining_rows[0]["pair"])
            filtered_exact = 1 if chosen_pair == truth_pair else 0
            truth_survived = 1 if truth_pair not in set(excluded_pairs) else 0
            case_issue_rows[case_name].append(
                {
                    "issue_id": truth_draw.issue_id,
                    "draw_date": truth_draw.draw_date,
                    "truth_back": list(truth_pair),
                    "baseline_pair": list(baseline_choice),
                    "filtered_pair": list(chosen_pair),
                    "excluded_pairs": [list(pair) for pair in excluded_pairs],
                    "pool_pairs": [list(pair) for pair in pool_pairs],
                    "pool_size": len(pool_pairs),
                    "exclude_count": exclude_count,
                    "truth_in_pool": 1 if truth_pair in set(pool_pairs) else 0,
                    "truth_survived": truth_survived,
                    "baseline_exact": baseline_exact,
                    "filtered_exact": filtered_exact,
                    "top_front": list(front_prediction.top1_front),
                }
            )

        history_rows.append(history_entry)
        recent_feedback_history.append(
            {
                "truth_back": list(truth_pair),
                "pred_back": list(_normalize_pair(history_entry["candidate_top1"]["recent_best"])),
            }
        )
        history_feedback_history.append(
            {
                "truth_back": list(truth_pair),
                "pred_back": list(_normalize_pair(history_entry["candidate_top1"]["history_best"])),
            }
        )
        history_draws.append(truth_draw)
        if len(truth_draw.front_numbers) == 5:
            front_history.append(truth_draw.front_numbers)

    case_table: list[dict[str, object]] = []
    best_payload: dict[str, object] | None = None
    for case in cases:
        case_name = _case_name(case)
        rows_for_case = list(case_issue_rows[case_name])
        total_back_full = float(sum(float(row["filtered_exact"]) for row in rows_for_case))
        baseline_total_back_full = float(sum(float(row["baseline_exact"]) for row in rows_for_case))
        truth_survival_count = float(sum(float(row["truth_survived"]) for row in rows_for_case))
        truth_in_pool_count = float(sum(float(row["truth_in_pool"]) for row in rows_for_case))
        truth_survived_when_in_pool = float(
            sum(
                1.0
                for row in rows_for_case
                if int(row["truth_in_pool"]) == 1 and int(row["truth_survived"]) == 1
            )
        )
        rescue_gain = float(
            sum(float(row["filtered_exact"]) - float(row["baseline_exact"]) for row in rows_for_case)
        )
        harmed = float(
            sum(
                1.0
                for row in rows_for_case
                if int(row["baseline_exact"]) == 1 and int(row["filtered_exact"]) == 0
            )
        )
        rescued = float(
            sum(
                1.0
                for row in rows_for_case
                if int(row["baseline_exact"]) == 0 and int(row["filtered_exact"]) == 1
            )
        )
        random_survival = _random_survival_summary(rows_for_case)
        summary_row = {
            "case_name": case_name,
            "params": case,
            "issue_count": len(rows_for_case),
            "pool_topk": POOL_TOPK,
            "total_back_full_hit_count": total_back_full,
            "baseline_total_back_full_hit_count": baseline_total_back_full,
            "recent10": _recent_summary(rows_for_case, 10),
            "recent30": _recent_summary(rows_for_case, 30),
            "recent100": _recent_summary(rows_for_case, 100),
            "truth_survival": {
                "count_all": truth_survival_count,
                "count_when_in_pool": truth_survived_when_in_pool,
                "truth_in_pool_count": truth_in_pool_count,
                "survival_rate_when_in_pool": round(
                    truth_survived_when_in_pool / max(1.0, truth_in_pool_count),
                    6,
                ),
                **random_survival,
            },
            "rescue": {
                "rescued_count": rescued,
                "harmed_count": harmed,
                "net_gain": rescue_gain,
            },
        }
        case_table.append(summary_row)
        if best_payload is None or _selection_key(summary_row) > _selection_key(best_payload["summary"]):
            best_payload = {
                "summary": summary_row,
                "issue_rows": rows_for_case,
            }

    latest_issue_id = draws[-1].issue_id
    prediction_issue_id = str(int(latest_issue_id) + 1).zfill(len(latest_issue_id))
    next_candidate_predictions, next_front_prediction = _build_candidate_predictions(
        history_draws=history_draws,
        front_history=front_history,
        base_cases_by_name=base_cases_by_name,
        feedback_configs=feedback_configs,
        ordered_params=ordered_params,
        feedback_histories={
            "recent_best": recent_feedback_history,
            "history_best": history_feedback_history,
        },
    )
    next_pool_pairs = _build_pool(next_candidate_predictions, POOL_TOPK)
    best_case = dict(best_payload["summary"]["params"])
    next_positive_parts = {
        pair: _positive_parts(next_candidate_predictions, pair, POOL_TOPK)
        for pair in next_pool_pairs
    }
    next_pair_stats_by_window: dict[int, dict[Pair, dict[str, float]]] = {}
    for window in (30, 100):
        next_pair_stats_by_window[window] = {
            pair: _history_pair_stats(history_rows, pair, window)
            for pair in next_pool_pairs
        }
    next_pair_fail_streaks = {
        pair: _pair_repeat_fail_streak(history_rows, pair)
        for pair in next_pool_pairs
    }
    next_pair_rows: list[dict[str, object]] = []
    for pair in next_pool_pairs:
        positive = next_positive_parts[pair]
        false_stats = next_pair_stats_by_window[int(best_case["false_window"])][pair]
        truth_stats = next_pair_stats_by_window[int(best_case["truth_window"])][pair]
        error_parts = {
            "danger_mass": (
                positive["rank_points"]
                + positive["score_norm_sum"] * 2.0
                + positive["top1_votes"] * 3.0
            ),
            "false_topk": false_stats["false_topk"],
            "false_top1": false_stats["false_top1"],
            "false_number_topk": false_stats["false_number_topk"],
            "false_number_top1": false_stats["false_number_top1"],
            "truth_exact": truth_stats["truth_exact"],
            "truth_atomic": truth_stats["truth_atomic"],
            "repeat_fail_streak": next_pair_fail_streaks[pair],
        }
        next_pair_rows.append(
            {
                "pair": pair,
                "positive_score": _positive_score(positive, best_case),
                "error_score": _error_score(error_parts, best_case),
            }
        )
    next_pair_rows.sort(key=lambda item: (float(item["error_score"]), float(item["positive_score"])), reverse=True)
    next_exclude_count = min(int(best_case["exclude_count"]), max(0, len(next_pair_rows) - 1))
    next_excluded_pairs = [_normalize_pair(item["pair"]) for item in next_pair_rows[:next_exclude_count]]
    next_remaining_rows = [row for row in next_pair_rows if _normalize_pair(row["pair"]) not in set(next_excluded_pairs)]
    next_remaining_rows.sort(key=lambda item: float(item["positive_score"]), reverse=True)
    next_chosen_pair = _normalize_pair(next_remaining_rows[0]["pair"])

    payload = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "source_file": str(source_path),
        "source_hash": source_hash,
        "issue_count": len(best_payload["issue_rows"]),
        "search_goal": "back_top1_error_filter",
        "concept": "先排错，再在剩余对子里选第一",
        "case_table": case_table,
        "best_case": best_payload["summary"],
        "prediction": {
            "prediction_issue_id": prediction_issue_id,
            "current_prize_rule_mode": infer_prize_rule_mode(prediction_issue_id),
            "ticket1": {
                "front": list(next_front_prediction.top1_front),
                "back": list(next_chosen_pair),
            },
            "pool_pairs": [list(pair) for pair in next_pool_pairs],
            "excluded_pairs": [list(pair) for pair in next_excluded_pairs],
            "remaining_pairs": [list(_normalize_pair(row["pair"])) for row in next_remaining_rows],
        },
    }

    report_root = paths.reports_dir / "back_top1_error_filter"
    report_root.mkdir(parents=True, exist_ok=True)
    run_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_path = report_root / f"back_top1_error_filter_{run_stamp}.json"
    latest_path = report_root / "back_top1_error_filter_latest.json"
    rows_path = report_root / "back_top1_error_filter_rows_latest.jsonl"
    run_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    latest_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    with rows_path.open("w", encoding="utf-8") as handle:
        for row in best_payload["issue_rows"]:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    prediction_path = paths.reports_dir / "predictions" / f"predict_{prediction_issue_id}_back_top1_error_filter.json"
    prediction_path.write_text(json.dumps(payload["prediction"], ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
