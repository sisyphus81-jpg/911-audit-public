from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.run_back_top1_feedback_search import build_base_cases, build_next_prediction, evaluate_feedback_case
from scripts.run_front_back_pool30_compare import (
    METRIC_NAMES,
    _distribution_summary,
    _p_value_random_ge,
    _simulate_random_totals,
)
from src.dlt_back.backtest.issue_state_cache import build_front_back_issue_states, resolve_state_workers
from src.dlt_back.clean import attach_rule_versions, normalize_back_draw_rows
from src.dlt_back.io import file_sha256, load_clean_rows, resolve_source_file
from src.dlt_back.single_ticket import single_case_score
from src.utils import AppConfig, PathManager, setup_logging


def candidate_configs() -> dict[str, dict[str, object]]:
    return {
        "recent_best": {
            "base_case_name": "short20_main080",
            "feedback_cfg": {
                "feedback_window": 10,
                "pair_fail_penalty": 0.5,
                "number_false_penalty": 0.08,
                "pair_missed_boost": 0.0,
                "number_missed_boost": 0.0,
                "repeat_fail_penalty": 0.3,
            },
        },
        "history_best": {
            "base_case_name": "short30_main080",
            "feedback_cfg": {
                "feedback_window": 20,
                "pair_fail_penalty": 0.5,
                "number_false_penalty": 0.04,
                "pair_missed_boost": 0.0,
                "number_missed_boost": 0.0,
                "repeat_fail_penalty": 0.0,
            },
        },
    }


def summarize_recent(issue_rows: list[dict[str, object]], recent_n: int) -> dict[str, float]:
    rows = issue_rows[-recent_n:] if recent_n > 0 else issue_rows
    return {
        "back_atomic": float(sum(float(row["total_back_atomic_hit_count"]) for row in rows)),
        "back_full": float(sum(float(row["total_back_full_hit_count"]) for row in rows)),
        "front_hits": float(sum(float(row["total_front_hit_count"]) for row in rows)),
        "profit": round(float(sum(float(row["ticket_profit"]) for row in rows)), 2),
    }


def pool_key(row: dict[str, object]) -> tuple[float, ...]:
    recent100 = dict(row["recent100"])
    recent30 = dict(row["recent30"])
    recent10 = dict(row["recent10"])
    return (
        float(row["total_back_full_hit_count"]),
        float(recent100["back_full"]),
        float(recent30["back_full"]),
        float(row["total_back_atomic_hit_count"]),
        float(recent100["back_atomic"]),
        float(recent10["back_full"]),
        float(row["total_profit"]),
    )


def choose_next_case(
    *,
    candidate_results: dict[str, dict[str, object]],
    lookback: int,
) -> tuple[str, dict[str, float]]:
    scores: dict[str, float] = {}
    for name, result in candidate_results.items():
        rows = list(result["issue_rows"])
        history = rows[-int(lookback) :] if int(lookback) > 0 else rows
        scores[name] = sum(
            single_case_score(row, score_mode="back_exact", priority_bonus=8.0)
            for row in history
        ) / max(1, len(history))
    chosen_name = max(scores.items(), key=lambda item: item[1])[0]
    return chosen_name, scores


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
    workers = int(resolve_state_workers(config, default_value=1))
    base_cases = {case["name"]: case for case in build_base_cases(pair_cfg, front_cfg)}

    configs = candidate_configs()
    states_by_base_case: dict[str, list[object]] = {}
    candidate_results: dict[str, dict[str, object]] = {}
    for name, payload in configs.items():
        base_case_name = str(payload["base_case_name"])
        if base_case_name not in states_by_base_case:
            base_case = dict(base_cases[base_case_name])
            states_by_base_case[base_case_name] = build_front_back_issue_states(
                draws=draws,
                source_hash=source_hash,
                min_train_draws=int(min_train_draws),
                pair_cfg=dict(base_case["pair_cfg"]),
                front_cfg=dict(base_case["front_cfg"]),
                max_front_count=1,
                max_back_count=1,
                cache_dir=paths.processed_dir / "state_cache",
                cache_name=f"back_top1_feedback_pool_{base_case_name}",
                enable_cache=bool(config.get("backtest.state_cache_enabled", True)),
                workers=int(workers),
            )
        candidate_results[name] = evaluate_feedback_case(
            case_name=name,
            base_case_name=base_case_name,
            states=states_by_base_case[base_case_name],
            feedback_cfg=dict(payload["feedback_cfg"]),
            back_weight=3.0,
        )

    lookbacks = [10, 20, 30, 50]
    pool_rows: list[dict[str, object]] = []
    best_pool_payload: dict[str, object] | None = None
    for lookback in lookbacks:
        totals = {name: 0.0 for name in METRIC_NAMES}
        issue_rows: list[dict[str, object]] = []
        chosen_counts = {name: 0 for name in candidate_results}
        issue_count = len(next(iter(candidate_results.values()))["issue_rows"])
        for issue_index in range(issue_count):
            scores: dict[str, float] = {}
            for name, result in candidate_results.items():
                rows_for_case = list(result["issue_rows"])
                history = rows_for_case[max(0, issue_index - int(lookback)) : issue_index]
                if len(history) < max(3, int(lookback) // 5):
                    scores[name] = -1e12 if name != "history_best" else -1e11
                    continue
                scores[name] = sum(
                    single_case_score(row, score_mode="back_exact", priority_bonus=8.0)
                    for row in history
                ) / max(1, len(history))
            chosen_name = max(scores.items(), key=lambda item: item[1])[0]
            chosen_counts[chosen_name] += 1
            row = dict(candidate_results[chosen_name]["issue_rows"][issue_index])
            row["pool_chosen_case"] = chosen_name
            row["pool_recent_scores"] = scores
            issue_rows.append(row)
            for metric_name in METRIC_NAMES:
                totals[metric_name] += float(row[metric_name])

        summary_row = {
            "lookback": int(lookback),
            "chosen_counts": dict(chosen_counts),
            "total_back_atomic_hit_count": float(totals["total_back_atomic_hit_count"]),
            "total_back_full_hit_count": float(totals["total_back_full_hit_count"]),
            "total_front_hit_count": float(totals["total_front_hit_count"]),
            "recent10": summarize_recent(issue_rows, 10),
            "recent30": summarize_recent(issue_rows, 30),
            "recent100": summarize_recent(issue_rows, 100),
            "total_profit": round(float(sum(float(row["ticket_profit"]) for row in issue_rows)), 2),
        }
        pool_rows.append(summary_row)
        if best_pool_payload is None or pool_key(summary_row) > pool_key(best_pool_payload["summary"]):
            best_pool_payload = {
                "summary": summary_row,
                "issue_rows": issue_rows,
            }

    random_totals = _simulate_random_totals(
        issue_count=len(best_pool_payload["issue_rows"]),
        pool_size=1,
        simulations=3000,
        seed=int(config.get("backtest.random_seed", 42)),
        issue_sample_count=4096,
        back_weight=3.0,
    )
    best_summary = dict(best_pool_payload["summary"])
    best_summary["random_compare"] = {
        "total_back_atomic_hit_count": {
            "strategy": float(best_summary["total_back_atomic_hit_count"]),
            "random_mean": _distribution_summary(random_totals["total_back_atomic_hit_count"])["mean"],
            "p_value_random_ge_strategy": _p_value_random_ge(
                random_totals["total_back_atomic_hit_count"],
                float(best_summary["total_back_atomic_hit_count"]),
            ),
        },
        "total_back_full_hit_count": {
            "strategy": float(best_summary["total_back_full_hit_count"]),
            "random_mean": _distribution_summary(random_totals["total_back_full_hit_count"])["mean"],
            "p_value_random_ge_strategy": _p_value_random_ge(
                random_totals["total_back_full_hit_count"],
                float(best_summary["total_back_full_hit_count"]),
            ),
        },
    }

    chosen_next_case, next_scores = choose_next_case(
        candidate_results=candidate_results,
        lookback=int(best_summary["lookback"]),
    )
    chosen_config = dict(configs[chosen_next_case])
    chosen_base_case = dict(base_cases[str(chosen_config["base_case_name"])])
    prediction = build_next_prediction(
        draws=draws,
        pair_cfg=dict(chosen_base_case["pair_cfg"]),
        front_cfg=dict(chosen_base_case["front_cfg"]),
        feedback_cfg=dict(chosen_config["feedback_cfg"]),
        issue_rows=list(candidate_results[chosen_next_case]["issue_rows"]),
    )
    prediction["chosen_case"] = chosen_next_case
    prediction["lookback"] = int(best_summary["lookback"])
    prediction["next_scores"] = next_scores

    candidate_table = {}
    for name, result in candidate_results.items():
        rows_for_case = list(result["issue_rows"])
        candidate_table[name] = {
            "base_case_name": str(result["base_case_name"]),
            "feedback_cfg": dict(result["feedback_cfg"]),
            "total_back_atomic_hit_count": float(result["strategy_summary"]["total_back_atomic_hit_count"]),
            "total_back_full_hit_count": float(result["strategy_summary"]["total_back_full_hit_count"]),
            "total_front_hit_count": float(result["strategy_summary"]["total_front_hit_count"]),
            "recent10": summarize_recent(rows_for_case, 10),
            "recent30": summarize_recent(rows_for_case, 30),
            "recent100": summarize_recent(rows_for_case, 100),
            "total_profit": round(float(sum(float(row["ticket_profit"]) for row in rows_for_case)), 2),
        }

    payload = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "source_file": str(source_path),
        "source_hash": source_hash,
        "issue_count": len(best_pool_payload["issue_rows"]),
        "search_goal": "back_top1_feedback_pool",
        "candidate_configs": candidate_table,
        "pool_table": pool_rows,
        "best_pool": best_summary,
        "prediction": prediction,
    }

    report_root = paths.reports_dir / "back_top1_feedback_pool"
    report_root.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_path = report_root / f"back_top1_feedback_pool_{timestamp}.json"
    latest_path = report_root / "back_top1_feedback_pool_latest.json"
    run_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    latest_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    prediction_path = paths.reports_dir / "predictions" / f"predict_{prediction['prediction_issue_id']}_back_top1_feedback_pool.json"
    prediction_path.write_text(
        json.dumps(
            {
                "created_at": payload["created_at"],
                "prediction_issue_id": prediction["prediction_issue_id"],
                "chosen_case": prediction["chosen_case"],
                "lookback": prediction["lookback"],
                "ticket1": {
                    "front": prediction["front"],
                    "back": prediction["back"],
                    "front_rank": prediction["front_rank"],
                    "back_rank": prediction["back_rank"],
                },
                "base_back_top1": prediction["base_back_top1"],
                "feedback_back_top1": prediction["feedback_back_top1"],
                "next_scores": prediction["next_scores"],
                "current_prize_rule_mode": prediction["current_prize_rule_mode"],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
