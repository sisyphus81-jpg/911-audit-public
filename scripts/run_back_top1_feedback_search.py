from __future__ import annotations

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
    _simulate_random_totals,
    _summarize_finance,
)
from src.dlt_back.backtest.issue_state_cache import build_front_back_issue_states, resolve_state_workers
from src.dlt_back.clean import attach_rule_versions, normalize_back_draw_rows
from src.dlt_back.generate import build_ranked_full_tickets
from src.dlt_back.io import file_sha256, load_clean_rows, resolve_source_file
from src.dlt_back.metrics import infer_prize_rule_mode
from src.dlt_back.models import apply_pair_feedback_prediction, predict_front_dirichlet, predict_pair_dirichlet
from src.utils import AppConfig, PathManager, setup_logging


def make_layers(
    *,
    main_window: int,
    short_window: int | None = None,
    short_weight: float = 1.6,
    main_weight: float = 1.0,
    mid_window: int = 300,
    mid_weight: float = 0.35,
) -> list[dict[str, float]]:
    layers: list[dict[str, float]] = []
    if short_window is not None:
        layers.append({"window": float(short_window), "weight": float(short_weight)})
    layers.append({"window": float(main_window), "weight": float(main_weight)})
    layers.append({"window": float(mid_window), "weight": float(mid_weight)})
    return layers


def build_base_cases(base_pair_cfg: dict[str, object], base_front_cfg: dict[str, object]) -> list[dict[str, object]]:
    def case(name: str, *, recency_layers: list[dict[str, float]]) -> dict[str, object]:
        return {
            "name": name,
            "pair_cfg": {
                **dict(base_pair_cfg),
                "decay": 0.01,
                "gamma": 1.0,
                "recency_layers": list(recency_layers),
            },
            "front_cfg": dict(base_front_cfg),
        }

    return [
        case("short30_main080", recency_layers=make_layers(main_window=80, short_window=30)),
        case("short20_main080", recency_layers=make_layers(main_window=80, short_window=20)),
    ]


def recent_summary(issue_rows: list[dict[str, object]], recent_n: int) -> dict[str, float]:
    rows = issue_rows[-recent_n:] if recent_n > 0 else issue_rows
    return {
        "back_atomic": float(sum(float(row["total_back_atomic_hit_count"]) for row in rows)),
        "back_full": float(sum(float(row["total_back_full_hit_count"]) for row in rows)),
        "front_hits": float(sum(float(row["total_front_hit_count"]) for row in rows)),
        "profit": round(float(sum(float(row["ticket_profit"]) for row in rows)), 2),
    }


def selection_key(row: dict[str, object]) -> tuple[float, ...]:
    recent100 = dict(row["recent100"])
    recent30 = dict(row["recent30"])
    recent10 = dict(row["recent10"])
    return (
        float(recent100["back_full"]),
        float(row["total_back_full_hit_count"]),
        float(recent30["back_full"]),
        float(recent100["back_atomic"]),
        float(row["total_back_atomic_hit_count"]),
        float(recent30["back_atomic"]),
        float(recent10["back_full"]),
        float(row["total_profit"]),
    )


def false_snapshot(issue_rows: list[dict[str, object]], recent_n: int) -> dict[str, object]:
    rows = issue_rows[-recent_n:] if recent_n > 0 else issue_rows
    false_pair_counts: Counter[str] = Counter()
    false_number_counts: Counter[int] = Counter()
    for row in rows:
        truth = {int(value) for value in row["truth_back"]}
        pred = {int(value) for value in row["pred_back"]}
        falses = sorted(pred - truth)
        if falses:
            false_pair_counts.update([" ".join(f"{value:02d}" for value in falses)])
            false_number_counts.update(falses)
    return {
        "top_false_patterns": [
            {"pattern": pattern, "count": int(count)}
            for pattern, count in false_pair_counts.most_common(6)
        ],
        "top_false_numbers": [
            {"number": int(number), "count": int(count)}
            for number, count in false_number_counts.most_common(6)
        ],
    }


def evaluate_feedback_case(
    *,
    case_name: str,
    base_case_name: str,
    states,
    feedback_cfg: dict[str, float],
    back_weight: float,
) -> dict[str, object]:
    issue_rows: list[dict[str, object]] = []
    feedback_rows: list[dict[str, object]] = []
    payout_fallback_cache: dict[str, dict[str, float]] = {}
    totals = {name: 0.0 for name in METRIC_NAMES}

    for state in states:
        truth_draw = state.truth_draw
        adjusted_back_prediction = apply_pair_feedback_prediction(
            state.back_prediction,
            recent_rows=feedback_rows,
            feedback_window=int(feedback_cfg["feedback_window"]),
            pair_fail_penalty=float(feedback_cfg["pair_fail_penalty"]),
            number_false_penalty=float(feedback_cfg["number_false_penalty"]),
            pair_missed_boost=float(feedback_cfg["pair_missed_boost"]),
            number_missed_boost=float(feedback_cfg["number_missed_boost"]),
            repeat_fail_penalty=float(feedback_cfg["repeat_fail_penalty"]),
        )
        tickets = build_ranked_full_tickets(
            state.front_prediction,
            adjusted_back_prediction,
            ticket_count=1,
            strategy="same_rank",
            candidate_front_count=1,
            candidate_back_count=1,
        )
        issue_result = _evaluate_ticket_block(
            truth_draw,
            tickets,
            back_weight=float(back_weight),
            payout_fallback_cache=payout_fallback_cache,
            include_details=True,
        )
        for name in METRIC_NAMES:
            totals[name] += float(issue_result[name])
        ticket = tickets[0]
        row = {
            "issue_id": truth_draw.issue_id,
            "draw_date": truth_draw.draw_date,
            "prize_rule_mode": truth_draw.prize_rule_mode,
            "truth_front": list(truth_draw.front_numbers),
            "truth_back": list(truth_draw.back_numbers),
            "front_top1": list(state.front_prediction.top1_front),
            "base_back_top1": list(state.back_prediction.top1_pair),
            "pred_back": list(adjusted_back_prediction.top1_pair),
            "selected_case": str(case_name),
            "base_case_name": str(base_case_name),
            "selected_variant_name": "single_top1",
            "ticket_front": list(ticket.front_numbers),
            "ticket_back": list(ticket.back_numbers),
            **issue_result,
        }
        issue_rows.append(row)
        feedback_rows.append(
            {
                "truth_back": list(truth_draw.back_numbers),
                "pred_back": list(adjusted_back_prediction.top1_pair),
            }
        )

    finance = _summarize_finance(issue_rows)
    strategy_summary = {name: round(float(totals[name]), 6) for name in METRIC_NAMES}
    strategy_summary["avg_front_hits_per_issue"] = round(float(totals["total_front_hit_count"]) / max(1, len(issue_rows)), 6)
    strategy_summary["avg_back_atomic_hits_per_issue"] = round(
        float(totals["total_back_atomic_hit_count"]) / max(1, len(issue_rows)), 6
    )
    strategy_summary["back_full_cover_rate"] = round(
        float(totals["issues_with_back_full_cover"]) / max(1, len(issue_rows)), 6
    )
    return {
        "case_name": str(case_name),
        "base_case_name": str(base_case_name),
        "feedback_cfg": dict(feedback_cfg),
        "issue_rows": issue_rows,
        "strategy_summary": strategy_summary,
        "finance_summary": finance,
    }


def build_next_prediction(
    *,
    draws,
    pair_cfg: dict[str, object],
    front_cfg: dict[str, object],
    feedback_cfg: dict[str, float],
    issue_rows: list[dict[str, object]],
) -> dict[str, object]:
    back_history = [draw.back_numbers for draw in draws]
    front_history = [draw.front_numbers for draw in draws if len(draw.front_numbers) == 5]
    base_back_prediction = predict_pair_dirichlet(
        back_history,
        window=int(pair_cfg.get("window", 300)),
        decay=float(pair_cfg.get("decay", 0.01)),
        gamma=float(pair_cfg.get("gamma", 1.0)),
        topk=1,
        recency_layers=pair_cfg.get("recency_layers"),
    )
    adjusted_back_prediction = apply_pair_feedback_prediction(
        base_back_prediction,
        recent_rows=[
            {
                "truth_back": list(row["truth_back"]),
                "pred_back": list(row["pred_back"]),
            }
            for row in issue_rows
        ],
        feedback_window=int(feedback_cfg["feedback_window"]),
        pair_fail_penalty=float(feedback_cfg["pair_fail_penalty"]),
        number_false_penalty=float(feedback_cfg["number_false_penalty"]),
        pair_missed_boost=float(feedback_cfg["pair_missed_boost"]),
        number_missed_boost=float(feedback_cfg["number_missed_boost"]),
        repeat_fail_penalty=float(feedback_cfg["repeat_fail_penalty"]),
    )
    front_prediction = predict_front_dirichlet(
        front_history,
        window=int(front_cfg.get("window", 300)),
        decay=float(front_cfg.get("decay", 0.01)),
        alpha=float(front_cfg.get("alpha", 1.0)),
        gap_beta=float(front_cfg.get("gap_beta", 0.2)),
        number_pool_size=int(front_cfg.get("number_pool_size", 8)),
        topk=1,
        recency_layers=front_cfg.get("recency_layers"),
    )
    ticket = build_ranked_full_tickets(
        front_prediction,
        adjusted_back_prediction,
        ticket_count=1,
        strategy="same_rank",
        candidate_front_count=1,
        candidate_back_count=1,
    )[0]
    latest_issue_id = draws[-1].issue_id
    prediction_issue_id = str(int(latest_issue_id) + 1).zfill(len(latest_issue_id))
    return {
        "prediction_issue_id": prediction_issue_id,
        "current_prize_rule_mode": infer_prize_rule_mode(prediction_issue_id),
        "front": list(ticket.front_numbers),
        "back": list(ticket.back_numbers),
        "front_rank": ticket.front_rank,
        "back_rank": ticket.back_rank,
        "base_back_top1": list(base_back_prediction.top1_pair),
        "feedback_back_top1": list(adjusted_back_prediction.top1_pair),
        "feedback_meta": adjusted_back_prediction.meta,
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
    workers = int(resolve_state_workers(config, default_value=1))
    base_cases = build_base_cases(pair_cfg, front_cfg)

    states_by_case_name: dict[str, list[object]] = {}
    for base_case in base_cases:
        base_case_name = str(base_case["name"])
        states_by_case_name[base_case_name] = build_front_back_issue_states(
            draws=draws,
            source_hash=source_hash,
            min_train_draws=int(min_train_draws),
            pair_cfg=dict(base_case["pair_cfg"]),
            front_cfg=dict(base_case["front_cfg"]),
            max_front_count=1,
            max_back_count=1,
            cache_dir=paths.processed_dir / "state_cache",
            cache_name=f"back_top1_feedback_search_{base_case_name}",
            enable_cache=bool(config.get("backtest.state_cache_enabled", True)),
            workers=int(workers),
        )

    feedback_windows = [0, 10, 20]
    pair_fail_penalties = [0.0, 0.5]
    number_false_penalties = [0.0, 0.04, 0.08]
    pair_missed_boosts = [0.0, 0.08]
    number_missed_boosts = [0.0, 0.02, 0.04]
    repeat_fail_penalties = [0.0, 0.3]

    case_rows: list[dict[str, object]] = []
    best_case_payload: dict[str, object] | None = None

    for base_case in base_cases:
        base_case_name = str(base_case["name"])
        states = states_by_case_name[base_case_name]
        for feedback_window in feedback_windows:
            for pair_fail_penalty in pair_fail_penalties:
                for number_false_penalty in number_false_penalties:
                    for pair_missed_boost in pair_missed_boosts:
                        for number_missed_boost in number_missed_boosts:
                            for repeat_fail_penalty in repeat_fail_penalties:
                                if feedback_window == 0:
                                    if (
                                        pair_fail_penalty > 0
                                        or number_false_penalty > 0
                                        or pair_missed_boost > 0
                                        or number_missed_boost > 0
                                        or repeat_fail_penalty > 0
                                    ):
                                        continue
                                elif (
                                    pair_fail_penalty <= 0
                                    and number_false_penalty <= 0
                                    and pair_missed_boost <= 0
                                    and number_missed_boost <= 0
                                    and repeat_fail_penalty <= 0
                                ):
                                    continue
                                feedback_cfg = {
                                    "feedback_window": int(feedback_window),
                                    "pair_fail_penalty": float(pair_fail_penalty),
                                    "number_false_penalty": float(number_false_penalty),
                                    "pair_missed_boost": float(pair_missed_boost),
                                    "number_missed_boost": float(number_missed_boost),
                                    "repeat_fail_penalty": float(repeat_fail_penalty),
                                }
                                case_name = (
                                    f"{base_case_name}_fb{int(feedback_window)}"
                                    f"_p{pair_fail_penalty:.2f}_n{number_false_penalty:.2f}"
                                    f"_pm{pair_missed_boost:.2f}_nm{number_missed_boost:.2f}"
                                    f"_r{repeat_fail_penalty:.2f}"
                                )
                                result = evaluate_feedback_case(
                                    case_name=case_name,
                                    base_case_name=base_case_name,
                                    states=states,
                                    feedback_cfg=feedback_cfg,
                                    back_weight=3.0,
                                )
                                finance = dict(result["finance_summary"])
                                row = {
                                    "case_name": case_name,
                                    "base_case_name": base_case_name,
                                    "feedback_cfg": feedback_cfg,
                                    "total_back_atomic_hit_count": float(result["strategy_summary"]["total_back_atomic_hit_count"]),
                                    "total_back_full_hit_count": float(result["strategy_summary"]["total_back_full_hit_count"]),
                                    "total_front_hit_count": float(result["strategy_summary"]["total_front_hit_count"]),
                                    "avg_back_atomic_hits_per_issue": float(result["strategy_summary"]["avg_back_atomic_hits_per_issue"]),
                                    "back_full_cover_rate": float(result["strategy_summary"]["back_full_cover_rate"]),
                                    "total_profit": float(finance["total_profit"]),
                                    "roi": float(finance["roi"]),
                                    "recent10": recent_summary(result["issue_rows"], 10),
                                    "recent30": recent_summary(result["issue_rows"], 30),
                                    "recent100": recent_summary(result["issue_rows"], 100),
                                }
                                row["selection_key"] = list(selection_key(row))
                                case_rows.append(row)
                                if best_case_payload is None or selection_key(row) > selection_key(best_case_payload["case"]):
                                    best_case_payload = {
                                        "case": row,
                                        "result": result,
                                        "base_case": dict(base_case),
                                    }

    case_rows.sort(key=selection_key, reverse=True)

    random_totals = _simulate_random_totals(
        issue_count=len(best_case_payload["result"]["issue_rows"]),
        pool_size=1,
        simulations=3000,
        seed=int(config.get("backtest.random_seed", 42)),
        issue_sample_count=4096,
        back_weight=3.0,
    )
    best_case = dict(best_case_payload["case"])
    best_case["random_compare"] = {
        "total_back_atomic_hit_count": {
            "strategy": float(best_case["total_back_atomic_hit_count"]),
            "random_mean": _distribution_summary(random_totals["total_back_atomic_hit_count"])["mean"],
            "p_value_random_ge_strategy": _p_value_random_ge(
                random_totals["total_back_atomic_hit_count"],
                float(best_case["total_back_atomic_hit_count"]),
            ),
        },
        "total_back_full_hit_count": {
            "strategy": float(best_case["total_back_full_hit_count"]),
            "random_mean": _distribution_summary(random_totals["total_back_full_hit_count"])["mean"],
            "p_value_random_ge_strategy": _p_value_random_ge(
                random_totals["total_back_full_hit_count"],
                float(best_case["total_back_full_hit_count"]),
            ),
        },
    }
    best_case["recent30_false_snapshot"] = false_snapshot(best_case_payload["result"]["issue_rows"], 30)
    best_case["recent10_false_snapshot"] = false_snapshot(best_case_payload["result"]["issue_rows"], 10)

    prediction = build_next_prediction(
        draws=draws,
        pair_cfg=dict(best_case_payload["base_case"]["pair_cfg"]),
        front_cfg=dict(best_case_payload["base_case"]["front_cfg"]),
        feedback_cfg=dict(best_case["feedback_cfg"]),
        issue_rows=list(best_case_payload["result"]["issue_rows"]),
    )

    payload = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "source_file": str(source_path),
        "source_hash": source_hash,
        "issue_count": len(best_case_payload["result"]["issue_rows"]),
        "search_goal": "back_top1_recent_false_positive_suppression",
        "base_case_count": len(base_cases),
        "case_count": len(case_rows),
        "best_case": best_case,
        "case_table": case_rows,
        "prediction": prediction,
    }

    report_root = paths.reports_dir / "back_top1_feedback_search"
    report_root.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_path = report_root / f"back_top1_feedback_search_{timestamp}.json"
    latest_path = report_root / "back_top1_feedback_search_latest.json"
    run_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    latest_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    prediction_path = (
        paths.reports_dir / "predictions" / f"predict_{prediction['prediction_issue_id']}_back_top1_feedback_best.json"
    )
    prediction_path.write_text(
        json.dumps(
            {
                "created_at": payload["created_at"],
                "prediction_issue_id": prediction["prediction_issue_id"],
                "best_case_name": best_case["case_name"],
                "base_case_name": best_case["base_case_name"],
                "feedback_cfg": best_case["feedback_cfg"],
                "ticket1": {
                    "front": prediction["front"],
                    "back": prediction["back"],
                    "front_rank": prediction["front_rank"],
                    "back_rank": prediction["back_rank"],
                },
                "base_back_top1": prediction["base_back_top1"],
                "feedback_back_top1": prediction["feedback_back_top1"],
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
