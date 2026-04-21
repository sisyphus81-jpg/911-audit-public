from __future__ import annotations

import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.run_back_top1_feedback_search import build_base_cases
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
from src.dlt_back.metrics import back_hit_count, infer_prize_rule_mode
from src.dlt_back.models import (
    apply_pair_feedback_prediction,
    predict_front_dirichlet,
    predict_pair_dirichlet,
    predict_pair_ordered_chain,
)
from src.dlt_back.types import FullTicket, ModelPrediction, Pair
from src.utils import AppConfig, PathManager, setup_logging


CandidateName = str


def _normalize_pair(values: list[int] | tuple[int, int]) -> Pair:
    return tuple(sorted(int(item) for item in values))  # type: ignore[return-value]


def _load_feedback_candidate_configs() -> dict[str, dict[str, object]]:
    payload = json.loads(
        (ROOT_DIR / "data" / "reports" / "back_top1_feedback_pool" / "back_top1_feedback_pool_latest.json").read_text(
            encoding="utf-8"
        )
    )
    configs = dict(payload["candidate_configs"])
    return {
        "recent_best": {
            "base_case_name": str(configs["recent_best"]["base_case_name"]),
            "feedback_cfg": dict(configs["recent_best"]["feedback_cfg"]),
        },
        "history_best": {
            "base_case_name": str(configs["history_best"]["base_case_name"]),
            "feedback_cfg": dict(configs["history_best"]["feedback_cfg"]),
        },
    }


def _load_ordered_params() -> dict[str, object]:
    payload = json.loads(
        (
            ROOT_DIR
            / "data"
            / "reports"
            / "back_top1_ordered_chain_search"
            / "back_top1_ordered_chain_search_latest.json"
        ).read_text(encoding="utf-8")
    )
    return dict(payload["best_case"]["params"])


def _recent_sum(history: list[dict[str, object]], key: str, recent_n: int) -> float:
    rows = history[-recent_n:] if recent_n > 0 else history
    return float(sum(float(row.get(key, 0.0)) for row in rows))


def _recent_avg(history: list[dict[str, object]], key: str, recent_n: int) -> float:
    rows = history[-recent_n:] if recent_n > 0 else history
    if not rows:
        return 0.0
    return float(sum(float(row.get(key, 0.0)) for row in rows) / len(rows))


def _exact_fail_streak(history: list[dict[str, object]]) -> int:
    streak = 0
    for row in reversed(history):
        if int(row["exact"]) > 0:
            break
        streak += 1
    return streak


def _same_pair_fail_streak(history: list[dict[str, object]], pair: Pair) -> int:
    streak = 0
    for row in reversed(history):
        if _normalize_pair(row["pred_pair"]) != pair:
            break
        if int(row["exact"]) > 0:
            break
        streak += 1
    return streak


def _pair_repeat_count(history: list[dict[str, object]], pair: Pair, recent_n: int) -> int:
    rows = history[-recent_n:] if recent_n > 0 else history
    return sum(1 for row in rows if _normalize_pair(row["pred_pair"]) == pair)


def _number_repeat_count(history: list[dict[str, object]], pair: Pair, recent_n: int) -> int:
    pair_set = set(pair)
    rows = history[-recent_n:] if recent_n > 0 else history
    return sum(len(pair_set & set(_normalize_pair(row["pred_pair"]))) for row in rows)


def _feedback_false_weight(prediction: ModelPrediction, pair: Pair) -> tuple[float, float]:
    false_numbers = {
        int(item["number"]): float(item["count"])
        for item in list(prediction.meta.get("top_false_numbers", []))
        if isinstance(item, dict) and item.get("number") is not None
    }
    false_pairs = {
        _normalize_pair(item["pair"]): float(item["count"])
        for item in list(prediction.meta.get("top_false_pairs", []))
        if isinstance(item, dict) and isinstance(item.get("pair"), list)
    }
    return (
        float(false_numbers.get(pair[0], 0.0) + false_numbers.get(pair[1], 0.0)),
        float(false_pairs.get(pair, 0.0)),
    )


def _top_scores(prediction: ModelPrediction) -> tuple[float, float, float]:
    topk = list(prediction.topk_pairs)
    if not topk:
        return 0.0, 0.0, 0.0
    top1 = float(topk[0].score)
    top2 = float(topk[1].score) if len(topk) > 1 else 0.0
    top5_mass = float(sum(item.score for item in topk[:5]))
    return top1, top2, top5_mass


def _candidate_feature_row(
    *,
    candidate_name: CandidateName,
    prediction: ModelPrediction,
    base_prediction: ModelPrediction | None,
    issue_predictions: dict[CandidateName, ModelPrediction],
    candidate_histories: dict[CandidateName, list[dict[str, object]]],
) -> list[float]:
    pair = _normalize_pair(prediction.top1_pair)
    pred_set = set(pair)
    history = candidate_histories[candidate_name]
    top1_score, top2_score, top5_mass = _top_scores(prediction)
    number_score_sum = float(prediction.number_scores.get(pair[0], 0.0) + prediction.number_scores.get(pair[1], 0.0))
    exact10 = _recent_sum(history, "exact", 10)
    exact30 = _recent_sum(history, "exact", 30)
    exact100 = _recent_sum(history, "exact", 100)
    atomic10 = _recent_sum(history, "atomic", 10)
    atomic30 = _recent_sum(history, "atomic", 30)
    atomic100 = _recent_sum(history, "atomic", 100)
    score10 = _recent_avg(history, "score_target", 10)
    score30 = _recent_avg(history, "score_target", 30)
    score100 = _recent_avg(history, "score_target", 100)
    fail_streak = float(_exact_fail_streak(history))
    same_pair_fail_streak = float(_same_pair_fail_streak(history, pair))
    pair_repeat10 = float(_pair_repeat_count(history, pair, 10))
    pair_repeat30 = float(_pair_repeat_count(history, pair, 30))
    number_repeat10 = float(_number_repeat_count(history, pair, 10))
    number_repeat30 = float(_number_repeat_count(history, pair, 30))
    agreement_count = 0.0
    overlap_sum = 0.0
    for other_name, other_prediction in issue_predictions.items():
        if other_name == candidate_name:
            continue
        other_pair = _normalize_pair(other_prediction.top1_pair)
        if other_pair == pair:
            agreement_count += 1.0
        overlap_sum += float(len(pred_set & set(other_pair)))
    changed_from_base = 0.0
    base_overlap = 0.0
    if base_prediction is not None:
        base_pair = _normalize_pair(base_prediction.top1_pair)
        changed_from_base = 1.0 if base_pair != pair else 0.0
        base_overlap = float(len(pred_set & set(base_pair)))
    false_number_weight, false_pair_weight = _feedback_false_weight(prediction, pair)
    ordered_support = float(prediction.meta.get("ordered_history_count", 0.0))
    ordered_blend = float(prediction.meta.get("effective_ordered_blend", 0.0))

    row: list[float] = [
        1.0 if candidate_name == "recent_best" else 0.0,
        1.0 if candidate_name == "history_best" else 0.0,
        1.0 if candidate_name == "ordered_best" else 0.0,
        float(pair[0]),
        float(pair[1]),
        top1_score,
        top2_score,
        float(top1_score - top2_score),
        top5_mass,
        number_score_sum,
        exact10,
        exact30,
        exact100,
        atomic10,
        atomic30,
        atomic100,
        score10,
        score30,
        score100,
        fail_streak,
        same_pair_fail_streak,
        pair_repeat10,
        pair_repeat30,
        number_repeat10,
        number_repeat30,
        agreement_count,
        overlap_sum,
        changed_from_base,
        base_overlap,
        false_number_weight,
        false_pair_weight,
        ordered_support,
        ordered_blend,
    ]
    for number in range(1, 13):
        row.append(1.0 if number in pred_set else 0.0)
    return row


def _fallback_choose(
    issue_predictions: dict[CandidateName, ModelPrediction],
    candidate_histories: dict[CandidateName, list[dict[str, object]]],
    *,
    lookback: int,
    min_history: int,
    fallback_name: CandidateName,
) -> tuple[CandidateName, dict[str, float]]:
    scores: dict[str, float] = {}
    for candidate_name in issue_predictions:
        history = candidate_histories[candidate_name]
        recent = history[-int(lookback) :]
        if len(recent) < int(min_history):
            scores[candidate_name] = -1e12 if candidate_name != fallback_name else -1e9
            continue
        scores[candidate_name] = float(sum(float(row["score_target"]) for row in recent) / len(recent))
    return max(scores.items(), key=lambda item: item[1])[0], scores


def _build_candidate_predictions(
    *,
    history_draws,
    front_history,
    base_cases_by_name: dict[str, dict[str, object]],
    feedback_configs: dict[str, dict[str, object]],
    ordered_params: dict[str, object],
    feedback_histories: dict[str, list[dict[str, object]]],
) -> tuple[dict[CandidateName, dict[str, object]], ModelPrediction]:
    predictions: dict[CandidateName, dict[str, object]] = {}
    for candidate_name in ("recent_best", "history_best"):
        base_case = dict(base_cases_by_name[str(feedback_configs[candidate_name]["base_case_name"])])
        base_prediction = predict_pair_dirichlet(
            [draw.back_numbers for draw in history_draws],
            window=int(base_case["pair_cfg"].get("window", 300)),
            decay=float(base_case["pair_cfg"].get("decay", 0.01)),
            gamma=float(base_case["pair_cfg"].get("gamma", 1.0)),
            topk=5,
            recency_layers=base_case["pair_cfg"].get("recency_layers"),
        )
        final_prediction = apply_pair_feedback_prediction(
            base_prediction,
            recent_rows=feedback_histories[candidate_name],
            **dict(feedback_configs[candidate_name]["feedback_cfg"]),
        )
        predictions[candidate_name] = {
            "base_prediction": base_prediction,
            "prediction": final_prediction,
        }

    ordered_prediction = predict_pair_ordered_chain(
        history_draws,
        window=int(ordered_params["main_window"]),
        decay=float(ordered_params["decay"]),
        gamma=float(ordered_params["gamma"]),
        first_alpha=float(ordered_params["first_alpha"]),
        second_alpha=float(ordered_params["second_alpha"]),
        transition_alpha=float(ordered_params["transition_alpha"]),
        conditional_blend=float(ordered_params["conditional_blend"]),
        ordered_blend=float(ordered_params["ordered_blend"]),
        min_ordered_support=int(ordered_params["min_ordered_support"]),
        topk=5,
        recency_layers=list(ordered_params["recency_layers"]),
    )
    predictions["ordered_best"] = {
        "base_prediction": None,
        "prediction": ordered_prediction,
    }

    front_prediction = predict_front_dirichlet(
        front_history,
        window=int(base_cases_by_name[str(feedback_configs["history_best"]["base_case_name"])]["front_cfg"].get("window", 300)),
        decay=float(base_cases_by_name[str(feedback_configs["history_best"]["base_case_name"])]["front_cfg"].get("decay", 0.01)),
        alpha=float(base_cases_by_name[str(feedback_configs["history_best"]["base_case_name"])]["front_cfg"].get("alpha", 1.0)),
        gap_beta=float(base_cases_by_name[str(feedback_configs["history_best"]["base_case_name"])]["front_cfg"].get("gap_beta", 0.2)),
        number_pool_size=int(base_cases_by_name[str(feedback_configs["history_best"]["base_case_name"])]["front_cfg"].get("number_pool_size", 8)),
        topk=1,
        recency_layers=base_cases_by_name[str(feedback_configs["history_best"]["base_case_name"])]["front_cfg"].get("recency_layers"),
    )
    return predictions, front_prediction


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
    meta_min_history = 500
    retrain_every = 25
    fallback_lookback = 30
    fallback_min_history = 6
    score_weight_positive = 6.0
    model = HistGradientBoostingRegressor(
        loss="squared_error",
        learning_rate=0.05,
        max_depth=4,
        max_iter=160,
        min_samples_leaf=20,
        l2_regularization=0.2,
        random_state=int(config.get("backtest.random_seed", 42)),
    )

    pair_cfg = dict(config.get("backtest.pair", {}))
    front_cfg = dict(config.get("backtest.front", {}))
    base_cases_by_name = {
        case["name"]: case for case in build_base_cases(pair_cfg, front_cfg)
    }
    feedback_configs = _load_feedback_candidate_configs()
    ordered_params = _load_ordered_params()

    feedback_histories: dict[str, list[dict[str, object]]] = {
        "recent_best": [],
        "history_best": [],
    }
    candidate_histories: dict[str, list[dict[str, object]]] = {
        "recent_best": [],
        "history_best": [],
        "ordered_best": [],
    }
    feature_rows: list[list[float]] = []
    target_scores: list[float] = []
    sample_weights: list[float] = []
    chosen_counts: Counter[str] = Counter()
    issue_rows: list[dict[str, object]] = []
    totals = {name: 0.0 for name in METRIC_NAMES}
    payout_fallback_cache: dict[str, dict[str, float]] = {}
    last_fit_issue_index = -1
    fitted = False

    for issue_index in range(len(draws)):
        truth_draw = draws[issue_index]
        if issue_index < int(min_train_draws):
            continue

        history_draws = draws[:issue_index]
        front_history = [draw.front_numbers for draw in history_draws if len(draw.front_numbers) == 5]
        issue_candidate_predictions, front_prediction = _build_candidate_predictions(
            history_draws=history_draws,
            front_history=front_history,
            base_cases_by_name=base_cases_by_name,
            feedback_configs=feedback_configs,
            ordered_params=ordered_params,
            feedback_histories=feedback_histories,
        )
        raw_predictions = {
            name: payload["prediction"] for name, payload in issue_candidate_predictions.items()
        }

        current_feature_rows: dict[str, list[float]] = {}
        for candidate_name, payload in issue_candidate_predictions.items():
            current_feature_rows[candidate_name] = _candidate_feature_row(
                candidate_name=candidate_name,
                prediction=payload["prediction"],
                base_prediction=payload["base_prediction"],
                issue_predictions=raw_predictions,
                candidate_histories=candidate_histories,
            )

        if len(feature_rows) >= int(meta_min_history) * 3:
            if not fitted or (issue_index - last_fit_issue_index) >= int(retrain_every):
                X = np.asarray(feature_rows, dtype=np.float32)
                y = np.asarray(target_scores, dtype=np.float32)
                w = np.asarray(sample_weights, dtype=np.float32)
                model.fit(X, y, sample_weight=w)
                fitted = True
                last_fit_issue_index = issue_index

        model_scores: dict[str, float] = {}
        if fitted:
            pred_matrix = np.asarray(
                [current_feature_rows[name] for name in ("recent_best", "history_best", "ordered_best")],
                dtype=np.float32,
            )
            predicted_values = model.predict(pred_matrix)
            model_scores = {
                name: float(score)
                for name, score in zip(("recent_best", "history_best", "ordered_best"), predicted_values, strict=True)
            }
            chosen_case = max(model_scores.items(), key=lambda item: item[1])[0]
        else:
            chosen_case, model_scores = _fallback_choose(
                raw_predictions,
                candidate_histories,
                lookback=int(fallback_lookback),
                min_history=int(fallback_min_history),
                fallback_name="history_best",
            )

        chosen_counts.update([chosen_case])
        chosen_prediction = issue_candidate_predictions[chosen_case]["prediction"]
        ticket = FullTicket(
            front_numbers=front_prediction.top1_front,
            back_numbers=chosen_prediction.top1_pair,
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
        for metric_name in METRIC_NAMES:
            totals[metric_name] += float(issue_result[metric_name])

        issue_rows.append(
            {
                "issue_id": truth_draw.issue_id,
                "draw_date": truth_draw.draw_date,
                "truth_back": list(truth_draw.back_numbers),
                "truth_front": list(truth_draw.front_numbers),
                "chosen_case": chosen_case,
                "ticket_front": list(ticket.front_numbers),
                "ticket_back": list(ticket.back_numbers),
                "candidate_pairs": {
                    name: list(payload["prediction"].top1_pair) for name, payload in issue_candidate_predictions.items()
                },
                "judge_scores": model_scores,
                **issue_result,
            }
        )

        truth_pair = _normalize_pair(truth_draw.back_numbers)
        for candidate_name, payload in issue_candidate_predictions.items():
            pred_pair = _normalize_pair(payload["prediction"].top1_pair)
            atomic = int(len(set(pred_pair) & set(truth_pair)))
            exact = 1 if pred_pair == truth_pair else 0
            score_target = float(exact * 100 + atomic * 10)
            candidate_histories[candidate_name].append(
                {
                    "pred_pair": list(pred_pair),
                    "truth_pair": list(truth_pair),
                    "atomic": atomic,
                    "exact": exact,
                    "score_target": score_target,
                }
            )
            feature_rows.append(current_feature_rows[candidate_name])
            target_scores.append(score_target)
            sample_weights.append(float(score_weight_positive) if exact else 1.0)

        feedback_histories["recent_best"].append(
            {
                "truth_back": list(truth_pair),
                "pred_back": list(issue_candidate_predictions["recent_best"]["prediction"].top1_pair),
            }
        )
        feedback_histories["history_best"].append(
            {
                "truth_back": list(truth_pair),
                "pred_back": list(issue_candidate_predictions["history_best"]["prediction"].top1_pair),
            }
        )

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
    finance_summary = _summarize_finance(issue_rows)
    recent10 = {
        "back_full": float(sum(float(row["total_back_full_hit_count"]) for row in issue_rows[-10:])),
        "back_atomic": float(sum(float(row["total_back_atomic_hit_count"]) for row in issue_rows[-10:])),
    }
    recent30 = {
        "back_full": float(sum(float(row["total_back_full_hit_count"]) for row in issue_rows[-30:])),
        "back_atomic": float(sum(float(row["total_back_atomic_hit_count"]) for row in issue_rows[-30:])),
    }
    recent100 = {
        "back_full": float(sum(float(row["total_back_full_hit_count"]) for row in issue_rows[-100:])),
        "back_atomic": float(sum(float(row["total_back_atomic_hit_count"]) for row in issue_rows[-100:])),
    }

    random_totals = _simulate_random_totals(
        issue_count=len(issue_rows),
        pool_size=1,
        simulations=3000,
        seed=int(config.get("backtest.random_seed", 42)),
        issue_sample_count=4096,
        back_weight=3.0,
    )

    history_draws = list(draws)
    front_history = [draw.front_numbers for draw in draws if len(draw.front_numbers) == 5]
    next_candidate_predictions, next_front_prediction = _build_candidate_predictions(
        history_draws=history_draws,
        front_history=front_history,
        base_cases_by_name=base_cases_by_name,
        feedback_configs=feedback_configs,
        ordered_params=ordered_params,
        feedback_histories=feedback_histories,
    )
    next_raw_predictions = {
        name: payload["prediction"] for name, payload in next_candidate_predictions.items()
    }
    next_feature_rows = {
        candidate_name: _candidate_feature_row(
            candidate_name=candidate_name,
            prediction=payload["prediction"],
            base_prediction=payload["base_prediction"],
            issue_predictions=next_raw_predictions,
            candidate_histories=candidate_histories,
        )
        for candidate_name, payload in next_candidate_predictions.items()
    }
    if fitted:
        next_matrix = np.asarray(
            [next_feature_rows[name] for name in ("recent_best", "history_best", "ordered_best")],
            dtype=np.float32,
        )
        predicted_values = model.predict(next_matrix)
        next_scores = {
            name: float(score)
            for name, score in zip(("recent_best", "history_best", "ordered_best"), predicted_values, strict=True)
        }
        next_case = max(next_scores.items(), key=lambda item: item[1])[0]
    else:
        next_case, next_scores = _fallback_choose(
            next_raw_predictions,
            candidate_histories,
            lookback=int(fallback_lookback),
            min_history=int(fallback_min_history),
            fallback_name="history_best",
        )

    latest_issue_id = draws[-1].issue_id
    prediction_issue_id = str(int(latest_issue_id) + 1).zfill(len(latest_issue_id))

    payload = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "source_file": str(source_path),
        "source_hash": source_hash,
        "issue_count": len(issue_rows),
        "search_goal": "back_top1_meta_judge",
        "judge_model": {
            "type": "HistGradientBoostingRegressor",
            "meta_min_history": int(meta_min_history),
            "retrain_every": int(retrain_every),
            "fallback_lookback": int(fallback_lookback),
            "fallback_min_history": int(fallback_min_history),
            "score_weight_positive": float(score_weight_positive),
        },
        "strategy_summary": strategy_summary,
        "finance_summary": finance_summary,
        "recent10": recent10,
        "recent30": recent30,
        "recent100": recent100,
        "chosen_counts": dict(sorted(chosen_counts.items())),
        "random_compare": {
            "total_back_atomic_hit_count": {
                "strategy": float(strategy_summary["total_back_atomic_hit_count"]),
                "random_mean": _distribution_summary(random_totals["total_back_atomic_hit_count"])["mean"],
                "p_value_random_ge_strategy": _p_value_random_ge(
                    random_totals["total_back_atomic_hit_count"],
                    float(strategy_summary["total_back_atomic_hit_count"]),
                ),
            },
            "total_back_full_hit_count": {
                "strategy": float(strategy_summary["total_back_full_hit_count"]),
                "random_mean": _distribution_summary(random_totals["total_back_full_hit_count"])["mean"],
                "p_value_random_ge_strategy": _p_value_random_ge(
                    random_totals["total_back_full_hit_count"],
                    float(strategy_summary["total_back_full_hit_count"]),
                ),
            },
        },
        "prediction": {
            "prediction_issue_id": prediction_issue_id,
            "current_prize_rule_mode": infer_prize_rule_mode(prediction_issue_id),
            "chosen_case": next_case,
            "judge_scores": next_scores,
            "candidate_pairs": {
                name: list(payload["prediction"].top1_pair) for name, payload in next_candidate_predictions.items()
            },
            "ticket1": {
                "front": list(next_front_prediction.top1_front),
                "back": list(next_candidate_predictions[next_case]["prediction"].top1_pair),
            },
        },
    }

    report_root = paths.reports_dir / "back_top1_meta_judge"
    report_root.mkdir(parents=True, exist_ok=True)
    run_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_path = report_root / f"back_top1_meta_judge_{run_stamp}.json"
    latest_path = report_root / "back_top1_meta_judge_latest.json"
    rows_path = report_root / "back_top1_meta_judge_rows_latest.jsonl"
    run_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    latest_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    with rows_path.open("w", encoding="utf-8") as handle:
        for row in issue_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    prediction_path = paths.reports_dir / "predictions" / f"predict_{prediction_issue_id}_back_top1_meta_judge.json"
    prediction_path.write_text(
        json.dumps(payload["prediction"], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
