from __future__ import annotations

import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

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
from src.dlt_back.metrics import infer_prize_rule_mode
from src.dlt_back.types import FullTicket, ModelPrediction, Pair
from src.utils import AppConfig, PathManager, setup_logging


CandidateName = str
PAIR_RECENT_WINDOWS = (30, 80, 150, 300)
NUMBER_RECENT_WINDOWS = (10, 30, 80, 150)
ORDERED_RECENT_WINDOWS = (30, 80, 150)
HISTORY_RECENT_WINDOWS = (10, 30)
CANDIDATE_ORDER = ("recent_best", "history_best", "ordered_best")


def search_cases() -> list[dict[str, object]]:
    return [
        {
            "name": "pair_rerank_h400_w24_b0.10",
            "meta_min_issue_history": 400,
            "retrain_every": 25,
            "positive_weight": 24.0,
            "heuristic_blend": 0.10,
            "pool_topk": 5,
        },
        {
            "name": "pair_rerank_h400_w36_b0.15",
            "meta_min_issue_history": 400,
            "retrain_every": 25,
            "positive_weight": 36.0,
            "heuristic_blend": 0.15,
            "pool_topk": 5,
        },
        {
            "name": "pair_rerank_h600_w36_b0.20",
            "meta_min_issue_history": 600,
            "retrain_every": 25,
            "positive_weight": 36.0,
            "heuristic_blend": 0.20,
            "pool_topk": 5,
        },
        {
            "name": "pair_rerank_h600_w48_b0.00",
            "meta_min_issue_history": 600,
            "retrain_every": 25,
            "positive_weight": 48.0,
            "heuristic_blend": 0.00,
            "pool_topk": 5,
        },
    ]


def _recent_rows(rows: list[object], window: int) -> list[object]:
    if window <= 0:
        return rows
    return rows[-int(window) :]


def _rank_and_score(prediction: ModelPrediction, pair: Pair, pool_topk: int) -> tuple[float, float]:
    topk = list(prediction.topk_pairs[: int(pool_topk)])
    rank = float(int(pool_topk) + 1)
    for index, item in enumerate(topk, start=1):
        if _normalize_pair(item.pair) == pair:
            rank = float(index)
            break
    return rank, float(prediction.pair_scores.get(pair, 0.0))


def _meta_number_pair_weights(prediction: ModelPrediction, pair: Pair) -> tuple[float, float, float, float]:
    false_numbers = {
        int(item["number"]): float(item["count"])
        for item in list(prediction.meta.get("top_false_numbers", []))
        if isinstance(item, dict) and item.get("number") is not None
    }
    missed_numbers = {
        int(item["number"]): float(item["count"])
        for item in list(prediction.meta.get("top_missed_numbers", []))
        if isinstance(item, dict) and item.get("number") is not None
    }
    false_pairs = {
        _normalize_pair(item["pair"]): float(item["count"])
        for item in list(prediction.meta.get("top_false_pairs", []))
        if isinstance(item, dict) and isinstance(item.get("pair"), list)
    }
    missed_pairs = {
        _normalize_pair(item["pair"]): float(item["count"])
        for item in list(prediction.meta.get("top_missed_pairs", []))
        if isinstance(item, dict) and isinstance(item.get("pair"), list)
    }
    return (
        float(false_numbers.get(pair[0], 0.0) + false_numbers.get(pair[1], 0.0)),
        float(missed_numbers.get(pair[0], 0.0) + missed_numbers.get(pair[1], 0.0)),
        float(false_pairs.get(pair, 0.0)),
        float(missed_pairs.get(pair, 0.0)),
    )


def _collect_candidate_pairs(
    issue_candidate_predictions: dict[CandidateName, dict[str, object]],
    *,
    pool_topk: int,
) -> dict[Pair, dict[str, object]]:
    pool: dict[Pair, dict[str, object]] = {}
    for candidate_name, payload in issue_candidate_predictions.items():
        prediction = payload["prediction"]
        for rank, item in enumerate(prediction.topk_pairs[: int(pool_topk)], start=1):
            pair = _normalize_pair(item.pair)
            entry = pool.setdefault(pair, {"by_candidate": {}})
            entry["by_candidate"][candidate_name] = {
                "rank": int(rank),
                "score": float(item.score),
            }
    return pool


def _pair_truth_features(history_draws, pair: Pair) -> dict[str, float]:
    pair_set = set(pair)
    features: dict[str, float] = {}
    pair_gap = float(len(history_draws) + 1)
    first_gap = float(len(history_draws) + 1)
    second_gap = float(len(history_draws) + 1)

    for age, draw in enumerate(reversed(history_draws), start=1):
        truth_pair = _normalize_pair(draw.back_numbers)
        truth_set = set(truth_pair)
        if pair_gap > len(history_draws) and truth_pair == pair:
            pair_gap = float(age)
        if first_gap > len(history_draws) and pair[0] in truth_set:
            first_gap = float(age)
        if second_gap > len(history_draws) and pair[1] in truth_set:
            second_gap = float(age)
        if pair_gap <= len(history_draws) and first_gap <= len(history_draws) and second_gap <= len(history_draws):
            break

    features["truth_pair_gap"] = pair_gap
    features["truth_first_gap"] = first_gap
    features["truth_second_gap"] = second_gap

    for window in PAIR_RECENT_WINDOWS:
        rows = _recent_rows(history_draws, window)
        exact_count = 0.0
        atomic_sum = 0.0
        for draw in rows:
            truth_pair = _normalize_pair(draw.back_numbers)
            truth_set = set(truth_pair)
            exact_count += float(truth_pair == pair)
            atomic_sum += float(len(pair_set & truth_set))
        features[f"truth_pair_exact_{window}"] = exact_count
        features[f"truth_pair_atomic_{window}"] = atomic_sum

    for window in NUMBER_RECENT_WINDOWS:
        rows = _recent_rows(history_draws, window)
        first_count = 0.0
        second_count = 0.0
        both_count = 0.0
        for draw in rows:
            truth_set = set(_normalize_pair(draw.back_numbers))
            first_count += float(pair[0] in truth_set)
            second_count += float(pair[1] in truth_set)
            both_count += float(pair_set <= truth_set)
        features[f"truth_first_count_{window}"] = first_count
        features[f"truth_second_count_{window}"] = second_count
        features[f"truth_both_count_{window}"] = both_count

    for window in ORDERED_RECENT_WINDOWS:
        rows = _recent_rows(history_draws, window)
        forward = 0.0
        reverse = 0.0
        first_as_first = 0.0
        first_as_second = 0.0
        second_as_first = 0.0
        second_as_second = 0.0
        ordered_count = 0.0
        for draw in rows:
            if not draw.has_true_back_order or len(draw.back_order) != 2:
                continue
            ordered_count += 1.0
            first_number = int(draw.back_order[0])
            second_number = int(draw.back_order[1])
            forward += float(first_number == pair[0] and second_number == pair[1])
            reverse += float(first_number == pair[1] and second_number == pair[0])
            first_as_first += float(first_number == pair[0])
            first_as_second += float(second_number == pair[0])
            second_as_first += float(first_number == pair[1])
            second_as_second += float(second_number == pair[1])
        features[f"ordered_forward_{window}"] = forward
        features[f"ordered_reverse_{window}"] = reverse
        features[f"ordered_first_as_first_{window}"] = first_as_first
        features[f"ordered_first_as_second_{window}"] = first_as_second
        features[f"ordered_second_as_first_{window}"] = second_as_first
        features[f"ordered_second_as_second_{window}"] = second_as_second
        features[f"ordered_sample_count_{window}"] = ordered_count

    return features


def _candidate_pair_history_features(
    candidate_histories: dict[CandidateName, list[dict[str, object]]],
    pair: Pair,
) -> dict[str, float]:
    features: dict[str, float] = {}
    for candidate_name, history in candidate_histories.items():
        fail_streak = 0.0
        for row in reversed(history):
            if _normalize_pair(row["pred_pair"]) != pair:
                break
            if int(row["exact"]) > 0:
                break
            fail_streak += 1.0
        features[f"{candidate_name}_repeat_fail_streak"] = fail_streak
        for window in HISTORY_RECENT_WINDOWS:
            rows = _recent_rows(history, window)
            pred_count = 0.0
            exact_sum = 0.0
            atomic_sum = 0.0
            for row in rows:
                if _normalize_pair(row["pred_pair"]) != pair:
                    continue
                pred_count += 1.0
                exact_sum += float(row["exact"])
                atomic_sum += float(row["atomic"])
            features[f"{candidate_name}_pred_count_{window}"] = pred_count
            features[f"{candidate_name}_pred_exact_{window}"] = exact_sum
            features[f"{candidate_name}_pred_atomic_{window}"] = atomic_sum
    return features


def _build_pair_feature_row(
    *,
    pair: Pair,
    issue_candidate_predictions: dict[CandidateName, dict[str, object]],
    candidate_histories: dict[CandidateName, list[dict[str, object]]],
    history_draws,
    pool_topk: int,
) -> tuple[list[float], dict[str, float]]:
    support_count = 0.0
    top1_votes = 0.0
    top3_votes = 0.0
    rr_sum = 0.0
    score_sum = 0.0
    score_max = 0.0
    score_min = 1.0
    heuristic_penalty = 0.0
    heuristic_bonus = 0.0
    per_candidate_features: list[float] = []

    for candidate_name in CANDIDATE_ORDER:
        payload = issue_candidate_predictions[candidate_name]
        prediction: ModelPrediction = payload["prediction"]
        rank, score = _rank_and_score(prediction, pair, pool_topk)
        present = 1.0 if rank <= float(pool_topk) else 0.0
        support_count += present
        top1_votes += float(rank == 1.0)
        top3_votes += float(rank <= 3.0)
        if present:
            rr_sum += 1.0 / rank
        score_sum += score
        score_max = max(score_max, score)
        score_min = min(score_min, score)
        number_sum = float(prediction.number_scores.get(pair[0], 0.0) + prediction.number_scores.get(pair[1], 0.0))
        false_num, missed_num, false_pair, missed_pair = _meta_number_pair_weights(prediction, pair)
        heuristic_penalty += false_num + false_pair
        heuristic_bonus += missed_num + missed_pair
        per_candidate_features.extend(
            [
                present,
                0.0 if not present else rank,
                score,
                number_sum,
                float(rank == 1.0),
                false_num,
                missed_num,
                false_pair,
                missed_pair,
            ]
        )

    if score_min > score_max:
        score_min = 0.0
    ordered_prediction = issue_candidate_predictions["ordered_best"]["prediction"]
    ordered_meta = dict(ordered_prediction.meta)
    truth_features = _pair_truth_features(history_draws, pair)
    pred_history_features = _candidate_pair_history_features(candidate_histories, pair)

    feature_values: list[float] = [
        float(pair[0]),
        float(pair[1]),
        float(pair[0] + pair[1]),
        float(pair[1] - pair[0]),
        support_count,
        top1_votes,
        top3_votes,
        rr_sum,
        score_sum,
        score_max,
        score_min,
        float(score_max - score_min),
        float(ordered_prediction.pair_scores.get(pair, 0.0)),
        float(ordered_meta.get("ordered_history_count", 0.0)),
        float(ordered_meta.get("effective_ordered_blend", 0.0)),
    ]
    feature_values.extend(per_candidate_features)
    feature_values.extend(float(truth_features[key]) for key in sorted(truth_features))
    feature_values.extend(float(pred_history_features[key]) for key in sorted(pred_history_features))

    heuristic_score = (
        score_sum
        + 0.03 * rr_sum
        + 0.01 * support_count
        + 0.006 * float(truth_features["truth_pair_exact_300"])
        + 0.002 * float(truth_features["truth_pair_atomic_80"])
        + 0.01 * float(truth_features["ordered_forward_80"] + truth_features["ordered_reverse_80"])
        - 0.01 * heuristic_penalty
        + 0.006 * heuristic_bonus
    )
    meta = {
        "support_count": support_count,
        "top1_votes": top1_votes,
        "rr_sum": rr_sum,
        "score_sum": score_sum,
        "heuristic_score": heuristic_score,
    }
    return feature_values, meta


def _recent_block(issue_rows: list[dict[str, object]], recent_n: int) -> dict[str, float]:
    rows = issue_rows[-recent_n:] if recent_n > 0 else issue_rows
    return {
        "back_atomic": float(sum(float(row["total_back_atomic_hit_count"]) for row in rows)),
        "back_full": float(sum(float(row["total_back_full_hit_count"]) for row in rows)),
        "profit": round(float(sum(float(row["ticket_profit"]) for row in rows)), 2),
        "truth_in_pool": float(sum(float(row["truth_in_pool"]) for row in rows)),
    }


def _case_key(summary: dict[str, object]) -> tuple[float, ...]:
    recent100 = dict(summary["recent100"])
    recent30 = dict(summary["recent30"])
    recent10 = dict(summary["recent10"])
    return (
        float(summary["total_back_full_hit_count"]),
        float(recent100["back_full"]),
        float(recent30["back_full"]),
        float(recent10["back_full"]),
        float(summary["total_profit"]),
    )


def _evaluate_case(
    *,
    case_cfg: dict[str, object],
    draws,
    min_train_draws: int,
    base_cases_by_name: dict[str, dict[str, object]],
    feedback_configs: dict[str, dict[str, object]],
    ordered_params: dict[str, object],
    seed: int,
) -> dict[str, object]:
    model = HistGradientBoostingClassifier(
        loss="log_loss",
        learning_rate=0.05,
        max_depth=5,
        max_iter=220,
        min_samples_leaf=20,
        l2_regularization=0.2,
        random_state=int(seed),
    )
    pool_topk = int(case_cfg["pool_topk"])
    meta_min_issue_history = int(case_cfg["meta_min_issue_history"])
    retrain_every = int(case_cfg["retrain_every"])
    positive_weight = float(case_cfg["positive_weight"])
    heuristic_blend = float(case_cfg["heuristic_blend"])

    feedback_histories: dict[str, list[dict[str, object]]] = {
        "recent_best": [],
        "history_best": [],
    }
    candidate_histories: dict[str, list[dict[str, object]]] = {
        "recent_best": [],
        "history_best": [],
        "ordered_best": [],
    }
    train_rows: list[list[float]] = []
    train_targets: list[int] = []
    train_weights: list[float] = []
    issue_rows: list[dict[str, object]] = []
    totals = {name: 0.0 for name in METRIC_NAMES}
    payout_fallback_cache: dict[str, dict[str, float]] = {}
    last_fit_issue_index = -1
    fitted = False
    truth_in_pool_count = 0.0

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
        pair_pool = _collect_candidate_pairs(issue_candidate_predictions, pool_topk=pool_topk)
        truth_pair = _normalize_pair(truth_draw.back_numbers)
        truth_in_pool = float(truth_pair in pair_pool)
        truth_in_pool_count += truth_in_pool

        pair_feature_rows: list[list[float]] = []
        pair_feature_meta: list[dict[str, float]] = []
        pair_candidates: list[Pair] = []
        for pair in sorted(pair_pool):
            feature_row, feature_meta = _build_pair_feature_row(
                pair=pair,
                issue_candidate_predictions=issue_candidate_predictions,
                candidate_histories=candidate_histories,
                history_draws=history_draws,
                pool_topk=pool_topk,
            )
            pair_candidates.append(pair)
            pair_feature_rows.append(feature_row)
            pair_feature_meta.append(feature_meta)

        if issue_index >= (int(min_train_draws) + meta_min_issue_history) and sum(train_targets) > 0:
            if not fitted or (issue_index - last_fit_issue_index) >= retrain_every:
                X = np.asarray(train_rows, dtype=np.float32)
                y = np.asarray(train_targets, dtype=np.int8)
                w = np.asarray(train_weights, dtype=np.float32)
                if len(np.unique(y)) > 1:
                    model.fit(X, y, sample_weight=w)
                    fitted = True
                    last_fit_issue_index = issue_index

        model_scores: list[float] = []
        if fitted:
            probs = model.predict_proba(np.asarray(pair_feature_rows, dtype=np.float32))[:, 1]
            model_scores = [float(value) for value in probs]
        else:
            model_scores = [0.0 for _ in pair_feature_rows]

        final_scores = [
            float(model_scores[index] + heuristic_blend * pair_feature_meta[index]["heuristic_score"])
            for index in range(len(pair_candidates))
        ]
        chosen_index = int(np.argmax(np.asarray(final_scores, dtype=np.float32)))
        chosen_pair = pair_candidates[chosen_index]

        ticket = FullTicket(
            front_numbers=front_prediction.top1_front,
            back_numbers=chosen_pair,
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
                "truth_back": list(truth_pair),
                "truth_front": list(truth_draw.front_numbers),
                "ticket_front": list(ticket.front_numbers),
                "ticket_back": list(ticket.back_numbers),
                "truth_in_pool": truth_in_pool,
                "pool_size": len(pair_candidates),
                "pool_pairs": [list(pair) for pair in pair_candidates],
                "pool_top1_candidates": {
                    name: list(issue_candidate_predictions[name]["prediction"].top1_pair) for name in CANDIDATE_ORDER
                },
                "selected_score": final_scores[chosen_index],
                "selected_model_score": model_scores[chosen_index],
                "selected_heuristic_score": pair_feature_meta[chosen_index]["heuristic_score"],
                **issue_result,
            }
        )

        for candidate_name, payload in issue_candidate_predictions.items():
            pred_pair = _normalize_pair(payload["prediction"].top1_pair)
            atomic = int(len(set(pred_pair) & set(truth_pair)))
            exact = int(pred_pair == truth_pair)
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
            if candidate_name in feedback_histories:
                feedback_histories[candidate_name].append(
                    {
                        "truth_back": list(truth_pair),
                        "pred_back": list(pred_pair),
                    }
                )

        for pair_index, pair in enumerate(pair_candidates):
            exact = int(pair == truth_pair)
            train_rows.append(pair_feature_rows[pair_index])
            train_targets.append(exact)
            train_weights.append(float(positive_weight) if exact else 1.0)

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
    strategy_summary["truth_in_pool_count"] = float(truth_in_pool_count)
    strategy_summary["truth_in_pool_rate"] = round(float(truth_in_pool_count) / max(1, len(issue_rows)), 6)
    strategy_summary["rerank_success_rate_when_truth_in_pool"] = round(
        float(totals["total_back_full_hit_count"]) / max(1.0, float(truth_in_pool_count)),
        6,
    )
    finance_summary = _summarize_finance(issue_rows)
    return {
        "case_name": str(case_cfg["name"]),
        "params": dict(case_cfg),
        "strategy_summary": strategy_summary,
        "finance_summary": finance_summary,
        "recent10": _recent_block(issue_rows, 10),
        "recent30": _recent_block(issue_rows, 30),
        "recent100": _recent_block(issue_rows, 100),
        "issue_rows": issue_rows,
    }


def _build_next_prediction(
    *,
    draws,
    case_cfg: dict[str, object],
    base_cases_by_name: dict[str, dict[str, object]],
    feedback_configs: dict[str, dict[str, object]],
    ordered_params: dict[str, object],
    backtest_issue_rows: list[dict[str, object]],
) -> dict[str, object]:
    feedback_histories: dict[str, list[dict[str, object]]] = {
        "recent_best": [],
        "history_best": [],
    }
    candidate_histories: dict[str, list[dict[str, object]]] = {
        "recent_best": [],
        "history_best": [],
        "ordered_best": [],
    }
    train_rows: list[list[float]] = []
    train_targets: list[int] = []
    train_weights: list[float] = []
    pool_topk = int(case_cfg["pool_topk"])
    positive_weight = float(case_cfg["positive_weight"])
    heuristic_blend = float(case_cfg["heuristic_blend"])
    meta_min_issue_history = int(case_cfg["meta_min_issue_history"])

    for issue_index, row in enumerate(backtest_issue_rows, start=1):
        truth_pair = _normalize_pair(row["truth_back"])
        history_draws = draws[: int(draws.index(next(draw for draw in draws if draw.issue_id == row["issue_id"])))]
        front_history = [draw.front_numbers for draw in history_draws if len(draw.front_numbers) == 5]
        issue_candidate_predictions, _ = _build_candidate_predictions(
            history_draws=history_draws,
            front_history=front_history,
            base_cases_by_name=base_cases_by_name,
            feedback_configs=feedback_configs,
            ordered_params=ordered_params,
            feedback_histories=feedback_histories,
        )
        pair_pool = _collect_candidate_pairs(issue_candidate_predictions, pool_topk=pool_topk)
        for pair in sorted(pair_pool):
            feature_row, _ = _build_pair_feature_row(
                pair=pair,
                issue_candidate_predictions=issue_candidate_predictions,
                candidate_histories=candidate_histories,
                history_draws=history_draws,
                pool_topk=pool_topk,
            )
            train_rows.append(feature_row)
            train_targets.append(int(pair == truth_pair))
            train_weights.append(float(positive_weight) if pair == truth_pair else 1.0)

        for candidate_name, pred_values in dict(row["pool_top1_candidates"]).items():
            pred_pair = _normalize_pair(pred_values)
            atomic = int(len(set(pred_pair) & set(truth_pair)))
            exact = int(pred_pair == truth_pair)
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
            if candidate_name in feedback_histories:
                feedback_histories[candidate_name].append(
                    {
                        "truth_back": list(truth_pair),
                        "pred_back": list(pred_pair),
                    }
                )

    model = HistGradientBoostingClassifier(
        loss="log_loss",
        learning_rate=0.05,
        max_depth=5,
        max_iter=220,
        min_samples_leaf=20,
        l2_regularization=0.2,
        random_state=42,
    )
    fitted = False
    if len(backtest_issue_rows) >= meta_min_issue_history and train_rows and len(set(train_targets)) > 1:
        model.fit(
            np.asarray(train_rows, dtype=np.float32),
            np.asarray(train_targets, dtype=np.int8),
            sample_weight=np.asarray(train_weights, dtype=np.float32),
        )
        fitted = True

    history_draws = list(draws)
    front_history = [draw.front_numbers for draw in history_draws if len(draw.front_numbers) == 5]
    issue_candidate_predictions, front_prediction = _build_candidate_predictions(
        history_draws=history_draws,
        front_history=front_history,
        base_cases_by_name=base_cases_by_name,
        feedback_configs=feedback_configs,
        ordered_params=ordered_params,
        feedback_histories=feedback_histories,
    )
    pair_pool = _collect_candidate_pairs(issue_candidate_predictions, pool_topk=pool_topk)
    pair_candidates: list[Pair] = []
    feature_rows: list[list[float]] = []
    feature_meta: list[dict[str, float]] = []
    for pair in sorted(pair_pool):
        row, meta = _build_pair_feature_row(
            pair=pair,
            issue_candidate_predictions=issue_candidate_predictions,
            candidate_histories=candidate_histories,
            history_draws=history_draws,
            pool_topk=pool_topk,
        )
        pair_candidates.append(pair)
        feature_rows.append(row)
        feature_meta.append(meta)

    if fitted:
        model_scores = [float(item) for item in model.predict_proba(np.asarray(feature_rows, dtype=np.float32))[:, 1]]
    else:
        model_scores = [0.0 for _ in feature_rows]
    final_scores = [
        float(model_scores[index] + heuristic_blend * feature_meta[index]["heuristic_score"])
        for index in range(len(pair_candidates))
    ]
    chosen_index = int(np.argmax(np.asarray(final_scores, dtype=np.float32)))
    latest_issue_id = draws[-1].issue_id
    prediction_issue_id = str(int(latest_issue_id) + 1).zfill(len(latest_issue_id))
    return {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "prediction_issue_id": prediction_issue_id,
        "current_prize_rule_mode": infer_prize_rule_mode(prediction_issue_id),
        "chosen_pair": list(pair_candidates[chosen_index]),
        "ticket1": {
            "front": list(front_prediction.top1_front),
            "back": list(pair_candidates[chosen_index]),
            "front_rank": 1,
            "back_rank": 1,
        },
        "pool_pairs": [list(pair) for pair in pair_candidates],
        "pool_top1_candidates": {
            name: list(issue_candidate_predictions[name]["prediction"].top1_pair) for name in CANDIDATE_ORDER
        },
        "model_scores": {
            " ".join(f"{value:02d}" for value in pair_candidates[index]): float(model_scores[index])
            for index in range(len(pair_candidates))
        },
        "final_scores": {
            " ".join(f"{value:02d}" for value in pair_candidates[index]): float(final_scores[index])
            for index in range(len(pair_candidates))
        },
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

    pair_cfg = dict(config.get("backtest.pair", {}))
    front_cfg = dict(config.get("backtest.front", {}))
    min_train_draws = int(config.get("backtest.min_train_draws", 300))
    seed = int(config.get("backtest.random_seed", 42))

    base_cases_by_name = {case["name"]: case for case in build_base_cases(pair_cfg, front_cfg)}
    feedback_configs = _load_feedback_candidate_configs()
    ordered_params = _load_ordered_params()

    case_results: list[dict[str, object]] = []
    best_case_payload: dict[str, object] | None = None
    for case_cfg in search_cases():
        result = _evaluate_case(
            case_cfg=case_cfg,
            draws=draws,
            min_train_draws=min_train_draws,
            base_cases_by_name=base_cases_by_name,
            feedback_configs=feedback_configs,
            ordered_params=ordered_params,
            seed=seed,
        )
        case_results.append(result)
        summary_row = {
            "case_name": result["case_name"],
            "params": result["params"],
            "total_back_atomic_hit_count": float(result["strategy_summary"]["total_back_atomic_hit_count"]),
            "total_back_full_hit_count": float(result["strategy_summary"]["total_back_full_hit_count"]),
            "truth_in_pool_count": float(result["strategy_summary"]["truth_in_pool_count"]),
            "rerank_success_rate_when_truth_in_pool": float(result["strategy_summary"]["rerank_success_rate_when_truth_in_pool"]),
            "recent10": result["recent10"],
            "recent30": result["recent30"],
            "recent100": result["recent100"],
            "total_profit": float(result["finance_summary"]["total_profit"]),
        }
        if best_case_payload is None or _case_key(summary_row) > _case_key(best_case_payload["summary"]):
            best_case_payload = {
                "summary": summary_row,
                "result": result,
            }

    best_result = dict(best_case_payload["result"])
    best_summary = dict(best_case_payload["summary"])
    random_totals = _simulate_random_totals(
        issue_count=len(best_result["issue_rows"]),
        pool_size=1,
        simulations=3000,
        seed=seed,
        issue_sample_count=4096,
        back_weight=3.0,
    )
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
    prediction = _build_next_prediction(
        draws=draws,
        case_cfg=dict(best_result["params"]),
        base_cases_by_name=base_cases_by_name,
        feedback_configs=feedback_configs,
        ordered_params=ordered_params,
        backtest_issue_rows=list(best_result["issue_rows"]),
    )

    payload = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "source_file": str(source_path),
        "source_hash": source_hash,
        "issue_count": len(best_result["issue_rows"]),
        "search_goal": "back_top1_pair_rerank",
        "case_count": len(case_results),
        "case_table": [
            {
                "case_name": item["case_name"],
                "params": item["params"],
                "total_back_atomic_hit_count": float(item["strategy_summary"]["total_back_atomic_hit_count"]),
                "total_back_full_hit_count": float(item["strategy_summary"]["total_back_full_hit_count"]),
                "truth_in_pool_count": float(item["strategy_summary"]["truth_in_pool_count"]),
                "rerank_success_rate_when_truth_in_pool": float(item["strategy_summary"]["rerank_success_rate_when_truth_in_pool"]),
                "recent10": item["recent10"],
                "recent30": item["recent30"],
                "recent100": item["recent100"],
                "total_profit": float(item["finance_summary"]["total_profit"]),
            }
            for item in case_results
        ],
        "best_case": best_summary,
        "finance_summary": best_result["finance_summary"],
        "prediction": prediction,
    }

    report_root = paths.reports_dir / "back_top1_pair_rerank"
    report_root.mkdir(parents=True, exist_ok=True)
    run_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_path = report_root / f"back_top1_pair_rerank_{run_stamp}.json"
    latest_path = report_root / "back_top1_pair_rerank_latest.json"
    rows_path = report_root / "back_top1_pair_rerank_rows_latest.jsonl"
    run_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    latest_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    with rows_path.open("w", encoding="utf-8") as handle:
        for row in best_result["issue_rows"]:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    prediction_path = paths.reports_dir / "predictions" / f"predict_{prediction['prediction_issue_id']}_back_top1_pair_rerank.json"
    prediction_path.write_text(json.dumps(prediction, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
