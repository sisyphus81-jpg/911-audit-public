from __future__ import annotations

import argparse
import json
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.run_front_back_pool30_compare import METRIC_NAMES, _evaluate_ticket_block, _summarize_finance  # noqa: E402
from src.dlt_back.clean import attach_rule_versions, normalize_back_draw_rows  # noqa: E402
from src.dlt_back.generate.exhaustive_single import (  # noqa: E402
    _has_tail_digit_run,
    _tail_digit_mask,
    build_exhaustive_single_ticket,
    build_front_valid_mask,
    front_lex_rank,
)
from src.dlt_back.generate.front_pool import front_scores_from_number_weights, topk_front_scores  # noqa: E402
from src.dlt_back.generate.hard_exclusions import build_back_hard_exclusions, build_front_hard_exclusions, serialize_fronts, serialize_pairs  # noqa: E402
from src.dlt_back.generate.topk_pairs import ALL_BACK_PAIRS, marginal_number_scores_from_pair_scores, normalize_pair_scores, topk_pair_scores  # noqa: E402
from src.dlt_back.io import file_sha256, load_clean_rows, resolve_source_file  # noqa: E402
from src.dlt_back.metrics.prize import (  # noqa: E402
    PRIZE_LEVEL_LABELS,
    RULE_FIXED_PAYOUT_FALLBACKS,
    RULE_TIER6_MAPPING,
    RULE_TIER7_MAPPING,
    RULE_TIER8_MAPPING,
    RULE_TIER9_MAPPING,
    resolve_prize_rule_mode,
)
from src.dlt_back.models.front_dirichlet import predict_front_dirichlet  # noqa: E402
from src.dlt_back.models.pair_dirichlet import predict_pair_dirichlet  # noqa: E402
from src.dlt_back.types import BackDraw, FrontPrediction, ModelPrediction  # noqa: E402
from src.utils import AppConfig, PathManager, setup_logging  # noqa: E402


TIME_WINDOWS: tuple[dict[str, object], ...] = (
    {"key": "week", "kind": "days", "value": 7, "weight": 1.8, "label": "前一周"},
    {"key": "half_year", "kind": "days", "value": 183, "weight": 1.0, "label": "前半年"},
    {"key": "year", "kind": "days", "value": 365, "weight": 0.35, "label": "前一年"},
)

DRAW_WINDOWS: tuple[dict[str, object], ...] = (
    {"key": "draw4", "kind": "draws", "value": 4, "weight": 1.0, "label": "前4期"},
    {"key": "draw52", "kind": "draws", "value": 52, "weight": 1.0, "label": "前52期"},
    {"key": "draw59", "kind": "draws", "value": 59, "weight": 1.0, "label": "前59期"},
    {"key": "draw58", "kind": "draws", "value": 58, "weight": 1.0, "label": "前58期"},
    {"key": "draw57", "kind": "draws", "value": 57, "weight": 1.0, "label": "前57期"},
    {"key": "draw53", "kind": "draws", "value": 53, "weight": 1.0, "label": "前53期"},
    {"key": "draw56", "kind": "draws", "value": 56, "weight": 1.0, "label": "前56期"},
    {"key": "draw54", "kind": "draws", "value": 54, "weight": 1.0, "label": "前54期"},
    {"key": "draw55", "kind": "draws", "value": 55, "weight": 1.0, "label": "前55期"},
    {"key": "draw44", "kind": "draws", "value": 44, "weight": 1.0, "label": "前44期"},
)

WINDOW_DEFS: tuple[dict[str, object], ...] = TIME_WINDOWS + DRAW_WINDOWS
WINDOW_KEY_TO_DEF = {str(item["key"]): dict(item) for item in WINDOW_DEFS}
WINDOW_KEYS: tuple[str, ...] = tuple(str(item["key"]) for item in WINDOW_DEFS)
WINDOW_WEIGHT_VECTOR = np.array([float(WINDOW_KEY_TO_DEF[key]["weight"]) for key in WINDOW_KEYS], dtype=np.float32)
HIGH_GRADE_ATOMICS = ("5+2", "5+1", "5+0", "4+2", "4+1")
ALL_ATOMICS = ("5+2", "5+1", "5+0", "4+2", "4+1", "4+0", "3+2", "3+1", "3+0", "2+2", "2+1", "1+2", "0+2")
PAIR_ARRAY = np.array(ALL_BACK_PAIRS, dtype=np.int16)
PAIR_INDEX = {pair: index for index, pair in enumerate(ALL_BACK_PAIRS)}
PAIR_TAIL_MASKS = np.array([_tail_digit_mask(pair) for pair in ALL_BACK_PAIRS], dtype=np.uint16)
PAIR_MASK_GROUPS: dict[int, np.ndarray] = {}
for index, mask in enumerate(PAIR_TAIL_MASKS.tolist()):
    PAIR_MASK_GROUPS.setdefault(int(mask), []).append(index)
PAIR_MASK_GROUPS = {mask: np.array(indices, dtype=np.int32) for mask, indices in PAIR_MASK_GROUPS.items()}


def _draw_date(value: str) -> date:
    return date.fromisoformat(str(value))


def _history_indices_within_days(draw_dates: list[date], current_index: int, window_days: int, *, anchor_date: date | None = None) -> list[int]:
    current_date = anchor_date or draw_dates[current_index]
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


def _build_combo_catalog() -> tuple[list[dict[str, object]], np.ndarray]:
    combos: list[dict[str, object]] = []
    rows: list[np.ndarray] = []
    for mask in range(1, 1 << len(WINDOW_KEYS)):
        keys = [WINDOW_KEYS[index] for index in range(len(WINDOW_KEYS)) if mask & (1 << index)]
        selector = np.array([1.0 if key in keys else 0.0 for key in WINDOW_KEYS], dtype=np.float32)
        combos.append(
            {
                "combo_id": f"combo_{mask:04d}",
                "mask": int(mask),
                "window_keys": keys,
                "window_labels": [str(WINDOW_KEY_TO_DEF[key]["label"]) for key in keys],
                "combo_name": "+".join(keys),
            }
        )
        rows.append(selector * WINDOW_WEIGHT_VECTOR)
    return combos, np.stack(rows, axis=0)


def _build_prize_tables(draw: BackDraw) -> tuple[np.ndarray, np.ndarray]:
    rule_mode = resolve_prize_rule_mode(draw)
    if rule_mode == "tier7":
        mapping = RULE_TIER7_MAPPING
    elif rule_mode == "tier6":
        mapping = RULE_TIER6_MAPPING
    elif rule_mode == "tier8":
        mapping = RULE_TIER8_MAPPING
    else:
        mapping = RULE_TIER9_MAPPING
    fallback = RULE_FIXED_PAYOUT_FALLBACKS.get(rule_mode, {})
    level_table = np.zeros((6, 3), dtype=np.int8)
    payout_table = np.zeros((6, 3), dtype=np.float32)
    for front_hits in range(6):
        for back_hits in range(3):
            atomic = f"{front_hits}+{back_hits}"
            prize_level = mapping.get(atomic)
            if prize_level is None:
                continue
            level_table[front_hits, back_hits] = int(prize_level)
            payout = draw.prize_basic_payouts.get(prize_level, fallback.get(prize_level, 0.0))
            payout_table[front_hits, back_hits] = float(payout or 0.0)
    return level_table, payout_table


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


def _build_issue_matrices(
    *,
    draws: list[BackDraw],
    draw_dates: list[date],
    current_index: int,
    pair_cfg: dict[str, object],
    front_cfg: dict[str, object],
    full_history_pairs: list[tuple[int, int]],
    full_history_fronts: list[tuple[int, int, int, int, int]],
    candidate_front_topk: int,
    candidate_number_pool_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    pair_matrix = np.zeros((len(WINDOW_KEYS), len(ALL_BACK_PAIRS)), dtype=np.float32)
    front_matrix = np.zeros((len(WINDOW_KEYS), 35), dtype=np.float32)
    excluded_fronts = build_front_hard_exclusions(full_history_fronts, include_history_fronts=False)
    candidate_fronts: set[tuple[int, int, int, int, int]] = set()
    for window_index, key in enumerate(WINDOW_KEYS):
        definition = WINDOW_KEY_TO_DEF[key]
        if str(definition["kind"]) == "days":
            indices = _history_indices_within_days(draw_dates, current_index, int(definition["value"]))
        else:
            indices = _history_indices_within_draws(current_index, int(definition["value"]))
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
        for pair_index, pair in enumerate(ALL_BACK_PAIRS):
            pair_matrix[window_index, pair_index] = float(pair_prediction.pair_scores.get(pair, 0.0))
        for number in range(1, 36):
            front_matrix[window_index, number - 1] = float(front_prediction.number_scores.get(number, 0.0))
        candidate_scores = front_scores_from_number_weights(
            dict(front_prediction.number_scores),
            topk=int(candidate_front_topk),
            number_pool_size=int(candidate_number_pool_size),
            excluded_fronts=excluded_fronts,
        )
        for item in topk_front_scores(candidate_scores, int(candidate_front_topk), excluded_fronts=excluded_fronts):
            candidate_fronts.add(tuple(item.front))
    candidate_front_list = sorted(candidate_fronts)
    candidate_front_array = np.array(candidate_front_list, dtype=np.int16)
    candidate_tail_masks = np.array([_tail_digit_mask(front) for front in candidate_front_list], dtype=np.uint16)
    return pair_matrix, front_matrix, candidate_front_array, candidate_tail_masks


def _fast_eval_issue(
    *,
    combo_weights: np.ndarray,
    pair_matrix: np.ndarray,
    front_matrix: np.ndarray,
    candidate_fronts: np.ndarray,
    candidate_tail_masks: np.ndarray,
    excluded_pairs: set[tuple[int, int]],
    truth_front: tuple[int, int, int, int, int],
    truth_back: tuple[int, int],
    back_weight: float,
    level_table: np.ndarray,
    payout_table: np.ndarray,
) -> dict[str, np.ndarray]:
    combo_count = int(combo_weights.shape[0])
    pair_scores = np.maximum(combo_weights @ pair_matrix, 0.0)
    front_scores = np.maximum(combo_weights @ front_matrix, 1e-15)
    for pair in excluded_pairs:
        pair_index = PAIR_INDEX.get(tuple(pair))
        if pair_index is not None:
            pair_scores[:, pair_index] = 0.0
    candidate_indices = candidate_fronts.astype(np.int64) - 1
    candidate_log_scores = np.log(front_scores[:, candidate_indices]).sum(axis=2)
    best_front_scores_by_pair = np.full((combo_count, len(ALL_BACK_PAIRS)), -np.inf, dtype=np.float32)
    best_front_indices_by_pair = np.full((combo_count, len(ALL_BACK_PAIRS)), -1, dtype=np.int32)
    candidate_tail_mask_list = candidate_tail_masks.tolist()
    for pair_tail_mask, pair_indices in PAIR_MASK_GROUPS.items():
        compatible_front_indices = np.flatnonzero(
            [_has_tail_digit_run(int(mask) | int(pair_tail_mask)) for mask in candidate_tail_mask_list]
        )
        if compatible_front_indices.size <= 0:
            continue
        subset_scores = candidate_log_scores[:, compatible_front_indices]
        local_best_offsets = np.argmax(subset_scores, axis=1)
        row_indices = np.arange(combo_count)
        best_scores = subset_scores[row_indices, local_best_offsets]
        best_front_indices = compatible_front_indices[local_best_offsets]
        best_front_scores_by_pair[:, pair_indices] = best_scores[:, None]
        best_front_indices_by_pair[:, pair_indices] = best_front_indices[:, None]
    pair_log_scores = np.full(pair_scores.shape, -np.inf, dtype=np.float32)
    positive_mask = pair_scores > 0
    pair_log_scores[positive_mask] = np.log(pair_scores[positive_mask])
    total_scores = best_front_scores_by_pair + float(back_weight) * pair_log_scores
    row_indices = np.arange(combo_count)
    best_pair_indices = np.argmax(total_scores, axis=1)
    chosen_front_indices = best_front_indices_by_pair[row_indices, best_pair_indices]
    chosen_fronts = candidate_fronts[chosen_front_indices]
    chosen_pairs = PAIR_ARRAY[best_pair_indices]
    truth_front_array = np.array(truth_front, dtype=np.int16)
    truth_back_array = np.array(truth_back, dtype=np.int16)
    front_hits = np.isin(chosen_fronts, truth_front_array).sum(axis=1).astype(np.int16)
    back_hits = np.isin(chosen_pairs, truth_back_array).sum(axis=1).astype(np.int16)
    priority_scores = front_hits.astype(np.float32) + float(back_weight) * back_hits.astype(np.float32)
    prize_levels = level_table[front_hits, back_hits]
    payouts = payout_table[front_hits, back_hits]
    return {
        "front_hits": front_hits,
        "back_hits": back_hits,
        "priority_scores": priority_scores,
        "prize_levels": prize_levels,
        "ticket_profits": payouts.astype(np.float32) - 2.0,
    }


def _summary_from_arrays(
    *,
    combo: dict[str, object],
    metric_totals: np.ndarray,
    total_profit: float,
    winning_ticket_count: int,
    issues_with_any_prize: int,
    prize_counts: dict[str, int],
    atomic_counts: dict[str, int],
    issue_count: int,
    survey_mode: str,
) -> dict[str, object]:
    summary = {
        "combo_id": str(combo["combo_id"]),
        "combo_name": str(combo["combo_name"]),
        "window_keys": list(combo["window_keys"]),
        "window_labels": list(combo["window_labels"]),
        "survey_mode": str(survey_mode),
        "issue_count": int(issue_count),
        "ticket_count": 1,
        "total_profit": round(float(total_profit), 6),
        "roi": round(float(total_profit) / max(1.0, float(issue_count) * 2.0), 6),
        "winning_ticket_count": int(winning_ticket_count),
        "issues_with_any_prize": int(issues_with_any_prize),
        "prize_counts_named": {
            PRIZE_LEVEL_LABELS.get(level, level): int(prize_counts.get(level, 0))
            for level in sorted(prize_counts, key=lambda item: int(item))
            if int(prize_counts.get(level, 0)) > 0
        },
        "atomic_counts": {
            atomic: int(atomic_counts.get(atomic, 0))
            for atomic in ALL_ATOMICS
            if int(atomic_counts.get(atomic, 0)) > 0
        },
    }
    for metric_index, metric_name in enumerate(METRIC_NAMES):
        summary[metric_name] = round(float(metric_totals[metric_index]), 6)
    summary["avg_front_hits_per_issue"] = round(float(metric_totals[3]) / max(1, int(issue_count)), 6)
    summary["avg_back_atomic_hits_per_issue"] = round(float(metric_totals[0]) / max(1, int(issue_count)), 6)
    summary["back_full_cover_rate"] = round(float(metric_totals[2]) / max(1, int(issue_count)), 6)
    summary["high_grade_hit_count"] = int(sum(int(summary["atomic_counts"].get(atomic, 0)) for atomic in HIGH_GRADE_ATOMICS))
    return summary


def _run_fast_survey(
    *,
    draws: list[BackDraw],
    draw_dates: list[date],
    period_start: date,
    period_end: date,
    combo_catalog: list[dict[str, object]],
    combo_weights: np.ndarray,
    pair_cfg: dict[str, object],
    front_cfg: dict[str, object],
    candidate_front_topk: int,
    candidate_number_pool_size: int,
    back_weight: float,
) -> list[dict[str, object]]:
    combo_count = len(combo_catalog)
    metric_totals = np.zeros((combo_count, len(METRIC_NAMES)), dtype=np.float64)
    profit_totals = np.zeros(combo_count, dtype=np.float64)
    winning_ticket_counts = np.zeros(combo_count, dtype=np.int32)
    issues_with_prize_counts = np.zeros(combo_count, dtype=np.int32)
    prize_level_totals = {str(level): np.zeros(combo_count, dtype=np.int32) for level in range(1, 10)}
    atomic_totals = {atomic: np.zeros(combo_count, dtype=np.int32) for atomic in ALL_ATOMICS}
    full_history_fronts = [draw.front_numbers for draw, draw_date in zip(draws, draw_dates) if draw_date < period_start and len(draw.front_numbers) == 5]
    full_history_pairs = [draw.back_numbers for draw, draw_date in zip(draws, draw_dates) if draw_date < period_start]
    issue_count = 0
    for current_index, (truth_draw, truth_date) in enumerate(zip(draws, draw_dates)):
        if truth_date < period_start:
            continue
        if truth_date > period_end:
            break
        issue_count += 1
        level_table, payout_table = _build_prize_tables(truth_draw)
        pair_matrix, front_matrix, candidate_fronts, candidate_tail_masks = _build_issue_matrices(
            draws=draws,
            draw_dates=draw_dates,
            current_index=current_index,
            pair_cfg=pair_cfg,
            front_cfg=front_cfg,
            full_history_pairs=full_history_pairs,
            full_history_fronts=full_history_fronts,
            candidate_front_topk=int(candidate_front_topk),
            candidate_number_pool_size=int(candidate_number_pool_size),
        )
        issue_eval = _fast_eval_issue(
            combo_weights=combo_weights,
            pair_matrix=pair_matrix,
            front_matrix=front_matrix,
            candidate_fronts=candidate_fronts,
            candidate_tail_masks=candidate_tail_masks,
            excluded_pairs=build_back_hard_exclusions(full_history_pairs),
            truth_front=truth_draw.front_numbers,
            truth_back=truth_draw.back_numbers,
            back_weight=float(back_weight),
            level_table=level_table,
            payout_table=payout_table,
        )
        front_hits = issue_eval["front_hits"]
        back_hits = issue_eval["back_hits"]
        priority_scores = issue_eval["priority_scores"]
        prize_levels = issue_eval["prize_levels"]
        profits = issue_eval["ticket_profits"]
        metric_totals[:, 0] += back_hits
        metric_totals[:, 1] += (back_hits == 2).astype(np.float64)
        metric_totals[:, 2] += (back_hits == 2).astype(np.float64)
        metric_totals[:, 3] += front_hits
        metric_totals[:, 4] += priority_scores
        metric_totals[:, 5] += priority_scores
        profit_totals += profits
        win_mask = prize_levels > 0
        winning_ticket_counts += win_mask.astype(np.int32)
        issues_with_prize_counts += win_mask.astype(np.int32)
        for level in range(1, 10):
            prize_level_totals[str(level)] += (prize_levels == level).astype(np.int32)
        for atomic in ALL_ATOMICS:
            front_need, back_need = atomic.split("+", 1)
            atomic_totals[atomic] += ((front_hits == int(front_need)) & (back_hits == int(back_need))).astype(np.int32)
        full_history_pairs.append(truth_draw.back_numbers)
        if len(truth_draw.front_numbers) == 5:
            full_history_fronts.append(tuple(truth_draw.front_numbers))
    summaries: list[dict[str, object]] = []
    for combo_index, combo in enumerate(combo_catalog):
        summaries.append(
            _summary_from_arrays(
                combo=combo,
                metric_totals=metric_totals[combo_index],
                total_profit=float(profit_totals[combo_index]),
                winning_ticket_count=int(winning_ticket_counts[combo_index]),
                issues_with_any_prize=int(issues_with_prize_counts[combo_index]),
                prize_counts={level: int(prize_level_totals[level][combo_index]) for level in prize_level_totals if int(prize_level_totals[level][combo_index]) > 0},
                atomic_counts={atomic: int(atomic_totals[atomic][combo_index]) for atomic in atomic_totals if int(atomic_totals[atomic][combo_index]) > 0},
                issue_count=int(issue_count),
                survey_mode="fast_candidate_pool",
            )
        )
    return summaries


def _build_combo_predictions(
    *,
    draws: list[BackDraw],
    draw_dates: list[date],
    current_index: int,
    window_keys: list[str],
    pair_cfg: dict[str, object],
    front_cfg: dict[str, object],
    full_history_pairs: list[tuple[int, int]],
    full_history_fronts: list[tuple[int, int, int, int, int]],
    anchor_date: date | None = None,
) -> tuple[ModelPrediction, FrontPrediction]:
    combined_pair_raw = {pair: 0.0 for pair in ALL_BACK_PAIRS}
    combined_front_raw = {number: 0.0 for number in range(1, 36)}
    for key in window_keys:
        definition = WINDOW_KEY_TO_DEF[key]
        if str(definition["kind"]) == "days":
            indices = _history_indices_within_days(draw_dates, current_index, int(definition["value"]), anchor_date=anchor_date)
        else:
            indices = _history_indices_within_draws(current_index, int(definition["value"]))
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
        weight = float(definition["weight"])
        for pair in ALL_BACK_PAIRS:
            combined_pair_raw[pair] += weight * float(pair_prediction.pair_scores.get(pair, 0.0))
        for number in range(1, 36):
            combined_front_raw[number] += weight * float(front_prediction.number_scores.get(number, 0.0))
    excluded_pairs = build_back_hard_exclusions(full_history_pairs)
    pair_scores = normalize_pair_scores(combined_pair_raw, excluded_pairs=excluded_pairs)
    ranked_pairs = topk_pair_scores(pair_scores, 1, excluded_pairs=excluded_pairs)
    back_prediction = ModelPrediction(
        model_name="window_combo_pair_dirichlet",
        top1_pair=ranked_pairs[0].pair,
        topk_pairs=ranked_pairs,
        number_scores=marginal_number_scores_from_pair_scores(pair_scores),
        pair_scores=pair_scores,
        meta={
            "window_keys": list(window_keys),
            "window_labels": [str(WINDOW_KEY_TO_DEF[key]["label"]) for key in window_keys],
            "window_defs": [dict(WINDOW_KEY_TO_DEF[key]) for key in window_keys],
            "hard_excluded_pairs": serialize_pairs(excluded_pairs),
        },
    )
    front_total = sum(max(float(score), 0.0) for score in combined_front_raw.values())
    if front_total <= 0:
        number_scores = {number: 1.0 / 35.0 for number in range(1, 36)}
    else:
        number_scores = {number: max(float(combined_front_raw[number]), 0.0) / front_total for number in range(1, 36)}
    excluded_fronts = build_front_hard_exclusions(full_history_fronts, include_history_fronts=False)
    front_scores = front_scores_from_number_weights(
        number_scores,
        topk=1,
        number_pool_size=int(front_cfg.get("number_pool_size", 8)),
        excluded_fronts=excluded_fronts,
    )
    ranked_fronts = topk_front_scores(front_scores, 1, excluded_fronts=excluded_fronts)
    front_prediction = FrontPrediction(
        model_name="window_combo_front_dirichlet",
        top1_front=ranked_fronts[0].front,
        topk_fronts=ranked_fronts,
        number_scores=number_scores,
        front_scores=front_scores,
        meta={
            "window_keys": list(window_keys),
            "window_labels": [str(WINDOW_KEY_TO_DEF[key]["label"]) for key in window_keys],
            "window_defs": [dict(WINDOW_KEY_TO_DEF[key]) for key in window_keys],
            "gap_bonus_disabled": True,
            "hard_excluded_fronts_count": len(excluded_fronts),
            "hard_excluded_fronts_preview": serialize_fronts(excluded_fronts, limit=12),
        },
    )
    return back_prediction, front_prediction


def _run_exact_case(
    *,
    draws: list[BackDraw],
    draw_dates: list[date],
    window_keys: list[str],
    pair_cfg: dict[str, object],
    front_cfg: dict[str, object],
    single_space_cfg: dict[str, object],
    period_start: date,
    period_end: date,
    back_weight: float,
    include_details: bool,
) -> dict[str, object]:
    totals = {name: 0.0 for name in METRIC_NAMES}
    issue_rows: list[dict[str, object]] = []
    payout_fallback_cache: dict[str, dict[str, float]] = {}
    full_history_fronts = [draw.front_numbers for draw, draw_date in zip(draws, draw_dates) if draw_date < period_start and len(draw.front_numbers) == 5]
    full_history_pairs = [draw.back_numbers for draw, draw_date in zip(draws, draw_dates) if draw_date < period_start]
    exclude_history_fronts = bool(single_space_cfg.get("exclude_history_fronts_in_backtest", False))
    front_valid_mask = build_front_valid_mask(full_history_fronts, include_history_fronts=exclude_history_fronts)
    for index, (truth_draw, truth_date) in enumerate(zip(draws, draw_dates)):
        if truth_date < period_start:
            continue
        if truth_date > period_end:
            break
        back_prediction, front_prediction = _build_combo_predictions(
            draws=draws,
            draw_dates=draw_dates,
            current_index=index,
            window_keys=list(window_keys),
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
            include_details=bool(include_details),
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
                "window_keys": list(window_keys),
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
    return {"strategy_summary": strategy_summary, "finance_summary": finance_summary, "issue_rows": issue_rows}


def _infer_next_draw_date(last_draw_date: date) -> date:
    weekday = int(last_draw_date.weekday())
    if weekday == 0:
        return last_draw_date + timedelta(days=2)
    if weekday == 2:
        return last_draw_date + timedelta(days=3)
    if weekday == 5:
        return last_draw_date + timedelta(days=2)
    return last_draw_date + timedelta(days=2)


def _build_prediction(
    *,
    draws: list[BackDraw],
    draw_dates: list[date],
    window_keys: list[str],
    pair_cfg: dict[str, object],
    front_cfg: dict[str, object],
    single_space_cfg: dict[str, object],
    back_weight: float,
) -> dict[str, object]:
    full_history_fronts = [draw.front_numbers for draw in draws if len(draw.front_numbers) == 5]
    full_history_pairs = [draw.back_numbers for draw in draws]
    next_draw_date = _infer_next_draw_date(draw_dates[-1])
    back_prediction, front_prediction = _build_combo_predictions(
        draws=draws,
        draw_dates=draw_dates,
        current_index=len(draws),
        window_keys=list(window_keys),
        pair_cfg=pair_cfg,
        front_cfg=front_cfg,
        full_history_pairs=full_history_pairs,
        full_history_fronts=full_history_fronts,
        anchor_date=next_draw_date,
    )
    front_valid_mask = build_front_valid_mask(
        full_history_fronts,
        include_history_fronts=bool(single_space_cfg.get("exclude_history_fronts_in_prediction", True)),
    )
    ticket, ticket_meta = build_exhaustive_single_ticket(
        front_prediction,
        back_prediction,
        history_fronts=full_history_fronts,
        front_valid_mask=front_valid_mask,
        back_weight=float(back_weight),
        require_combined_tail_digit_run=bool(single_space_cfg.get("require_combined_tail_digit_run", False)),
        include_history_fronts=bool(single_space_cfg.get("exclude_history_fronts_in_prediction", True)),
    )
    latest_issue = max(int(draw.issue_id) for draw in draws if str(draw.issue_id).isdigit())
    return {
        "predicted_issue_id": str(latest_issue + 1),
        "predicted_draw_date_estimate": next_draw_date.isoformat(),
        "window_keys": list(window_keys),
        "window_labels": [str(WINDOW_KEY_TO_DEF[key]["label"]) for key in window_keys],
        "window_defs": [dict(WINDOW_KEY_TO_DEF[key]) for key in window_keys],
        "source_latest_issue": str(latest_issue),
        "source_latest_draw_date": draw_dates[-1].isoformat(),
        "source_history_count": len(draws),
        "selection_mode": "full_space_combo_best",
        "front_top1": list(front_prediction.top1_front),
        "back_top1": list(back_prediction.top1_pair),
        "ticket_front": list(ticket.front_numbers),
        "ticket_back": list(ticket.back_numbers),
        "ticket_front_rank": int(ticket.front_rank),
        "ticket_back_rank": int(ticket.back_rank),
        "ticket_selection_meta": dict(ticket_meta),
        "front_meta": dict(front_prediction.meta),
        "back_meta": dict(back_prediction.meta),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="周/半年/一年 + 前十期数窗全组合消融")
    parser.add_argument("--source-file", default=None)
    parser.add_argument("--period-start", default="2021-01-01")
    parser.add_argument("--period-end", default="2025-12-31")
    parser.add_argument("--back-weight", type=float, default=3.0)
    parser.add_argument("--candidate-front-topk", type=int, default=24)
    parser.add_argument("--candidate-number-pool-size", type=int, default=12)
    parser.add_argument("--exact-shortlist", type=int, default=16)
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
    combo_catalog, combo_weights = _build_combo_catalog()
    pair_cfg = dict(config.get("backtest.pair", {}))
    front_cfg = dict(config.get("backtest.front", {}))
    single_space_cfg = dict(config.get("backtest.single_space", {}))
    period_start = date.fromisoformat(str(args.period_start))
    period_end = date.fromisoformat(str(args.period_end))

    fast_summaries = _run_fast_survey(
        draws=draws,
        draw_dates=draw_dates,
        period_start=period_start,
        period_end=period_end,
        combo_catalog=combo_catalog,
        combo_weights=combo_weights,
        pair_cfg=pair_cfg,
        front_cfg=front_cfg,
        candidate_front_topk=int(args.candidate_front_topk),
        candidate_number_pool_size=int(args.candidate_number_pool_size),
        back_weight=float(args.back_weight),
    )
    fast_ranked = _sort_summaries(fast_summaries)
    shortlist = fast_ranked[: max(1, int(args.exact_shortlist))]

    exact_summaries: list[dict[str, object]] = []
    best_exact_rows: list[dict[str, object]] = []
    for index, fast_summary in enumerate(shortlist):
        exact_result = _run_exact_case(
            draws=draws,
            draw_dates=draw_dates,
            window_keys=list(fast_summary["window_keys"]),
            pair_cfg=pair_cfg,
            front_cfg=front_cfg,
            single_space_cfg=single_space_cfg,
            period_start=period_start,
            period_end=period_end,
            back_weight=float(args.back_weight),
            include_details=bool(index == 0),
        )
        exact_summary = {
            "combo_id": str(fast_summary["combo_id"]),
            "combo_name": str(fast_summary["combo_name"]),
            "window_keys": list(fast_summary["window_keys"]),
            "window_labels": list(fast_summary["window_labels"]),
            "survey_mode": "exact_full_space",
            "issue_count": int(len(exact_result["issue_rows"])),
            **dict(exact_result["strategy_summary"]),
            "total_profit": float(exact_result["finance_summary"]["total_profit"]),
            "roi": float(exact_result["finance_summary"]["roi"]),
            "winning_ticket_count": int(exact_result["finance_summary"]["winning_ticket_count"]),
            "issues_with_any_prize": int(exact_result["finance_summary"]["issues_with_any_prize"]),
            "prize_counts_named": dict(exact_result["finance_summary"]["prize_counts_named"]),
            "atomic_counts": dict(exact_result["finance_summary"]["atomic_counts"]),
            "best_issue": dict(exact_result["finance_summary"]["best_issue"]) if exact_result["finance_summary"].get("best_issue") else None,
            "high_grade_hit_count": int(sum(int(exact_result["finance_summary"]["atomic_counts"].get(atomic, 0)) for atomic in HIGH_GRADE_ATOMICS)),
            "fast_reference": {
                "total_profit": float(fast_summary["total_profit"]),
                "high_grade_hit_count": int(fast_summary["high_grade_hit_count"]),
                "total_priority_score": float(fast_summary["total_priority_score"]),
            },
        }
        exact_summaries.append(exact_summary)
        if index == 0:
            best_exact_rows = list(exact_result["issue_rows"])

    exact_ranked = _sort_summaries(exact_summaries)
    best_exact = exact_ranked[0]
    if not best_exact_rows or str(best_exact.get("combo_id")) != str(shortlist[0].get("combo_id")):
        best_exact_rows = _run_exact_case(
            draws=draws,
            draw_dates=draw_dates,
            window_keys=list(best_exact["window_keys"]),
            pair_cfg=pair_cfg,
            front_cfg=front_cfg,
            single_space_cfg=single_space_cfg,
            period_start=period_start,
            period_end=period_end,
            back_weight=float(args.back_weight),
            include_details=True,
        )["issue_rows"]
    prediction = _build_prediction(
        draws=draws,
        draw_dates=draw_dates,
        window_keys=list(best_exact["window_keys"]),
        pair_cfg=pair_cfg,
        front_cfg=front_cfg,
        single_space_cfg=single_space_cfg,
        back_weight=float(args.back_weight),
    )

    payload = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "source_file": str(source_path),
        "source_hash": source_hash,
        "source_issue_count": len(draws),
        "source_latest_issue": draws[-1].issue_id,
        "source_latest_draw_date": draws[-1].draw_date,
        "period_start": period_start.isoformat(),
        "period_end": period_end.isoformat(),
        "issue_count": len([item for item in draw_dates if period_start <= item <= period_end]),
        "window_defs": [dict(item) for item in WINDOW_DEFS],
        "combo_count": len(combo_catalog),
        "ranking_rule": {
            "high_grade_threshold": "4+1",
            "priority_order": list(HIGH_GRADE_ATOMICS),
            "tie_breakers": ["total_profit", "winning_ticket_count", "issues_with_any_prize", "total_priority_score", "total_back_full_hit_count", "total_front_hit_count"],
        },
        "fast_survey": {
            "mode": "candidate_pool",
            "candidate_front_topk": int(args.candidate_front_topk),
            "candidate_number_pool_size": int(args.candidate_number_pool_size),
            "top10": fast_ranked[:10],
        },
        "exact_shortlist": {
            "count": len(shortlist),
            "items": exact_ranked,
            "best": best_exact,
        },
        "prediction": prediction,
    }

    report_root = paths.reports_dir / "window_combo_exhaustive"
    report_root.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = report_root / f"window_combo_exhaustive_{timestamp}"
    run_dir.mkdir(parents=True, exist_ok=True)

    json_path = run_dir / "window_combo_exhaustive.json"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    latest_json = report_root / "window_combo_exhaustive_latest.json"
    latest_json.write_text(json_path.read_text(encoding="utf-8"), encoding="utf-8")
    if best_exact_rows:
        rows_path = run_dir / "window_combo_exhaustive_best_rows.jsonl"
        with rows_path.open("w", encoding="utf-8") as handle:
            for row in best_exact_rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        latest_rows = report_root / "window_combo_exhaustive_best_rows_latest.jsonl"
        latest_rows.write_text(rows_path.read_text(encoding="utf-8"), encoding="utf-8")

    predictions_dir = paths.reports_dir / "predictions"
    predictions_dir.mkdir(parents=True, exist_ok=True)
    prediction_path = predictions_dir / f"predict_{prediction['predicted_issue_id']}_window_combo_best.json"
    prediction_path.write_text(json.dumps(prediction, ensure_ascii=False, indent=2), encoding="utf-8")
    latest_prediction = predictions_dir / "predict_window_combo_best_latest.json"
    latest_prediction.write_text(prediction_path.read_text(encoding="utf-8"), encoding="utf-8")

    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
