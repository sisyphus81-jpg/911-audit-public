from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import date, datetime
from pathlib import Path

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.dlt_back.clean import attach_rule_versions, normalize_back_draw_rows  # noqa: E402
from src.dlt_back.generate.exhaustive_single import EPS, all_front_space_numbers, front_tail_masks, static_front_valid_mask  # noqa: E402
from src.dlt_back.generate.hard_exclusions import least_frequent_back_pair  # noqa: E402
from src.dlt_back.generate.topk_pairs import ALL_BACK_PAIRS  # noqa: E402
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
from src.utils import AppConfig, PathManager, setup_logging  # noqa: E402


WINDOWS = (
    {"key": "draw4", "value": 4, "label": "draw4"},
    {"key": "draw52", "value": 52, "label": "draw52"},
    {"key": "draw59", "value": 59, "label": "draw59"},
    {"key": "draw58", "value": 58, "label": "draw58"},
    {"key": "draw57", "value": 57, "label": "draw57"},
    {"key": "draw53", "value": 53, "label": "draw53"},
    {"key": "draw56", "value": 56, "label": "draw56"},
    {"key": "draw54", "value": 54, "label": "draw54"},
    {"key": "draw55", "value": 55, "label": "draw55"},
    {"key": "draw44", "value": 44, "label": "draw44"},
)
WINDOW_KEYS = tuple(item["key"] for item in WINDOWS)
WINDOW_MAP = {item["key"]: dict(item) for item in WINDOWS}

FEATURES = (
    {"key": "gate_combined_tail_run", "label": "gate_combined_tail_run"},
    {"key": "front_tail_len", "label": "front_tail_len"},
    {"key": "combined_tail_len", "label": "combined_tail_len"},
    {"key": "front_tail_mask", "label": "front_tail_mask"},
    {"key": "combined_tail_mask", "label": "combined_tail_mask"},
    {"key": "front_tail_group_count", "label": "front_tail_group_count"},
    {"key": "combined_tail_group_count", "label": "combined_tail_group_count"},
    {"key": "cross_zone_bridge", "label": "cross_zone_bridge"},
)
FEATURE_INDEX = {item["key"]: idx for idx, item in enumerate(FEATURES)}

TOP3_MODULES = (
    {"combo_id": "feat_202", "feature_mask": 202},
    {"combo_id": "feat_203", "feature_mask": 203},
    {"combo_id": "feat_074", "feature_mask": 74},
)

PAIR_ARRAY = np.array(ALL_BACK_PAIRS, dtype=np.int16)
PAIR_INDEX = {pair: idx for idx, pair in enumerate(ALL_BACK_PAIRS)}
HIGH = ("5+2", "5+1", "5+0", "4+2", "4+1")

MASK_SPACE = 1 << 10
MASK_LONGEST_RUN = np.zeros(MASK_SPACE, dtype=np.int8)
MASK_GROUP_COUNT = np.zeros(MASK_SPACE, dtype=np.int8)
MASK_HAS_RUN = np.zeros(MASK_SPACE, dtype=np.bool_)

for mask in range(MASK_SPACE):
    digits = [idx for idx in range(10) if mask & (1 << idx)]
    if not digits:
        continue
    current = 1
    best = 1
    groups = 1
    for first, second in zip(digits, digits[1:]):
        if second == first + 1:
            current += 1
            if current > best:
                best = current
        else:
            current = 1
            groups += 1
    MASK_LONGEST_RUN[mask] = int(best)
    MASK_GROUP_COUNT[mask] = int(groups)
    MASK_HAS_RUN[mask] = bool(best >= 2)

CTX: dict[str, object] = {}


def iso_date(value: str) -> date:
    return date.fromisoformat(str(value))


def hist_draws(current_index: int, count: int) -> list[int]:
    return list(range(max(0, int(current_index) - int(count)), int(current_index)))


def tail_digit_mask(numbers: tuple[int, ...] | list[int]) -> int:
    mask = 0
    for number in numbers:
        mask |= 1 << (int(number) % 10)
    return mask


def has_cross_zone_bridge(front_mask: int, back_mask: int) -> int:
    for digit in range(9):
        left = 1 << digit
        right = 1 << (digit + 1)
        if ((front_mask & left) and (back_mask & right)) or ((back_mask & left) and (front_mask & right)):
            return 1
    return 0


def prize_tables(draw) -> tuple[np.ndarray, np.ndarray]:
    mode = resolve_prize_rule_mode(draw)
    mapping = (
        RULE_TIER7_MAPPING
        if mode == "tier7"
        else RULE_TIER6_MAPPING
        if mode == "tier6"
        else RULE_TIER8_MAPPING
        if mode == "tier8"
        else RULE_TIER9_MAPPING
    )
    fallback = RULE_FIXED_PAYOUT_FALLBACKS.get(mode, {})
    levels = np.zeros((6, 3), dtype=np.int8)
    payouts = np.zeros((6, 3), dtype=np.float32)
    for front_hits in range(6):
        for back_hits in range(3):
            level = mapping.get(f"{front_hits}+{back_hits}")
            if level:
                levels[front_hits, back_hits] = int(level)
                payouts[front_hits, back_hits] = float(
                    draw.prize_basic_payouts.get(level, fallback.get(level, 0.0)) or 0.0
                )
    return levels, payouts


def centered_log_bonus(counts: np.ndarray, *, alpha: float) -> np.ndarray:
    total = float(np.sum(counts))
    size = float(len(counts))
    probs = (counts.astype(np.float64) + float(alpha)) / max(float(alpha) * size, total + float(alpha) * size)
    return np.log(np.maximum(probs, EPS) * size).astype(np.float32)


def static_selector() -> dict[str, np.ndarray]:
    base_mask = static_front_valid_mask()
    fronts = all_front_space_numbers()[base_mask]
    tails = front_tail_masks()[base_mask]
    ranks = np.flatnonzero(base_mask).astype(np.int32) + 1
    order = np.argsort(tails, kind="stable")
    fronts = fronts[order]
    tails = tails[order]
    ranks = ranks[order]
    group_masks, starts, counts = np.unique(tails, return_index=True, return_counts=True)
    ends = starts + counts
    pair_tail_masks = np.array([tail_digit_mask(pair) for pair in ALL_BACK_PAIRS], dtype=np.uint16)
    union_mask_table = np.bitwise_or(group_masks[:, None], pair_tail_masks[None, :]).astype(np.uint16)
    bridge_table = np.zeros_like(union_mask_table, dtype=np.int8)
    for group_index, front_mask in enumerate(group_masks.tolist()):
        for pair_index, pair_mask in enumerate(pair_tail_masks.tolist()):
            bridge_table[group_index, pair_index] = int(has_cross_zone_bridge(int(front_mask), int(pair_mask)))
    return {
        "fronts": fronts,
        "ranks": ranks,
        "group_masks": group_masks.astype(np.uint16),
        "starts": starts.astype(np.int32),
        "ends": ends.astype(np.int32),
        "pair_tail_masks": pair_tail_masks,
        "union_mask_table": union_mask_table,
        "front_len_by_group": MASK_LONGEST_RUN[group_masks].astype(np.int8),
        "front_group_by_group": MASK_GROUP_COUNT[group_masks].astype(np.int8),
        "combined_len_table": MASK_LONGEST_RUN[union_mask_table].astype(np.int8),
        "combined_group_table": MASK_GROUP_COUNT[union_mask_table].astype(np.int8),
        "combined_has_run_table": MASK_HAS_RUN[union_mask_table],
        "bridge_table": bridge_table,
    }


def window_combo_catalog() -> tuple[list[dict[str, object]], np.ndarray]:
    combos: list[dict[str, object]] = []
    matrix: list[np.ndarray] = []
    for mask in range(1, 1 << len(WINDOWS)):
        keys = [WINDOW_KEYS[index] for index in range(len(WINDOW_KEYS)) if mask & (1 << index)]
        vector = np.array([1.0 if key in keys else 0.0 for key in WINDOW_KEYS], dtype=np.float32)
        combos.append(
            {
                "window_combo_id": f"wcombo_{mask:04d}",
                "window_combo_name": "+".join(keys),
                "window_keys": keys,
                "window_labels": keys,
            }
        )
        matrix.append(vector)
    return combos, np.stack(matrix, axis=0)


def cache_digest(
    source_hash: str,
    latest_issue: str,
    period_start: str,
    period_end: str,
    pair_cfg: dict[str, object],
    front_cfg: dict[str, object],
) -> str:
    payload = {
        "source_hash": source_hash,
        "latest_issue": latest_issue,
        "period_start": period_start,
        "period_end": period_end,
        "windows": WINDOWS,
        "top3_modules": TOP3_MODULES,
        "pair": pair_cfg,
        "front": front_cfg,
    }
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def module_flags(feature_mask: int) -> np.ndarray:
    return np.array([1 if feature_mask & (1 << idx) else 0 for idx in range(len(FEATURES))], dtype=np.int8)


def combo_rank_key(summary: dict[str, object]) -> tuple[float, ...]:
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


def norm_rows(matrix: np.ndarray, excluded: np.ndarray | None = None) -> np.ndarray:
    values = np.maximum(matrix.astype(np.float32, copy=True), 0.0)
    if excluded is not None:
        rows = np.arange(values.shape[0], dtype=np.int64)
        valid = excluded >= 0
        values[rows[valid], excluded[valid].astype(np.int64)] = 0.0
    sums = values.sum(axis=1, keepdims=True)
    zero_rows = sums[:, 0] <= 0.0
    if np.any(zero_rows):
        values[zero_rows] = 1.0
        if excluded is not None:
            rows = np.arange(values.shape[0], dtype=np.int64)[zero_rows]
            ex = excluded[zero_rows]
            valid = ex >= 0
            values[rows[valid], ex[valid].astype(np.int64)] = 0.0
        sums = values.sum(axis=1, keepdims=True)
    values /= sums
    return values.astype(np.float32, copy=False)


def build_cache(
    draws,
    draw_dates,
    pair_cfg: dict[str, object],
    front_cfg: dict[str, object],
    period_start: date,
    period_end: date,
    cache_path: Path,
) -> dict[str, np.ndarray]:
    if cache_path.exists():
        payload = np.load(cache_path, allow_pickle=False)
        return {key: payload[key] for key in payload.files}

    issue_indices = [index for index, draw_date in enumerate(draw_dates) if period_start <= draw_date <= period_end]
    issue_count = len(issue_indices)
    window_count = len(WINDOWS)

    front_window_scores = np.zeros((issue_count, window_count, 35), dtype=np.float32)
    pair_window_scores = np.zeros((issue_count, window_count, 66), dtype=np.float32)
    front_len_bonus = np.zeros((issue_count, window_count, 6), dtype=np.float32)
    combined_len_bonus = np.zeros((issue_count, window_count, 8), dtype=np.float32)
    front_mask_bonus = np.zeros((issue_count, window_count, MASK_SPACE), dtype=np.float32)
    combined_mask_bonus = np.zeros((issue_count, window_count, MASK_SPACE), dtype=np.float32)
    front_group_bonus = np.zeros((issue_count, window_count, 6), dtype=np.float32)
    combined_group_bonus = np.zeros((issue_count, window_count, 8), dtype=np.float32)
    bridge_bonus = np.zeros((issue_count, window_count, 2), dtype=np.float32)
    truth_fronts = np.zeros((issue_count, 5), dtype=np.int16)
    truth_backs = np.zeros((issue_count, 2), dtype=np.int16)
    issue_ids = np.empty(issue_count, dtype="<U16")
    draw_date_strs = np.empty(issue_count, dtype="<U10")
    prize_rule_modes = np.empty(issue_count, dtype="<U8")
    excluded_pair_indices = np.full(issue_count, -1, dtype=np.int16)
    prize_level_tables = np.zeros((issue_count, 6, 3), dtype=np.int8)
    payout_tables = np.zeros((issue_count, 6, 3), dtype=np.float32)

    for row_index, draw_index in enumerate(issue_indices):
        draw = draws[draw_index]
        truth_fronts[row_index] = np.array(draw.front_numbers, dtype=np.int16)
        truth_backs[row_index] = np.array(draw.back_numbers, dtype=np.int16)
        issue_ids[row_index] = str(draw.issue_id)
        draw_date_strs[row_index] = str(draw.draw_date)
        prize_rule_modes[row_index] = str(resolve_prize_rule_mode(draw))
        prize_level_tables[row_index], payout_tables[row_index] = prize_tables(draw)

        excluded_pair = least_frequent_back_pair([tuple(draws[i].back_numbers) for i in range(draw_index)])
        if excluded_pair is not None:
            excluded_pair_indices[row_index] = int(PAIR_INDEX[excluded_pair])

        for window_index, window in enumerate(WINDOWS):
            hist_idx = hist_draws(draw_index, int(window["value"]))
            history_fronts = [draws[i].front_numbers for i in hist_idx if len(draws[i].front_numbers) == 5]
            history_pairs = [draws[i].back_numbers for i in hist_idx]

            pair_prediction = predict_pair_dirichlet(
                history_pairs,
                window=max(1, len(history_pairs)),
                decay=float(pair_cfg.get("decay", 0.01)),
                gamma=float(pair_cfg.get("gamma", 1.0)),
                topk=66,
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
                include_history_fronts=False,
            )

            for number in range(1, 36):
                front_window_scores[row_index, window_index, number - 1] = float(
                    front_prediction.number_scores.get(number, 0.0)
                )
            for pair_index, pair in enumerate(ALL_BACK_PAIRS):
                pair_window_scores[row_index, window_index, pair_index] = float(
                    pair_prediction.pair_scores.get(pair, 0.0)
                )

            front_slice = np.array([tail_digit_mask(front) for front in history_fronts], dtype=np.uint16)
            combined_slice = np.array(
                [tail_digit_mask(tuple(draws[i].front_numbers) + tuple(draws[i].back_numbers)) for i in hist_idx],
                dtype=np.uint16,
            )
            bridge_slice = np.array(
                [
                    int(has_cross_zone_bridge(tail_digit_mask(draws[i].front_numbers), tail_digit_mask(draws[i].back_numbers)))
                    for i in hist_idx
                ],
                dtype=np.int8,
            )

            fl_counts = np.bincount(MASK_LONGEST_RUN[front_slice], minlength=6)
            cl_counts = np.bincount(MASK_LONGEST_RUN[combined_slice], minlength=8)
            fm_counts = np.bincount(front_slice, minlength=MASK_SPACE)
            cm_counts = np.bincount(combined_slice, minlength=MASK_SPACE)
            fg_counts = np.bincount(MASK_GROUP_COUNT[front_slice], minlength=6)
            cg_counts = np.bincount(MASK_GROUP_COUNT[combined_slice], minlength=8)
            br_counts = np.bincount(bridge_slice, minlength=2)

            front_len_bonus[row_index, window_index] = centered_log_bonus(fl_counts, alpha=1.0)
            combined_len_bonus[row_index, window_index] = centered_log_bonus(cl_counts, alpha=1.0)
            front_mask_bonus[row_index, window_index] = centered_log_bonus(fm_counts, alpha=0.1)
            combined_mask_bonus[row_index, window_index] = centered_log_bonus(cm_counts, alpha=0.1)
            front_group_bonus[row_index, window_index] = centered_log_bonus(fg_counts, alpha=1.0)
            combined_group_bonus[row_index, window_index] = centered_log_bonus(cg_counts, alpha=1.0)
            bridge_bonus[row_index, window_index] = centered_log_bonus(br_counts, alpha=1.0)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        front_window_scores=front_window_scores,
        pair_window_scores=pair_window_scores,
        front_len_bonus=front_len_bonus,
        combined_len_bonus=combined_len_bonus,
        front_mask_bonus=front_mask_bonus,
        combined_mask_bonus=combined_mask_bonus,
        front_group_bonus=front_group_bonus,
        combined_group_bonus=combined_group_bonus,
        bridge_bonus=bridge_bonus,
        truth_fronts=truth_fronts,
        truth_backs=truth_backs,
        issue_ids=issue_ids,
        draw_date_strs=draw_date_strs,
        prize_rule_modes=prize_rule_modes,
        excluded_pair_indices=excluded_pair_indices,
        prize_level_tables=prize_level_tables,
        payout_tables=payout_tables,
    )
    payload = np.load(cache_path, allow_pickle=False)
    return {key: payload[key] for key in payload.files}


def init_worker(cache_path: str, back_weight: float) -> None:
    payload = np.load(cache_path, allow_pickle=False)
    CTX.clear()
    CTX.update({key: payload[key] for key in payload.files})
    CTX["selector"] = static_selector()
    CTX["back_weight"] = float(back_weight)


def summarize_result(
    case: dict[str, object],
    total_profit: float,
    winning_ticket_count: int,
    issues_with_any_prize: int,
    total_back_atomic_hit_count: float,
    total_back_full_hit_count: float,
    total_front_hit_count: float,
    total_priority_score: float,
    atomic_counts: np.ndarray,
    prize_level_counts: np.ndarray,
    best_issue: dict[str, object] | None,
    issue_count: int,
    back_weight: float,
) -> dict[str, object]:
    atomic_named = {
        f"{front_hits}+{back_hits}": int(atomic_counts[front_hits, back_hits])
        for front_hits in range(6)
        for back_hits in range(3)
        if int(atomic_counts[front_hits, back_hits]) > 0
    }
    prize_counts_named = {
        f"level_{level}": int(prize_level_counts[level])
        for level in range(1, len(prize_level_counts))
        if int(prize_level_counts[level]) > 0
    }
    summary = {
        "window_combo_id": str(case["window_combo_id"]),
        "window_combo_name": str(case["window_combo_name"]),
        "window_keys": list(case["window_keys"]),
        "window_labels": list(case["window_labels"]),
        "combo_id": str(case["combo_id"]),
        "combo_name": str(case["combo_name"]),
        "feature_mask": int(case["feature_mask"]),
        "feature_keys": list(case["feature_keys"]),
        "feature_labels": list(case["feature_labels"]),
        "issue_count": int(issue_count),
        "ticket_count": 1,
        "total_profit": round(float(total_profit), 6),
        "roi": round(float(total_profit) / max(1.0, issue_count * 2.0), 6),
        "winning_ticket_count": int(winning_ticket_count),
        "issues_with_any_prize": int(issues_with_any_prize),
        "prize_counts_named": prize_counts_named,
        "atomic_counts": atomic_named,
        "best_issue": best_issue,
        "total_back_atomic_hit_count": round(float(total_back_atomic_hit_count), 6),
        "total_back_full_hit_count": round(float(total_back_full_hit_count), 6),
        "issues_with_back_full_cover": round(float(total_back_full_hit_count), 6),
        "total_front_hit_count": round(float(total_front_hit_count), 6),
        "total_priority_score": round(float(total_priority_score), 6),
        "sum_best_ticket_priority_score": round(float(total_priority_score), 6),
        "avg_front_hits_per_issue": round(float(total_front_hit_count) / max(1, issue_count), 6),
        "avg_back_atomic_hits_per_issue": round(float(total_back_atomic_hit_count) / max(1, issue_count), 6),
        "back_full_cover_rate": round(float(total_back_full_hit_count) / max(1, issue_count), 6),
    }
    summary["high_grade_hit_count"] = int(sum(int(summary["atomic_counts"].get(key, 0)) for key in HIGH))
    return summary


def aggregate_case_arrays(window_weights: np.ndarray) -> dict[str, np.ndarray]:
    weights = np.array(window_weights, dtype=np.float32)
    weights = weights / max(float(np.sum(weights)), 1.0)
    return {
        "front_raw": np.tensordot(CTX["front_window_scores"], weights, axes=(1, 0)).astype(np.float32),
        "pair_raw": np.tensordot(CTX["pair_window_scores"], weights, axes=(1, 0)).astype(np.float32),
        "front_len_bonus": np.tensordot(CTX["front_len_bonus"], weights, axes=(1, 0)).astype(np.float32),
        "combined_len_bonus": np.tensordot(CTX["combined_len_bonus"], weights, axes=(1, 0)).astype(np.float32),
        "front_mask_bonus": np.tensordot(CTX["front_mask_bonus"], weights, axes=(1, 0)).astype(np.float32),
        "combined_mask_bonus": np.tensordot(CTX["combined_mask_bonus"], weights, axes=(1, 0)).astype(np.float32),
        "front_group_bonus": np.tensordot(CTX["front_group_bonus"], weights, axes=(1, 0)).astype(np.float32),
        "combined_group_bonus": np.tensordot(CTX["combined_group_bonus"], weights, axes=(1, 0)).astype(np.float32),
        "bridge_bonus": np.tensordot(CTX["bridge_bonus"], weights, axes=(1, 0)).astype(np.float32),
    }


def evaluate_case(case: dict[str, object], include_rows: bool) -> tuple[dict[str, object], list[dict[str, object]] | None]:
    selector = CTX["selector"]
    back_weight = float(CTX["back_weight"])
    issue_count = int(CTX["truth_fronts"].shape[0])

    aggregates = aggregate_case_arrays(np.array(case["window_weights"], dtype=np.float32))
    front_base_scores = norm_rows(aggregates["front_raw"])
    pair_base_scores = norm_rows(aggregates["pair_raw"], CTX["excluded_pair_indices"])

    fronts = selector["fronts"]
    starts = selector["starts"]
    ends = selector["ends"]
    front_group_best_scores = np.full((issue_count, len(selector["group_masks"])), -np.inf, dtype=np.float32)
    front_group_best_indices = np.full((issue_count, len(selector["group_masks"])), -1, dtype=np.int32)
    pair_log_scores = np.full((issue_count, len(ALL_BACK_PAIRS)), -np.inf, dtype=np.float32)

    for row_index in range(issue_count):
        number_scores = np.maximum(front_base_scores[row_index], EPS)
        front_log_scores = (
            np.log(number_scores[fronts[:, 0] - 1])
            + np.log(number_scores[fronts[:, 1] - 1])
            + np.log(number_scores[fronts[:, 2] - 1])
            + np.log(number_scores[fronts[:, 3] - 1])
            + np.log(number_scores[fronts[:, 4] - 1])
        ).astype(np.float32)
        front_group_best_scores[row_index] = np.maximum.reduceat(front_log_scores, starts)
        for group_index, (start, end) in enumerate(zip(starts.tolist(), ends.tolist())):
            local_offset = int(np.argmax(front_log_scores[start:end]))
            front_group_best_indices[row_index, group_index] = int(start + local_offset)
        pair_scores = np.maximum(pair_base_scores[row_index], 0.0)
        positive = pair_scores > 0.0
        pair_log_scores[row_index, positive] = np.log(pair_scores[positive]).astype(np.float32)

    flags = module_flags(int(case["feature_mask"]))
    gate_flag = bool(flags[FEATURE_INDEX["gate_combined_tail_run"]])
    front_flags = np.array(
        [
            flags[FEATURE_INDEX["front_tail_len"]],
            flags[FEATURE_INDEX["front_tail_mask"]],
            flags[FEATURE_INDEX["front_tail_group_count"]],
        ],
        dtype=np.float32,
    )
    combined_flags = np.array(
        [
            flags[FEATURE_INDEX["combined_tail_len"]],
            flags[FEATURE_INDEX["combined_tail_mask"]],
            flags[FEATURE_INDEX["combined_tail_group_count"]],
            flags[FEATURE_INDEX["cross_zone_bridge"]],
        ],
        dtype=np.float32,
    )

    rows: list[dict[str, object]] = []
    total_profit = 0.0
    winning_ticket_count = 0
    issues_with_any_prize = 0
    total_back_atomic_hit_count = 0.0
    total_back_full_hit_count = 0.0
    total_front_hit_count = 0.0
    total_priority_score = 0.0
    atomic_counts = np.zeros((6, 3), dtype=np.int32)
    prize_level_counts = np.zeros(10, dtype=np.int32)
    best_issue_profit = -np.inf
    best_issue_payload: dict[str, object] | None = None

    for issue_index in range(issue_count):
        front_bonus = (
            front_flags[0] * aggregates["front_len_bonus"][issue_index][selector["front_len_by_group"]]
            + front_flags[1] * aggregates["front_mask_bonus"][issue_index][selector["group_masks"]]
            + front_flags[2] * aggregates["front_group_bonus"][issue_index][selector["front_group_by_group"]]
        )
        combined_bonus = (
            combined_flags[0] * aggregates["combined_len_bonus"][issue_index][selector["combined_len_table"]]
            + combined_flags[1] * aggregates["combined_mask_bonus"][issue_index][selector["union_mask_table"]]
            + combined_flags[2] * aggregates["combined_group_bonus"][issue_index][selector["combined_group_table"]]
            + combined_flags[3] * aggregates["bridge_bonus"][issue_index][selector["bridge_table"]]
        )
        total_scores = (
            front_group_best_scores[issue_index][:, None]
            + front_bonus[:, None]
            + combined_bonus
            + float(back_weight) * pair_log_scores[issue_index][None, :]
        )
        if gate_flag:
            total_scores = np.where(selector["combined_has_run_table"], total_scores, -np.inf)

        flat_index = int(np.argmax(total_scores))
        best_group = int(flat_index // len(ALL_BACK_PAIRS))
        best_pair = int(flat_index % len(ALL_BACK_PAIRS))
        chosen_front_index = int(front_group_best_indices[issue_index, best_group])
        chosen_front = selector["fronts"][chosen_front_index]
        chosen_pair = PAIR_ARRAY[best_pair]
        truth_front = CTX["truth_fronts"][issue_index]
        truth_back = CTX["truth_backs"][issue_index]
        front_hits = int(np.isin(chosen_front, truth_front).sum())
        back_hits = int(np.isin(chosen_pair, truth_back).sum())
        prize_levels = CTX["prize_level_tables"][issue_index]
        payouts = CTX["payout_tables"][issue_index]
        prize_level_int = int(prize_levels[front_hits, back_hits])
        prize_level = str(prize_level_int) if prize_level_int > 0 else None
        ticket_revenue = float(payouts[front_hits, back_hits])
        ticket_profit = ticket_revenue - 2.0

        total_profit += ticket_profit
        total_back_atomic_hit_count += back_hits
        total_back_full_hit_count += float(back_hits == 2)
        total_front_hit_count += front_hits
        total_priority_score += front_hits + float(back_weight) * back_hits
        atomic_counts[front_hits, back_hits] += 1
        if prize_level_int > 0:
            winning_ticket_count += 1
            issues_with_any_prize += 1
            prize_level_counts[prize_level_int] += 1
        if ticket_profit > best_issue_profit:
            best_issue_profit = ticket_profit
            best_issue_payload = {
                "issue_id": str(CTX["issue_ids"][issue_index]),
                "draw_date": str(CTX["draw_date_strs"][issue_index]),
                "ticket_profit": round(float(ticket_profit), 6),
                "ticket_revenue": round(float(ticket_revenue), 6),
            }
        if include_rows:
            rows.append(
                {
                    "issue_id": str(CTX["issue_ids"][issue_index]),
                    "draw_date": str(CTX["draw_date_strs"][issue_index]),
                    "prize_rule_mode": str(CTX["prize_rule_modes"][issue_index]),
                    "truth_front": truth_front.astype(int).tolist(),
                    "truth_back": truth_back.astype(int).tolist(),
                    "ticket_front": chosen_front.astype(int).tolist(),
                    "ticket_back": chosen_pair.astype(int).tolist(),
                    "front_hits": front_hits,
                    "back_hits": back_hits,
                    "atomic": f"{front_hits}+{back_hits}",
                    "prize_level": prize_level,
                    "prize_name": PRIZE_LEVEL_LABELS.get(prize_level, prize_level) if prize_level else None,
                    "ticket_revenue": round(float(ticket_revenue), 6),
                    "ticket_profit": round(float(ticket_profit), 6),
                    "selection_mode": "window_combo_feature_top3_exact",
                    "ticket_selection_meta": {
                        "front_rank": int(selector["ranks"][chosen_front_index]),
                        "back_rank": int(best_pair + 1),
                        "chosen_total_score_log": round(float(total_scores[best_group, best_pair]), 12),
                        "gate_combined_tail_run": gate_flag,
                    },
                }
            )

    summary = summarize_result(
        case=case,
        total_profit=total_profit,
        winning_ticket_count=winning_ticket_count,
        issues_with_any_prize=issues_with_any_prize,
        total_back_atomic_hit_count=total_back_atomic_hit_count,
        total_back_full_hit_count=total_back_full_hit_count,
        total_front_hit_count=total_front_hit_count,
        total_priority_score=total_priority_score,
        atomic_counts=atomic_counts,
        prize_level_counts=prize_level_counts,
        best_issue=best_issue_payload,
        issue_count=issue_count,
        back_weight=back_weight,
    )
    return summary, rows if include_rows else None


def eval_chunk(task: dict[str, object]) -> list[dict[str, object]]:
    cases = list(task["cases"])
    return [evaluate_case(case, include_rows=False)[0] for case in cases]


def build_cases() -> list[dict[str, object]]:
    window_combos, combo_matrix = window_combo_catalog()
    cases: list[dict[str, object]] = []
    for combo_index, window_combo in enumerate(window_combos):
        window_weights = combo_matrix[combo_index].astype(np.float32)
        for module in TOP3_MODULES:
            flags = module_flags(int(module["feature_mask"]))
            feature_keys = [FEATURES[idx]["key"] for idx in range(len(FEATURES)) if flags[idx]]
            feature_labels = [FEATURES[idx]["label"] for idx in range(len(FEATURES)) if flags[idx]]
            cases.append(
                {
                    **window_combo,
                    "window_weights": window_weights.tolist(),
                    "combo_id": str(module["combo_id"]),
                    "combo_name": "baseline" if not feature_keys else "+".join(feature_keys),
                    "feature_mask": int(module["feature_mask"]),
                    "feature_keys": feature_keys,
                    "feature_labels": feature_labels,
                }
            )
    return cases


def run_period(
    *,
    draws,
    draw_dates,
    source_hash: str,
    pair_cfg: dict[str, object],
    front_cfg: dict[str, object],
    cache_root: Path,
    period_start: date,
    period_end: date,
    back_weight: float,
    workers: int,
    chunk_size: int,
) -> dict[str, object]:
    digest = cache_digest(
        source_hash=source_hash,
        latest_issue=str(draws[-1].issue_id),
        period_start=period_start.isoformat(),
        period_end=period_end.isoformat(),
        pair_cfg=pair_cfg,
        front_cfg=front_cfg,
    )
    cache_path = cache_root / f"window_combo_feature_top3_{digest}.npz"
    build_cache(draws, draw_dates, pair_cfg, front_cfg, period_start, period_end, cache_path)

    cases = build_cases()
    case_lookup = {(str(case["window_combo_id"]), str(case["combo_id"])): case for case in cases}
    size = max(1, int(chunk_size))
    tasks = [{"cases": cases[start : start + size]} for start in range(0, len(cases), size)]
    ranked_results: list[dict[str, object]] = []

    with ProcessPoolExecutor(
        max_workers=max(1, int(workers)),
        initializer=init_worker,
        initargs=(str(cache_path), float(back_weight)),
    ) as executor:
        future_map = {executor.submit(eval_chunk, task): task for task in tasks}
        for future in as_completed(future_map):
            ranked_results.extend(future.result())

    ranked_results = sorted(ranked_results, key=combo_rank_key, reverse=True)
    best_case_summary = ranked_results[0]
    best_case = case_lookup[(str(best_case_summary["window_combo_id"]), str(best_case_summary["combo_id"]))]
    init_worker(str(cache_path), float(back_weight))
    best_summary, best_rows = evaluate_case(best_case, include_rows=True)
    best_summary["window_weights"] = list(best_case["window_weights"])
    return {
        "period_start": period_start.isoformat(),
        "period_end": period_end.isoformat(),
        "result_count": len(ranked_results),
        "ranked_results": ranked_results,
        "best": best_summary,
        "best_rows": best_rows,
    }


def next_issue_id(draws) -> str:
    numeric_ids = [int(draw.issue_id) for draw in draws if str(draw.issue_id).isdigit()]
    return str(max(numeric_ids) + 1)


def build_prediction(
    *,
    draws,
    case: dict[str, object],
    pair_cfg: dict[str, object],
    front_cfg: dict[str, object],
    back_weight: float,
) -> dict[str, object]:
    selector = static_selector()
    window_weights = np.array(case["window_weights"], dtype=np.float32)
    window_weights = window_weights / max(float(np.sum(window_weights)), 1.0)

    front_score_acc = np.zeros(35, dtype=np.float64)
    pair_score_acc = np.zeros(66, dtype=np.float64)
    front_len_acc = np.zeros(6, dtype=np.float64)
    combined_len_acc = np.zeros(8, dtype=np.float64)
    front_mask_acc = np.zeros(MASK_SPACE, dtype=np.float64)
    combined_mask_acc = np.zeros(MASK_SPACE, dtype=np.float64)
    front_group_acc = np.zeros(6, dtype=np.float64)
    combined_group_acc = np.zeros(8, dtype=np.float64)
    bridge_acc = np.zeros(2, dtype=np.float64)

    history_fronts = [draw.front_numbers for draw in draws if len(draw.front_numbers) == 5]
    history_pairs = [draw.back_numbers for draw in draws]
    all_front_masks = np.array([tail_digit_mask(front) for front in history_fronts], dtype=np.uint16)
    all_pair_masks = np.array([tail_digit_mask(pair) for pair in history_pairs], dtype=np.uint16)
    all_combined_masks = np.bitwise_or(all_front_masks, all_pair_masks).astype(np.uint16)
    all_bridge = np.array(
        [
            int(has_cross_zone_bridge(int(front_mask), int(pair_mask)))
            for front_mask, pair_mask in zip(all_front_masks.tolist(), all_pair_masks.tolist())
        ],
        dtype=np.int8,
    )

    for weight, window in zip(window_weights.tolist(), WINDOWS):
        if float(weight) <= 0.0:
            continue
        idx = hist_draws(len(draws), int(window["value"]))
        local_fronts = [draws[i].front_numbers for i in idx if len(draws[i].front_numbers) == 5]
        local_pairs = [draws[i].back_numbers for i in idx]

        pair_prediction = predict_pair_dirichlet(
            local_pairs,
            window=max(1, len(local_pairs)),
            decay=float(pair_cfg.get("decay", 0.01)),
            gamma=float(pair_cfg.get("gamma", 1.0)),
            topk=66,
            recency_layers=None,
        )
        front_prediction = predict_front_dirichlet(
            local_fronts,
            window=max(1, len(local_fronts)),
            decay=float(front_cfg.get("decay", 0.01)),
            alpha=float(front_cfg.get("alpha", 1.0)),
            gap_beta=0.0,
            number_pool_size=int(front_cfg.get("number_pool_size", 8)),
            topk=1,
            recency_layers=None,
            include_history_fronts=False,
        )

        scalar = float(weight)
        for pair_index, pair in enumerate(ALL_BACK_PAIRS):
            pair_score_acc[pair_index] += scalar * float(pair_prediction.pair_scores.get(pair, 0.0))
        for number in range(1, 36):
            front_score_acc[number - 1] += scalar * float(front_prediction.number_scores.get(number, 0.0))

        front_slice = all_front_masks[idx]
        combined_slice = all_combined_masks[idx]
        bridge_slice = all_bridge[idx]
        front_len_acc += scalar * centered_log_bonus(np.bincount(MASK_LONGEST_RUN[front_slice], minlength=6), alpha=1.0)
        combined_len_acc += scalar * centered_log_bonus(np.bincount(MASK_LONGEST_RUN[combined_slice], minlength=8), alpha=1.0)
        front_mask_acc += scalar * centered_log_bonus(np.bincount(front_slice, minlength=MASK_SPACE), alpha=0.1)
        combined_mask_acc += scalar * centered_log_bonus(np.bincount(combined_slice, minlength=MASK_SPACE), alpha=0.1)
        front_group_acc += scalar * centered_log_bonus(np.bincount(MASK_GROUP_COUNT[front_slice], minlength=6), alpha=1.0)
        combined_group_acc += scalar * centered_log_bonus(np.bincount(MASK_GROUP_COUNT[combined_slice], minlength=8), alpha=1.0)
        bridge_acc += scalar * centered_log_bonus(np.bincount(bridge_slice, minlength=2), alpha=1.0)

    front_scores = norm_rows(front_score_acc[None, :])[0]
    excluded_pair = least_frequent_back_pair(history_pairs)
    excluded_pair_index = np.array([PAIR_INDEX[excluded_pair]]) if excluded_pair is not None else np.array([-1], dtype=np.int16)
    pair_scores = norm_rows(pair_score_acc[None, :], excluded_pair_index)[0]

    flags = module_flags(int(case["feature_mask"]))
    gate_flag = bool(flags[FEATURE_INDEX["gate_combined_tail_run"]])
    front_flags = np.array(
        [
            flags[FEATURE_INDEX["front_tail_len"]],
            flags[FEATURE_INDEX["front_tail_mask"]],
            flags[FEATURE_INDEX["front_tail_group_count"]],
        ],
        dtype=np.float32,
    )
    combined_flags = np.array(
        [
            flags[FEATURE_INDEX["combined_tail_len"]],
            flags[FEATURE_INDEX["combined_tail_mask"]],
            flags[FEATURE_INDEX["combined_tail_group_count"]],
            flags[FEATURE_INDEX["cross_zone_bridge"]],
        ],
        dtype=np.float32,
    )

    fronts = selector["fronts"]
    front_tail_all = front_tail_masks()[static_front_valid_mask()]
    front_group_index = np.searchsorted(selector["group_masks"], front_tail_all)
    number_scores = np.maximum(front_scores, EPS)
    front_log_scores = (
        np.log(number_scores[fronts[:, 0] - 1])
        + np.log(number_scores[fronts[:, 1] - 1])
        + np.log(number_scores[fronts[:, 2] - 1])
        + np.log(number_scores[fronts[:, 3] - 1])
        + np.log(number_scores[fronts[:, 4] - 1])
    ).astype(np.float32)
    front_bonus_group = (
        front_flags[0] * front_len_acc[selector["front_len_by_group"]]
        + front_flags[1] * front_mask_acc[selector["group_masks"]]
        + front_flags[2] * front_group_acc[selector["front_group_by_group"]]
    ).astype(np.float32)
    front_bonus_all = front_bonus_group[front_group_index]

    pair_positive = np.maximum(pair_scores, 0.0)
    pair_log_scores = np.full(len(pair_scores), -np.inf, dtype=np.float32)
    positive = pair_positive > 0.0
    pair_log_scores[positive] = np.log(pair_positive[positive]).astype(np.float32)

    combined_bonus_table = (
        combined_flags[0] * combined_len_acc[selector["combined_len_table"]]
        + combined_flags[1] * combined_mask_acc[selector["union_mask_table"]]
        + combined_flags[2] * combined_group_acc[selector["combined_group_table"]]
        + combined_flags[3] * bridge_acc[selector["bridge_table"]]
    ).astype(np.float32)

    total_scores = (
        front_log_scores[:, None]
        + front_bonus_all[:, None]
        + combined_bonus_table[front_group_index]
        + float(back_weight) * pair_log_scores[None, :]
    ).astype(np.float32)
    if gate_flag:
        total_scores = np.where(selector["combined_has_run_table"][front_group_index], total_scores, -np.inf)

    history_exact = {(tuple(draw.front_numbers), tuple(draw.back_numbers)) for draw in draws}
    front_lookup = {tuple(front.tolist()): idx for idx, front in enumerate(fronts)}
    for hist_front, hist_back in history_exact:
        front_idx = front_lookup.get(hist_front)
        pair_idx = PAIR_INDEX.get(tuple(int(x) for x in hist_back))
        if front_idx is not None and pair_idx is not None:
            total_scores[int(front_idx), int(pair_idx)] = -np.inf

    flat_index = int(np.argmax(total_scores))
    front_index = int(flat_index // len(ALL_BACK_PAIRS))
    pair_index = int(flat_index % len(ALL_BACK_PAIRS))
    chosen_front = fronts[front_index]
    chosen_pair = PAIR_ARRAY[pair_index]

    return {
        "predicted_issue_id": next_issue_id(draws),
        "source_latest_issue": str(draws[-1].issue_id),
        "source_latest_draw_date": str(draws[-1].draw_date),
        "source_history_count": len(draws),
        "selection_mode": "window_combo_feature_top3_exact",
        "window_combo_id": str(case["window_combo_id"]),
        "window_combo_name": str(case["window_combo_name"]),
        "window_keys": list(case["window_keys"]),
        "window_labels": list(case["window_labels"]),
        "combo_id": str(case["combo_id"]),
        "combo_name": str(case["combo_name"]),
        "feature_mask": int(case["feature_mask"]),
        "feature_keys": list(case["feature_keys"]),
        "feature_labels": list(case["feature_labels"]),
        "ticket_front": chosen_front.astype(int).tolist(),
        "ticket_back": chosen_pair.astype(int).tolist(),
        "ticket_selection_meta": {
            "front_rank": int(selector["ranks"][front_index]),
            "back_rank": int(pair_index + 1),
            "chosen_total_score_log": round(float(total_scores[front_index, pair_index]), 12),
            "gate_combined_tail_run": gate_flag,
            "excluded_exact_history_ticket_count": len(history_exact),
            "hard_excluded_pairs": [list(excluded_pair)] if excluded_pair is not None else [],
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Exact all-combo window x top3-feature ablation")
    parser.add_argument("--source-file", default=None)
    parser.add_argument("--selection-start", default="2023-01-01")
    parser.add_argument("--selection-end", default="2025-12-31")
    parser.add_argument("--validation-start", default="2026-01-01")
    parser.add_argument("--validation-end", default="2026-12-31")
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--chunk-size", type=int, default=8)
    parser.add_argument("--back-weight", type=float, default=3.0)
    args = parser.parse_args()

    config = AppConfig(ROOT_DIR)
    paths = PathManager(config)
    paths.ensure_dirs()
    setup_logging(paths.logs_dir, level=str(config.get("app.log_level", "INFO")))

    source_file = resolve_source_file(
        ROOT_DIR,
        source_file=args.source_file,
        pattern=str(config.get("backtest.source_pattern", "data/raw/dlt_clean_*.json")),
    )
    source_hash = file_sha256(source_file)
    rows = load_clean_rows(source_file)
    draws = attach_rule_versions(
        normalize_back_draw_rows(rows, source_file, source_hash),
        list(config.get("backtest.rule_versions", [])),
    )
    draw_dates = [iso_date(draw.draw_date) for draw in draws]
    pair_cfg = dict(config.get("backtest.pair", {}))
    front_cfg = dict(config.get("backtest.front", {}))

    cache_root = paths.processed_dir / "window_combo_feature_top3_exact"
    cache_root.mkdir(parents=True, exist_ok=True)

    start_selection = time.perf_counter()
    selection = run_period(
        draws=draws,
        draw_dates=draw_dates,
        source_hash=source_hash,
        pair_cfg=pair_cfg,
        front_cfg=front_cfg,
        cache_root=cache_root,
        period_start=iso_date(args.selection_start),
        period_end=iso_date(args.selection_end),
        back_weight=float(args.back_weight),
        workers=int(args.workers),
        chunk_size=int(args.chunk_size),
    )
    selection_runtime = round(time.perf_counter() - start_selection, 3)

    start_validation = time.perf_counter()
    validation = run_period(
        draws=draws,
        draw_dates=draw_dates,
        source_hash=source_hash,
        pair_cfg=pair_cfg,
        front_cfg=front_cfg,
        cache_root=cache_root,
        period_start=iso_date(args.validation_start),
        period_end=iso_date(args.validation_end),
        back_weight=float(args.back_weight),
        workers=int(args.workers),
        chunk_size=int(args.chunk_size),
    )
    validation_runtime = round(time.perf_counter() - start_validation, 3)

    selected_pair_validation = next(
        item
        for item in validation["ranked_results"]
        if (
            str(item["window_combo_id"]),
            str(item["combo_id"]),
        )
        == (
            str(selection["best"]["window_combo_id"]),
            str(selection["best"]["combo_id"]),
        )
    )

    prediction = build_prediction(
        draws=draws,
        case=selection["best"],
        pair_cfg=pair_cfg,
        front_cfg=front_cfg,
        back_weight=float(args.back_weight),
    )

    window_combo_count = len(window_combo_catalog()[0])
    payload = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "source_file": str(source_file),
        "source_hash": source_hash,
        "source_issue_count": len(draws),
        "source_latest_issue": str(draws[-1].issue_id),
        "source_latest_draw_date": str(draws[-1].draw_date),
        "candidate_window_combo_count": window_combo_count,
        "candidate_feature_modules": [dict(item) for item in TOP3_MODULES],
        "selection_runtime_sec": selection_runtime,
        "validation_runtime_sec": validation_runtime,
        "ranking_rule": {
            "high_grade_threshold": "4+1",
            "priority_order": list(HIGH),
            "tie_breakers": [
                "total_profit",
                "winning_ticket_count",
                "issues_with_any_prize",
                "total_priority_score",
                "total_back_full_hit_count",
                "total_front_hit_count",
            ],
        },
        "selection": selection,
        "validation": validation,
        "selected_pair_validation": selected_pair_validation,
        "prediction": prediction,
    }

    reports_dir = paths.reports_dir / "window_combo_feature_top3_exact"
    reports_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = reports_dir / f"window_combo_feature_top3_exact_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)

    json_path = run_dir / "window_combo_feature_top3_exact.json"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    (reports_dir / "window_combo_feature_top3_exact_latest.json").write_text(
        json_path.read_text(encoding="utf-8"),
        encoding="utf-8",
    )

    selection_rows_path = run_dir / "selection_best_rows.jsonl"
    with selection_rows_path.open("w", encoding="utf-8") as handle:
        for row in selection["best_rows"]:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    (reports_dir / "selection_best_rows_latest.jsonl").write_text(
        selection_rows_path.read_text(encoding="utf-8"),
        encoding="utf-8",
    )

    validation_rows_path = run_dir / "validation_best_rows.jsonl"
    with validation_rows_path.open("w", encoding="utf-8") as handle:
        for row in validation["best_rows"]:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    (reports_dir / "validation_best_rows_latest.jsonl").write_text(
        validation_rows_path.read_text(encoding="utf-8"),
        encoding="utf-8",
    )

    prediction_dir = paths.reports_dir / "predictions"
    prediction_dir.mkdir(parents=True, exist_ok=True)
    prediction_path = run_dir / f"predict_{prediction['predicted_issue_id']}_window_combo_feature_top3_exact.json"
    prediction_path.write_text(json.dumps(prediction, ensure_ascii=False, indent=2), encoding="utf-8")
    (prediction_dir / f"predict_{prediction['predicted_issue_id']}_window_combo_feature_top3_exact.json").write_text(
        prediction_path.read_text(encoding="utf-8"),
        encoding="utf-8",
    )

    print(
        json.dumps(
            {
                "selection_best": selection["best"],
                "selected_pair_validation": selected_pair_validation,
                "validation_best": validation["best"],
                "prediction": prediction,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
