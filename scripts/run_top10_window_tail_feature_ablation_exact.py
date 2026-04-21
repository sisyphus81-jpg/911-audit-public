from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.dlt_back.clean import attach_rule_versions, normalize_back_draw_rows  # noqa: E402
from src.dlt_back.generate.exhaustive_single import (  # noqa: E402
    EPS,
    all_front_space_numbers,
    front_tail_masks,
    static_front_valid_mask,
)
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


BASIS_WINDOWS = (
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

FEATURES = (
    {"key": "gate_combined_tail_run", "label": "gate_combined_tail_run", "family": "gate"},
    {"key": "front_tail_len", "label": "front_tail_len", "family": "front"},
    {"key": "combined_tail_len", "label": "combined_tail_len", "family": "combined"},
    {"key": "front_tail_mask", "label": "front_tail_mask", "family": "front"},
    {"key": "combined_tail_mask", "label": "combined_tail_mask", "family": "combined"},
    {"key": "front_tail_group_count", "label": "front_tail_group_count", "family": "front"},
    {"key": "combined_tail_group_count", "label": "combined_tail_group_count", "family": "combined"},
    {"key": "cross_zone_bridge", "label": "cross_zone_bridge", "family": "combined"},
)

FEATURE_INDEX = {item["key"]: idx for idx, item in enumerate(FEATURES)}
PAIR_ARRAY = np.array(ALL_BACK_PAIRS, dtype=np.int16)
PAIR_INDEX = {pair: idx for idx, pair in enumerate(ALL_BACK_PAIRS)}
HIGH = ("5+2", "5+1", "5+0", "4+2", "4+1")

MASK_SPACE = 1 << 10
MASK_LONGEST_RUN = np.zeros(MASK_SPACE, dtype=np.int8)
MASK_GROUP_COUNT = np.zeros(MASK_SPACE, dtype=np.int8)
MASK_HAS_RUN = np.zeros(MASK_SPACE, dtype=np.bool_)

for mask in range(MASK_SPACE):
    bits = [idx for idx in range(10) if mask & (1 << idx)]
    if not bits:
        continue
    current = 1
    best = 1
    groups = 1
    for first, second in zip(bits, bits[1:]):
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


def d(value: str) -> date:
    return date.fromisoformat(str(value))


def hist_draws(current_index: int, count: int) -> slice:
    start = max(0, int(current_index) - int(count))
    return slice(start, int(current_index))


def tail_digit_mask(numbers: tuple[int, ...] | list[int]) -> int:
    mask = 0
    for number in numbers:
        mask |= 1 << (int(number) % 10)
    return mask


def has_cross_zone_bridge(front_mask: int, back_mask: int) -> int:
    for digit in range(9):
        left = 1 << digit
        right = 1 << (digit + 1)
        front_left = bool(front_mask & left)
        front_right = bool(front_mask & right)
        back_left = bool(back_mask & left)
        back_right = bool(back_mask & right)
        if (front_left and back_right) or (back_left and front_right):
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


@dataclass(slots=True)
class SelectorStatic:
    fronts: np.ndarray
    ranks: np.ndarray
    group_masks: np.ndarray
    starts: np.ndarray
    ends: np.ndarray
    pair_tail_masks: np.ndarray
    union_mask_table: np.ndarray
    front_len_by_group: np.ndarray
    front_group_by_group: np.ndarray
    combined_len_table: np.ndarray
    combined_group_table: np.ndarray
    combined_has_run_table: np.ndarray
    bridge_table: np.ndarray


def init_selector() -> SelectorStatic:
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
    front_len_by_group = MASK_LONGEST_RUN[group_masks].astype(np.int8)
    front_group_by_group = MASK_GROUP_COUNT[group_masks].astype(np.int8)
    combined_len_table = MASK_LONGEST_RUN[union_mask_table].astype(np.int8)
    combined_group_table = MASK_GROUP_COUNT[union_mask_table].astype(np.int8)
    combined_has_run_table = MASK_HAS_RUN[union_mask_table]
    bridge_table = np.zeros_like(union_mask_table, dtype=np.int8)
    for group_index, front_mask in enumerate(group_masks.tolist()):
        for pair_index, pair_mask in enumerate(pair_tail_masks.tolist()):
            bridge_table[group_index, pair_index] = int(has_cross_zone_bridge(int(front_mask), int(pair_mask)))
    return SelectorStatic(
        fronts=fronts,
        ranks=ranks,
        group_masks=group_masks.astype(np.uint16),
        starts=starts.astype(np.int32),
        ends=ends.astype(np.int32),
        pair_tail_masks=pair_tail_masks,
        union_mask_table=union_mask_table,
        front_len_by_group=front_len_by_group,
        front_group_by_group=front_group_by_group,
        combined_len_table=combined_len_table,
        combined_group_table=combined_group_table,
        combined_has_run_table=combined_has_run_table,
        bridge_table=bridge_table,
    )


def feature_catalog() -> list[dict[str, object]]:
    combos: list[dict[str, object]] = []
    for mask in range(1 << len(FEATURES)):
        keys = [FEATURES[index]["key"] for index in range(len(FEATURES)) if mask & (1 << index)]
        combos.append(
            {
                "combo_id": f"feat_{mask:03d}",
                "feature_mask": int(mask),
                "feature_keys": keys,
                "feature_labels": [
                    FEATURES[index]["label"] for index in range(len(FEATURES)) if mask & (1 << index)
                ],
                "combo_name": "baseline" if not keys else "+".join(keys),
            }
        )
    return combos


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
        "basis_windows": BASIS_WINDOWS,
        "features": FEATURES,
        "pair": pair_cfg,
        "front": front_cfg,
        "mask_alpha": 0.1,
        "coarse_alpha": 1.0,
        "bool_alpha": 1.0,
    }
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def build_cache(draws, draw_dates, pair_cfg: dict, front_cfg: dict, period_start: date, period_end: date, cache_path: Path):
    if cache_path.exists():
        payload = np.load(cache_path, allow_pickle=False)
        return {key: payload[key] for key in payload.files}

    selector = init_selector()
    issue_indices = [index for index, draw_date in enumerate(draw_dates) if period_start <= draw_date <= period_end]
    issue_count = len(issue_indices)
    front_base_scores = np.zeros((issue_count, 35), dtype=np.float32)
    pair_base_scores = np.zeros((issue_count, 66), dtype=np.float32)
    front_len_bonus = np.zeros((issue_count, 6), dtype=np.float32)
    combined_len_bonus = np.zeros((issue_count, 8), dtype=np.float32)
    front_mask_bonus = np.zeros((issue_count, MASK_SPACE), dtype=np.float32)
    combined_mask_bonus = np.zeros((issue_count, MASK_SPACE), dtype=np.float32)
    front_group_bonus = np.zeros((issue_count, 6), dtype=np.float32)
    combined_group_bonus = np.zeros((issue_count, 8), dtype=np.float32)
    bridge_bonus = np.zeros((issue_count, 2), dtype=np.float32)
    truth_fronts = np.zeros((issue_count, 5), dtype=np.int16)
    truth_backs = np.zeros((issue_count, 2), dtype=np.int16)
    issue_ids = np.empty(issue_count, dtype="<U16")
    draw_date_strs = np.empty(issue_count, dtype="<U10")
    prize_rule_modes = np.empty(issue_count, dtype="<U8")
    excluded_pair_indices = np.full(issue_count, -1, dtype=np.int16)
    prize_level_tables = np.zeros((issue_count, 6, 3), dtype=np.int8)
    payout_tables = np.zeros((issue_count, 6, 3), dtype=np.float32)

    all_history_fronts = [draw.front_numbers for draw in draws if len(draw.front_numbers) == 5]
    all_history_pairs = [draw.back_numbers for draw in draws]
    front_masks = np.array([tail_digit_mask(draw.front_numbers) for draw in draws], dtype=np.uint16)
    pair_masks = np.array([tail_digit_mask(draw.back_numbers) for draw in draws], dtype=np.uint16)
    combined_masks = np.bitwise_or(front_masks, pair_masks).astype(np.uint16)
    front_lens = MASK_LONGEST_RUN[front_masks].astype(np.int8)
    combined_lens = MASK_LONGEST_RUN[combined_masks].astype(np.int8)
    front_groups = MASK_GROUP_COUNT[front_masks].astype(np.int8)
    combined_groups = MASK_GROUP_COUNT[combined_masks].astype(np.int8)
    bridge_flags = np.array(
        [has_cross_zone_bridge(int(front_mask), int(pair_mask)) for front_mask, pair_mask in zip(front_masks.tolist(), pair_masks.tolist())],
        dtype=np.int8,
    )

    for row_index, draw_index in enumerate(issue_indices):
        draw = draws[draw_index]
        truth_fronts[row_index] = np.array(draw.front_numbers, dtype=np.int16)
        truth_backs[row_index] = np.array(draw.back_numbers, dtype=np.int16)
        issue_ids[row_index] = str(draw.issue_id)
        draw_date_strs[row_index] = str(draw.draw_date)
        prize_rule_modes[row_index] = str(resolve_prize_rule_mode(draw))
        prize_level_tables[row_index], payout_tables[row_index] = prize_tables(draw)

        excluded_pair = least_frequent_back_pair(all_history_pairs[:draw_index])
        if excluded_pair is not None:
            excluded_pair_indices[row_index] = int(PAIR_INDEX[excluded_pair])

        front_score_acc = np.zeros(35, dtype=np.float64)
        pair_score_acc = np.zeros(66, dtype=np.float64)
        feature_front_len_acc = np.zeros(6, dtype=np.float64)
        feature_combined_len_acc = np.zeros(8, dtype=np.float64)
        feature_front_mask_acc = np.zeros(MASK_SPACE, dtype=np.float64)
        feature_combined_mask_acc = np.zeros(MASK_SPACE, dtype=np.float64)
        feature_front_group_acc = np.zeros(6, dtype=np.float64)
        feature_combined_group_acc = np.zeros(8, dtype=np.float64)
        feature_bridge_acc = np.zeros(2, dtype=np.float64)

        for window in BASIS_WINDOWS:
            history_slice = hist_draws(draw_index, int(window["value"]))
            history_fronts = all_history_fronts[history_slice]
            history_pairs = all_history_pairs[history_slice]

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
                front_score_acc[number - 1] += float(front_prediction.number_scores.get(number, 0.0))
            for pair_index, pair in enumerate(ALL_BACK_PAIRS):
                pair_score_acc[pair_index] += float(pair_prediction.pair_scores.get(pair, 0.0))

            fm_counts = np.bincount(front_masks[history_slice], minlength=MASK_SPACE)
            cm_counts = np.bincount(combined_masks[history_slice], minlength=MASK_SPACE)
            fl_counts = np.bincount(front_lens[history_slice], minlength=6)
            cl_counts = np.bincount(combined_lens[history_slice], minlength=8)
            fg_counts = np.bincount(front_groups[history_slice], minlength=6)
            cg_counts = np.bincount(combined_groups[history_slice], minlength=8)
            br_counts = np.bincount(bridge_flags[history_slice], minlength=2)

            feature_front_len_acc += centered_log_bonus(fl_counts, alpha=1.0)
            feature_combined_len_acc += centered_log_bonus(cl_counts, alpha=1.0)
            feature_front_mask_acc += centered_log_bonus(fm_counts, alpha=0.1)
            feature_combined_mask_acc += centered_log_bonus(cm_counts, alpha=0.1)
            feature_front_group_acc += centered_log_bonus(fg_counts, alpha=1.0)
            feature_combined_group_acc += centered_log_bonus(cg_counts, alpha=1.0)
            feature_bridge_acc += centered_log_bonus(br_counts, alpha=1.0)

        window_count = float(len(BASIS_WINDOWS))
        front_base_scores[row_index] = (front_score_acc / max(window_count, 1.0)).astype(np.float32)
        pair_base_scores[row_index] = (pair_score_acc / max(window_count, 1.0)).astype(np.float32)
        front_len_bonus[row_index] = (feature_front_len_acc / max(window_count, 1.0)).astype(np.float32)
        combined_len_bonus[row_index] = (feature_combined_len_acc / max(window_count, 1.0)).astype(np.float32)
        front_mask_bonus[row_index] = (feature_front_mask_acc / max(window_count, 1.0)).astype(np.float32)
        combined_mask_bonus[row_index] = (feature_combined_mask_acc / max(window_count, 1.0)).astype(np.float32)
        front_group_bonus[row_index] = (feature_front_group_acc / max(window_count, 1.0)).astype(np.float32)
        combined_group_bonus[row_index] = (feature_combined_group_acc / max(window_count, 1.0)).astype(np.float32)
        bridge_bonus[row_index] = (feature_bridge_acc / max(window_count, 1.0)).astype(np.float32)

    normalized_front = np.maximum(front_base_scores, 0.0)
    front_sums = normalized_front.sum(axis=1, keepdims=True)
    zero_front = front_sums[:, 0] <= 0.0
    if np.any(zero_front):
        normalized_front[zero_front] = 1.0
        front_sums = normalized_front.sum(axis=1, keepdims=True)
    normalized_front = (normalized_front / front_sums).astype(np.float32)

    normalized_pair = np.maximum(pair_base_scores, 0.0)
    rows = np.arange(issue_count, dtype=np.int64)
    valid_excluded = excluded_pair_indices >= 0
    normalized_pair[rows[valid_excluded], excluded_pair_indices[valid_excluded].astype(np.int64)] = 0.0
    pair_sums = normalized_pair.sum(axis=1, keepdims=True)
    zero_pair = pair_sums[:, 0] <= 0.0
    if np.any(zero_pair):
        normalized_pair[zero_pair] = 1.0
        zero_rows = np.arange(issue_count, dtype=np.int64)[zero_pair]
        zero_indices = excluded_pair_indices[zero_pair]
        valid_zero = zero_indices >= 0
        normalized_pair[zero_rows[valid_zero], zero_indices[valid_zero].astype(np.int64)] = 0.0
        pair_sums = normalized_pair.sum(axis=1, keepdims=True)
    normalized_pair = (normalized_pair / pair_sums).astype(np.float32)

    front_group_best_scores = np.full((issue_count, len(selector.group_masks)), -np.inf, dtype=np.float32)
    front_group_best_indices = np.full((issue_count, len(selector.group_masks)), -1, dtype=np.int32)
    pair_log_scores = np.full((issue_count, len(ALL_BACK_PAIRS)), -np.inf, dtype=np.float32)

    fronts = selector.fronts
    starts = selector.starts
    ends = selector.ends
    for row_index in range(issue_count):
        number_scores = np.maximum(normalized_front[row_index], EPS)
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
        pair_scores = np.maximum(normalized_pair[row_index], 0.0)
        positive = pair_scores > 0.0
        pair_log_scores[row_index, positive] = np.log(pair_scores[positive]).astype(np.float32)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        front_base_scores=normalized_front,
        pair_base_scores=normalized_pair,
        front_group_best_scores=front_group_best_scores,
        front_group_best_indices=front_group_best_indices,
        pair_log_scores=pair_log_scores,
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


def combo_key(summary: dict[str, object]) -> tuple[float, ...]:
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


def init_worker(cache_path: str, back_weight: float):
    payload = np.load(cache_path, allow_pickle=False)
    CTX.clear()
    CTX.update({key: payload[key] for key in payload.files})
    CTX["selector"] = init_selector()
    CTX["back_weight"] = float(back_weight)


def feature_flags(feature_mask: int) -> np.ndarray:
    return np.array([1 if feature_mask & (1 << index) else 0 for index in range(len(FEATURES))], dtype=np.int8)


def summarize_result(
    combo: dict[str, object],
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
        "combo_id": str(combo["combo_id"]),
        "combo_name": str(combo["combo_name"]),
        "feature_mask": int(combo["feature_mask"]),
        "feature_keys": list(combo["feature_keys"]),
        "feature_labels": list(combo["feature_labels"]),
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


def eval_combo_chunk(task: dict[str, object]) -> list[dict[str, object]]:
    selector: SelectorStatic = CTX["selector"]  # type: ignore[assignment]
    back_weight = float(CTX["back_weight"])

    combo_specs: list[dict[str, object]] = list(task["combos"])
    combo_flags = np.stack([feature_flags(int(combo["feature_mask"])) for combo in combo_specs], axis=0)
    combo_count = combo_flags.shape[0]
    gate_flags = combo_flags[:, FEATURE_INDEX["gate_combined_tail_run"]].astype(bool)
    front_feature_flags = combo_flags[
        :,
        [
            FEATURE_INDEX["front_tail_len"],
            FEATURE_INDEX["front_tail_mask"],
            FEATURE_INDEX["front_tail_group_count"],
        ],
    ].astype(np.float32)
    combined_feature_flags = combo_flags[
        :,
        [
            FEATURE_INDEX["combined_tail_len"],
            FEATURE_INDEX["combined_tail_mask"],
            FEATURE_INDEX["combined_tail_group_count"],
            FEATURE_INDEX["cross_zone_bridge"],
        ],
    ].astype(np.float32)

    issue_count = int(CTX["front_group_best_scores"].shape[0])
    total_profit = np.zeros(combo_count, dtype=np.float64)
    winning_ticket_count = np.zeros(combo_count, dtype=np.int32)
    issues_with_any_prize = np.zeros(combo_count, dtype=np.int32)
    total_back_atomic_hit_count = np.zeros(combo_count, dtype=np.float64)
    total_back_full_hit_count = np.zeros(combo_count, dtype=np.float64)
    total_front_hit_count = np.zeros(combo_count, dtype=np.float64)
    total_priority_score = np.zeros(combo_count, dtype=np.float64)
    atomic_counts = np.zeros((combo_count, 6, 3), dtype=np.int32)
    prize_level_counts = np.zeros((combo_count, 10), dtype=np.int32)
    best_issue_profit = np.full(combo_count, -np.inf, dtype=np.float64)
    best_issue_payload: list[dict[str, object] | None] = [None for _ in range(combo_count)]

    for issue_index in range(issue_count):
        base_front_scores = CTX["front_group_best_scores"][issue_index]
        base_front_indices = CTX["front_group_best_indices"][issue_index]
        pair_log_scores = CTX["pair_log_scores"][issue_index]
        truth_front = CTX["truth_fronts"][issue_index]
        truth_back = CTX["truth_backs"][issue_index]
        prize_levels = CTX["prize_level_tables"][issue_index]
        payouts = CTX["payout_tables"][issue_index]
        issue_id = str(CTX["issue_ids"][issue_index])
        draw_date = str(CTX["draw_date_strs"][issue_index])

        front_module = np.stack(
            [
                CTX["front_len_bonus"][issue_index][selector.front_len_by_group],
                CTX["front_mask_bonus"][issue_index][selector.group_masks],
                CTX["front_group_bonus"][issue_index][selector.front_group_by_group],
            ],
            axis=0,
        ).astype(np.float32)
        combined_module = np.stack(
            [
                CTX["combined_len_bonus"][issue_index][selector.combined_len_table],
                CTX["combined_mask_bonus"][issue_index][selector.union_mask_table],
                CTX["combined_group_bonus"][issue_index][selector.combined_group_table],
                CTX["bridge_bonus"][issue_index][selector.bridge_table],
            ],
            axis=0,
        ).astype(np.float32)

        front_bonus_chunk = np.tensordot(front_feature_flags, front_module, axes=(1, 0)).astype(np.float32)
        combined_bonus_chunk = np.tensordot(combined_feature_flags, combined_module, axes=(1, 0)).astype(np.float32)

        total_scores = (
            base_front_scores[None, :, None]
            + front_bonus_chunk[:, :, None]
            + combined_bonus_chunk
            + float(back_weight) * pair_log_scores[None, None, :]
        ).astype(np.float32)
        if np.any(gate_flags):
            invalid = gate_flags[:, None, None] & (~selector.combined_has_run_table[None, :, :])
            total_scores = np.where(invalid, -np.inf, total_scores)

        flat_scores = total_scores.reshape(combo_count, -1)
        best_flat = np.argmax(flat_scores, axis=1)
        best_group = (best_flat // len(ALL_BACK_PAIRS)).astype(np.int32)
        best_pair = (best_flat % len(ALL_BACK_PAIRS)).astype(np.int32)
        chosen_front_indices = base_front_indices[best_group]
        chosen_fronts = selector.fronts[chosen_front_indices]
        chosen_pairs = PAIR_ARRAY[best_pair]
        front_hits = np.isin(chosen_fronts, truth_front).sum(axis=1).astype(np.int8)
        back_hits = np.isin(chosen_pairs, truth_back).sum(axis=1).astype(np.int8)
        levels = prize_levels[front_hits, back_hits].astype(np.int8)
        revenues = payouts[front_hits, back_hits].astype(np.float32)
        profits = (revenues - 2.0).astype(np.float32)

        total_profit += profits.astype(np.float64)
        total_back_atomic_hit_count += back_hits.astype(np.float64)
        total_back_full_hit_count += (back_hits == 2).astype(np.float64)
        total_front_hit_count += front_hits.astype(np.float64)
        total_priority_score += (front_hits + float(back_weight) * back_hits).astype(np.float64)

        for combo_index in range(combo_count):
            atomic_counts[combo_index, int(front_hits[combo_index]), int(back_hits[combo_index])] += 1
            level = int(levels[combo_index])
            if level > 0:
                winning_ticket_count[combo_index] += 1
                issues_with_any_prize[combo_index] += 1
                prize_level_counts[combo_index, level] += 1
            ticket_profit = float(profits[combo_index])
            if ticket_profit > float(best_issue_profit[combo_index]):
                best_issue_profit[combo_index] = ticket_profit
                best_issue_payload[combo_index] = {
                    "issue_id": issue_id,
                    "draw_date": draw_date,
                    "ticket_profit": round(ticket_profit, 6),
                    "ticket_revenue": round(float(revenues[combo_index]), 6),
                }

    return [
        summarize_result(
            combo=combo_specs[combo_index],
            total_profit=float(total_profit[combo_index]),
            winning_ticket_count=int(winning_ticket_count[combo_index]),
            issues_with_any_prize=int(issues_with_any_prize[combo_index]),
            total_back_atomic_hit_count=float(total_back_atomic_hit_count[combo_index]),
            total_back_full_hit_count=float(total_back_full_hit_count[combo_index]),
            total_front_hit_count=float(total_front_hit_count[combo_index]),
            total_priority_score=float(total_priority_score[combo_index]),
            atomic_counts=atomic_counts[combo_index],
            prize_level_counts=prize_level_counts[combo_index],
            best_issue=best_issue_payload[combo_index],
            issue_count=issue_count,
            back_weight=back_weight,
        )
        for combo_index in range(combo_count)
    ]


def eval_single_combo_with_rows(combo: dict[str, object]) -> tuple[dict[str, object], list[dict[str, object]]]:
    selector: SelectorStatic = CTX["selector"]  # type: ignore[assignment]
    back_weight = float(CTX["back_weight"])
    flags = feature_flags(int(combo["feature_mask"]))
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

    issue_count = int(CTX["front_group_best_scores"].shape[0])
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
        base_front_scores = CTX["front_group_best_scores"][issue_index]
        base_front_indices = CTX["front_group_best_indices"][issue_index]
        pair_log_scores = CTX["pair_log_scores"][issue_index]
        truth_front = CTX["truth_fronts"][issue_index]
        truth_back = CTX["truth_backs"][issue_index]
        prize_levels = CTX["prize_level_tables"][issue_index]
        payouts = CTX["payout_tables"][issue_index]
        issue_id = str(CTX["issue_ids"][issue_index])
        draw_date = str(CTX["draw_date_strs"][issue_index])
        prize_rule_mode = str(CTX["prize_rule_modes"][issue_index])

        front_bonus = (
            front_flags[0] * CTX["front_len_bonus"][issue_index][selector.front_len_by_group]
            + front_flags[1] * CTX["front_mask_bonus"][issue_index][selector.group_masks]
            + front_flags[2] * CTX["front_group_bonus"][issue_index][selector.front_group_by_group]
        )
        combined_bonus = (
            combined_flags[0] * CTX["combined_len_bonus"][issue_index][selector.combined_len_table]
            + combined_flags[1] * CTX["combined_mask_bonus"][issue_index][selector.union_mask_table]
            + combined_flags[2] * CTX["combined_group_bonus"][issue_index][selector.combined_group_table]
            + combined_flags[3] * CTX["bridge_bonus"][issue_index][selector.bridge_table]
        )
        total_scores = base_front_scores[:, None] + front_bonus[:, None] + combined_bonus + float(back_weight) * pair_log_scores[None, :]
        if gate_flag:
            total_scores = np.where(selector.combined_has_run_table, total_scores, -np.inf)

        flat_index = int(np.argmax(total_scores))
        best_group = int(flat_index // len(ALL_BACK_PAIRS))
        best_pair = int(flat_index % len(ALL_BACK_PAIRS))
        chosen_front_index = int(base_front_indices[best_group])
        chosen_front = selector.fronts[chosen_front_index]
        chosen_pair = PAIR_ARRAY[best_pair]
        front_hits = int(np.isin(chosen_front, truth_front).sum())
        back_hits = int(np.isin(chosen_pair, truth_back).sum())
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
                "issue_id": issue_id,
                "draw_date": draw_date,
                "ticket_profit": round(float(ticket_profit), 6),
                "ticket_revenue": round(float(ticket_revenue), 6),
            }
        rows.append(
            {
                "issue_id": issue_id,
                "draw_date": draw_date,
                "prize_rule_mode": prize_rule_mode,
                "truth_front": truth_front.astype(int).tolist(),
                "truth_back": truth_back.astype(int).tolist(),
                "ticket_front": chosen_front.astype(int).tolist(),
                "ticket_back": chosen_pair.astype(int).tolist(),
                "front_hits": front_hits,
                "back_hits": back_hits,
                "atomic": f"{front_hits}+{back_hits}",
                "prize_level": prize_level,
                "prize_name": f"level_{prize_level}" if prize_level else None,
                "ticket_revenue": round(float(ticket_revenue), 6),
                "ticket_profit": round(float(ticket_profit), 6),
                "selection_mode": "top10_window_tail_feature_exact",
                "ticket_selection_meta": {
                    "front_rank": int(selector.ranks[chosen_front_index]),
                    "back_rank": int(best_pair + 1),
                    "chosen_total_score_log": round(float(total_scores[best_group, best_pair]), 12),
                    "gate_combined_tail_run": gate_flag,
                },
            }
        )

    summary = summarize_result(
        combo=combo,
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
    return summary, rows


def main():
    parser = argparse.ArgumentParser(description="前十窗口 + 个位数连号特征精确消融")
    parser.add_argument("--source-file", default=None)
    parser.add_argument("--period-start", default="2023-01-01")
    parser.add_argument("--period-end", default="2025-12-31")
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--chunk-size", type=int, default=16)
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
    draw_dates = [d(draw.draw_date) for draw in draws]
    period_start = d(str(args.period_start))
    period_end = d(str(args.period_end))
    pair_cfg = dict(config.get("backtest.pair", {}))
    front_cfg = dict(config.get("backtest.front", {}))

    digest = cache_digest(
        source_hash=source_hash,
        latest_issue=str(draws[-1].issue_id),
        period_start=period_start.isoformat(),
        period_end=period_end.isoformat(),
        pair_cfg=pair_cfg,
        front_cfg=front_cfg,
    )
    cache_path = paths.processed_dir / "top10_window_tail_feature_exact" / f"feature_cache_{digest}.npz"

    started = time.perf_counter()
    cache_payload = build_cache(draws, draw_dates, pair_cfg, front_cfg, period_start, period_end, cache_path)
    cache_runtime = round(time.perf_counter() - started, 3)

    combos = feature_catalog()
    combo_chunks = [
        {"combos": combos[index : index + max(1, int(args.chunk_size))]}
        for index in range(0, len(combos), max(1, int(args.chunk_size)))
    ]

    exact_results: list[dict[str, object]] = []
    started_exact = time.perf_counter()
    with ProcessPoolExecutor(
        max_workers=max(1, int(args.workers)),
        initializer=init_worker,
        initargs=(str(cache_path), float(args.back_weight)),
    ) as executor:
        futures = {executor.submit(eval_combo_chunk, chunk): chunk for chunk in combo_chunks}
        done = 0
        for future in as_completed(futures):
            exact_results.extend(future.result())
            done += 1
            print(
                f"[tail_feature_ablation_exact] chunk {done}/{len(combo_chunks)} done, combos={len(exact_results)}/{len(combos)}",
                flush=True,
            )
    exact_runtime = round(time.perf_counter() - started_exact, 3)

    ranked = sorted(exact_results, key=combo_key, reverse=True)
    best = ranked[0]
    baseline = next(item for item in ranked if str(item["combo_id"]) == "feat_000")

    init_worker(str(cache_path), float(args.back_weight))
    best_combo = next(combo for combo in combos if str(combo["combo_id"]) == str(best["combo_id"]))
    best_summary, best_rows = eval_single_combo_with_rows(best_combo)

    single_feature_results = {}
    for combo in combos:
        mask = int(combo["feature_mask"])
        if mask == 0 or mask & (mask - 1):
            continue
        single_feature_results[str(combo["feature_keys"][0])] = next(
            item for item in ranked if int(item["feature_mask"]) == mask
        )

    best_mask = int(best["feature_mask"])
    drop_from_best = {}
    for index, feature in enumerate(FEATURES):
        if not (best_mask & (1 << index)):
            continue
        reduced_mask = best_mask & ~(1 << index)
        reduced_combo = next(item for item in ranked if int(item["feature_mask"]) == reduced_mask)
        drop_from_best[str(feature["key"])] = reduced_combo

    payload = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "source_file": str(source_file),
        "source_hash": source_hash,
        "source_issue_count": len(draws),
        "source_latest_issue": str(draws[-1].issue_id),
        "source_latest_draw_date": str(draws[-1].draw_date),
        "period_start": period_start.isoformat(),
        "period_end": period_end.isoformat(),
        "issue_count": int(cache_payload["issue_ids"].shape[0]),
        "basis_windows": [dict(item) for item in BASIS_WINDOWS],
        "feature_defs": [dict(item) for item in FEATURES],
        "combo_count": len(combos),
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
        "execution_mode": {
            "combo_search": "exact_all_feature_combos",
            "workers": max(1, int(args.workers)),
            "chunk_size": max(1, int(args.chunk_size)),
            "exact_only": True,
        },
        "cache_runtime_seconds": cache_runtime,
        "exact_runtime_seconds": exact_runtime,
        "baseline": baseline,
        "exact_top10": ranked[:10],
        "exact_all": ranked,
        "best": best_summary,
        "single_feature_results": single_feature_results,
        "drop_from_best": drop_from_best,
    }

    reports_dir = paths.reports_dir / "top10_window_tail_feature_ablation_exact"
    reports_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = reports_dir / f"tail_feature_ablation_exact_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    run_json = run_dir / "tail_feature_ablation_exact.json"
    run_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    (reports_dir / "tail_feature_ablation_exact_latest.json").write_text(
        run_json.read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    rows_path = run_dir / "tail_feature_ablation_exact_best_rows.jsonl"
    with rows_path.open("w", encoding="utf-8") as handle:
        for row in best_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    (reports_dir / "tail_feature_ablation_exact_best_rows_latest.jsonl").write_text(
        rows_path.read_text(encoding="utf-8"),
        encoding="utf-8",
    )

    print(json.dumps(best_summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
