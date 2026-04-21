from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.dlt_back.clean import attach_rule_versions, normalize_back_draw_rows
from src.dlt_back.generate.exhaustive_single import all_front_space_numbers, front_tail_masks, static_front_valid_mask
from src.dlt_back.generate.hard_exclusions import least_frequent_back_pair
from src.dlt_back.generate.topk_pairs import ALL_BACK_PAIRS
from src.dlt_back.io import file_sha256, load_clean_rows, resolve_source_file
from src.dlt_back.models.front_dirichlet import predict_front_dirichlet
from src.dlt_back.models.pair_dirichlet import predict_pair_dirichlet
from src.utils import AppConfig, PathManager, setup_logging
from scripts.run_window_combo_feature_top3_exact import (
    EPS,
    HIGH,
    MASK_GROUP_COUNT,
    MASK_LONGEST_RUN,
    PAIR_ARRAY,
    PAIR_INDEX,
    centered_log_bonus,
    combo_rank_key,
    has_cross_zone_bridge,
    hist_draws,
    iso_date,
    norm_rows,
    prize_tables,
    tail_digit_mask,
)

WINDOW_VALUES = {
    "draw4": 4,
    "draw52": 52,
    "draw59": 59,
    "draw58": 58,
    "draw57": 57,
    "draw53": 53,
    "draw56": 56,
    "draw54": 54,
    "draw55": 55,
    "draw44": 44,
}
DEFAULT_BASE_REPORT = ROOT_DIR / "data" / "reports" / "window_combo_feature_top3_exact" / "window_combo_feature_top3_exact_latest.json"
ENTITY_FEATURES = (
    {"key": "gate_combined_entity_run", "label": "gate_combined_entity_run"},
    {"key": "front_entity_run_len", "label": "front_entity_run_len"},
    {"key": "combined_entity_run_len", "label": "combined_entity_run_len"},
    {"key": "front_entity_run_pattern", "label": "front_entity_run_pattern"},
    {"key": "front_entity_group_count", "label": "front_entity_group_count"},
    {"key": "combined_entity_group_count", "label": "combined_entity_group_count"},
    {"key": "cross_zone_entity_bridge", "label": "cross_zone_entity_bridge"},
)
ENTITY_INDEX = {item["key"]: idx for idx, item in enumerate(ENTITY_FEATURES)}
MASK_SPACE = 1 << 10
SHIFT_POSITIONS = np.arange(35, dtype=np.uint64)
CTX: dict[str, object] = {}


def numbers_to_mask_batch(numbers: np.ndarray) -> np.ndarray:
    masks = np.zeros(numbers.shape[0], dtype=np.uint64)
    for col in range(numbers.shape[1]):
        masks |= np.left_shift(np.uint64(1), numbers[:, col].astype(np.uint64) - np.uint64(1))
    return masks


def encode_run_counts(run_counts: np.ndarray) -> np.ndarray:
    code = run_counts[:, 1].astype(np.int32)
    factor = 8
    for run_len in range(2, 8):
        code += run_counts[:, run_len].astype(np.int32) * factor
        factor *= 8
    return code


def batch_run_stats(mask_array: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    current = np.zeros(mask_array.shape[0], dtype=np.int8)
    best = np.zeros(mask_array.shape[0], dtype=np.int8)
    groups = np.zeros(mask_array.shape[0], dtype=np.int8)
    run_counts = np.zeros((mask_array.shape[0], 8), dtype=np.int8)
    for position in SHIFT_POSITIONS.tolist():
        bit_on = ((mask_array >> np.uint64(position)) & np.uint64(1)).astype(np.bool_)
        groups += (bit_on & (current == 0)).astype(np.int8)
        ended = (~bit_on) & (current > 0)
        if np.any(ended):
            rows = np.flatnonzero(ended)
            lengths = current[ended].astype(np.int64)
            run_counts[rows, lengths] += 1
        current = np.where(bit_on, current + 1, 0).astype(np.int8)
        best = np.maximum(best, current)
    tail_open = current > 0
    if np.any(tail_open):
        rows = np.flatnonzero(tail_open)
        lengths = current[tail_open].astype(np.int64)
        run_counts[rows, lengths] += 1
    return best, groups, encode_run_counts(run_counts), best >= 2


def pair_neighbor_mask(pair: tuple[int, int]) -> np.uint64:
    mask = np.uint64(0)
    for number in pair:
        value = int(number)
        if value > 1:
            mask |= np.left_shift(np.uint64(1), np.uint64(value - 2))
        if value < 35:
            mask |= np.left_shift(np.uint64(1), np.uint64(value))
    return mask


def load_base_selection(report_path: Path) -> dict[str, object]:
    payload = json.loads(report_path.read_text(encoding="utf-8"))
    best = dict(payload["selection"]["best"])
    return {
        "report_path": str(report_path),
        "window_keys": list(best["window_keys"]),
        "window_combo_name": str(best["window_combo_name"]),
        "base_tail_combo_id": str(best["combo_id"]),
        "base_tail_feature_keys": list(best["feature_keys"]),
        "base_tail_feature_labels": list(best["feature_labels"]),
    }

def build_static_selector(cache_path: Path) -> dict[str, np.ndarray]:
    expected_front_count = int(static_front_valid_mask().sum())
    if cache_path.exists():
        payload = np.load(cache_path, allow_pickle=False)
        if "fronts" in payload.files and int(payload["fronts"].shape[0]) == expected_front_count:
            return {key: payload[key] for key in payload.files}

    base_mask = static_front_valid_mask()
    fronts = all_front_space_numbers()[base_mask].astype(np.int16)
    tail_masks = front_tail_masks()[base_mask].astype(np.uint16)
    ranks = np.flatnonzero(base_mask).astype(np.int32) + 1
    order = np.argsort(tail_masks, kind="stable")
    fronts = fronts[order]
    tail_masks = tail_masks[order]
    ranks = ranks[order]

    front_tail_len_by_front = MASK_LONGEST_RUN[tail_masks].astype(np.int8)
    pair_tail_masks = np.array([tail_digit_mask(pair) for pair in ALL_BACK_PAIRS], dtype=np.uint16)
    tail_union = np.bitwise_or(tail_masks[:, None], pair_tail_masks[None, :]).astype(np.uint16)
    tail_combined_group_table = MASK_GROUP_COUNT[tail_union].astype(np.int8)
    tail_bridge_table = np.zeros_like(tail_union, dtype=np.int8)
    for pair_index, pair_mask in enumerate(pair_tail_masks.tolist()):
        for front_index, front_mask in enumerate(tail_masks.tolist()):
            tail_bridge_table[front_index, pair_index] = int(has_cross_zone_bridge(int(front_mask), int(pair_mask)))

    front_masks64 = numbers_to_mask_batch(fronts)
    front_entity_len, front_entity_group_count, front_pattern_code, _ = batch_run_stats(front_masks64)
    unique_front_pattern_codes, front_entity_pattern_id = np.unique(front_pattern_code, return_inverse=True)

    pair_masks64 = numbers_to_mask_batch(PAIR_ARRAY)
    pair_neighbor_masks = np.array([pair_neighbor_mask(tuple(pair.tolist())) for pair in PAIR_ARRAY], dtype=np.uint64)
    front_count = fronts.shape[0]
    pair_count = PAIR_ARRAY.shape[0]
    combined_entity_len_table = np.zeros((front_count, pair_count), dtype=np.int8)
    combined_entity_group_count_table = np.zeros((front_count, pair_count), dtype=np.int8)
    combined_entity_has_run_table = np.zeros((front_count, pair_count), dtype=np.bool_)
    combined_entity_bridge_table = np.zeros((front_count, pair_count), dtype=np.int8)
    for pair_index, pair_mask in enumerate(pair_masks64.tolist()):
        combined_masks = np.bitwise_or(front_masks64, np.uint64(pair_mask))
        run_len, group_count, _, has_run = batch_run_stats(combined_masks)
        combined_entity_len_table[:, pair_index] = run_len
        combined_entity_group_count_table[:, pair_index] = group_count
        combined_entity_has_run_table[:, pair_index] = has_run
        combined_entity_bridge_table[:, pair_index] = ((front_masks64 & pair_neighbor_masks[pair_index]) > 0).astype(np.int8)

    if len(unique_front_pattern_codes) <= 255:
        front_entity_pattern_id = front_entity_pattern_id.astype(np.uint8)
    else:
        front_entity_pattern_id = front_entity_pattern_id.astype(np.uint16)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        fronts=fronts,
        ranks=ranks,
        tail_masks=tail_masks,
        front_tail_len_by_front=front_tail_len_by_front,
        tail_combined_group_table=tail_combined_group_table,
        tail_bridge_table=tail_bridge_table,
        front_entity_len=front_entity_len.astype(np.int8),
        front_entity_group_count=front_entity_group_count.astype(np.int8),
        front_entity_pattern_id=front_entity_pattern_id,
        front_entity_pattern_codes=unique_front_pattern_codes.astype(np.int32),
        combined_entity_len_table=combined_entity_len_table.astype(np.int8),
        combined_entity_group_count_table=combined_entity_group_count_table.astype(np.int8),
        combined_entity_has_run_table=combined_entity_has_run_table.astype(np.bool_),
        combined_entity_bridge_table=combined_entity_bridge_table.astype(np.int8),
        static_front_valid_count=np.array([int(base_mask.sum())], dtype=np.int32),
    )
    payload = np.load(cache_path, allow_pickle=False)
    return {key: payload[key] for key in payload.files}


def feature_flags(feature_mask: int) -> np.ndarray:
    return np.array([1 if feature_mask & (1 << idx) else 0 for idx in range(len(ENTITY_FEATURES))], dtype=np.int8)


def cache_digest(
    source_hash: str,
    latest_issue: str,
    period_start: str,
    period_end: str,
    base_windows: list[str],
    base_tail_feature_keys: list[str],
    pair_cfg: dict[str, object],
    front_cfg: dict[str, object],
) -> str:
    payload = {
        "source_hash": source_hash,
        "latest_issue": latest_issue,
        "period_start": period_start,
        "period_end": period_end,
        "base_windows": base_windows,
        "base_tail_feature_keys": base_tail_feature_keys,
        "entity_features": ENTITY_FEATURES,
        "pair": pair_cfg,
        "front": front_cfg,
    }
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def build_cache(
    *,
    draws,
    draw_dates,
    selector: dict[str, np.ndarray],
    base_windows: list[str],
    pair_cfg: dict[str, object],
    front_cfg: dict[str, object],
    period_start,
    period_end,
    cache_path: Path,
) -> dict[str, np.ndarray]:
    if cache_path.exists():
        payload = np.load(cache_path, allow_pickle=False)
        if (
            "selector_front_count" in payload.files
            and "selector_pattern_count" in payload.files
            and int(payload["selector_front_count"][0]) == int(selector["fronts"].shape[0])
            and int(payload["selector_pattern_count"][0]) == int(len(selector["front_entity_pattern_codes"]))
        ):
            return {key: payload[key] for key in payload.files}

    issue_indices = [index for index, draw_date in enumerate(draw_dates) if period_start <= draw_date <= period_end]
    issue_count = len(issue_indices)
    window_weights = np.full(len(base_windows), 1.0 / max(1, len(base_windows)), dtype=np.float32)
    front_pattern_count = int(len(selector["front_entity_pattern_codes"]))

    front_raw = np.zeros((issue_count, 35), dtype=np.float32)
    pair_raw = np.zeros((issue_count, 66), dtype=np.float32)
    base_tail_front_len_bonus = np.zeros((issue_count, 6), dtype=np.float32)
    base_tail_front_mask_bonus = np.zeros((issue_count, MASK_SPACE), dtype=np.float32)
    base_tail_combined_group_bonus = np.zeros((issue_count, 8), dtype=np.float32)
    base_tail_bridge_bonus = np.zeros((issue_count, 2), dtype=np.float32)
    front_entity_len_bonus = np.zeros((issue_count, 6), dtype=np.float32)
    combined_entity_len_bonus = np.zeros((issue_count, 8), dtype=np.float32)
    front_entity_pattern_bonus = np.zeros((issue_count, front_pattern_count), dtype=np.float32)
    front_entity_group_bonus = np.zeros((issue_count, 6), dtype=np.float32)
    combined_entity_group_bonus = np.zeros((issue_count, 8), dtype=np.float32)
    entity_bridge_bonus = np.zeros((issue_count, 2), dtype=np.float32)
    truth_fronts = np.zeros((issue_count, 5), dtype=np.int16)
    truth_backs = np.zeros((issue_count, 2), dtype=np.int16)
    issue_ids = np.empty(issue_count, dtype="<U16")
    draw_date_strs = np.empty(issue_count, dtype="<U10")
    excluded_pair_indices = np.full(issue_count, -1, dtype=np.int16)
    prize_level_tables = np.zeros((issue_count, 6, 3), dtype=np.int8)
    payout_tables = np.zeros((issue_count, 6, 3), dtype=np.float32)
    front_pattern_codes = selector["front_entity_pattern_codes"]

    for row_index, draw_index in enumerate(issue_indices):
        draw = draws[draw_index]
        truth_fronts[row_index] = np.array(draw.front_numbers, dtype=np.int16)
        truth_backs[row_index] = np.array(draw.back_numbers, dtype=np.int16)
        issue_ids[row_index] = str(draw.issue_id)
        draw_date_strs[row_index] = str(draw.draw_date)
        prize_level_tables[row_index], payout_tables[row_index] = prize_tables(draw)
        excluded_pair = least_frequent_back_pair([tuple(draws[i].back_numbers) for i in range(draw_index)])
        if excluded_pair is not None:
            excluded_pair_indices[row_index] = int(PAIR_INDEX[excluded_pair])

        for scalar, window_key in zip(window_weights.tolist(), base_windows):
            hist_idx = hist_draws(draw_index, int(WINDOW_VALUES[window_key]))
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
            scale = float(scalar)
            for number in range(1, 36):
                front_raw[row_index, number - 1] += scale * float(front_prediction.number_scores.get(number, 0.0))
            for pair_index, pair in enumerate(ALL_BACK_PAIRS):
                pair_raw[row_index, pair_index] += scale * float(pair_prediction.pair_scores.get(pair, 0.0))

            front_tail_slice = np.array([tail_digit_mask(front) for front in history_fronts], dtype=np.uint16)
            combined_tail_slice = np.array(
                [tail_digit_mask(tuple(draws[i].front_numbers) + tuple(draws[i].back_numbers)) for i in hist_idx],
                dtype=np.uint16,
            )
            tail_bridge_slice = np.array(
                [int(has_cross_zone_bridge(tail_digit_mask(draws[i].front_numbers), tail_digit_mask(draws[i].back_numbers))) for i in hist_idx],
                dtype=np.int8,
            )
            base_tail_front_len_bonus[row_index] += scale * centered_log_bonus(np.bincount(MASK_LONGEST_RUN[front_tail_slice], minlength=6), alpha=1.0)
            base_tail_front_mask_bonus[row_index] += scale * centered_log_bonus(np.bincount(front_tail_slice, minlength=MASK_SPACE), alpha=0.1)
            base_tail_combined_group_bonus[row_index] += scale * centered_log_bonus(np.bincount(MASK_GROUP_COUNT[combined_tail_slice], minlength=8), alpha=1.0)
            base_tail_bridge_bonus[row_index] += scale * centered_log_bonus(np.bincount(tail_bridge_slice, minlength=2), alpha=1.0)

            history_front_matrix = np.array(history_fronts, dtype=np.int16) if history_fronts else np.zeros((0, 5), dtype=np.int16)
            history_pair_matrix = np.array(history_pairs, dtype=np.int16) if history_pairs else np.zeros((0, 2), dtype=np.int16)
            front_entity_masks = numbers_to_mask_batch(history_front_matrix) if len(history_front_matrix) else np.zeros(0, dtype=np.uint64)
            combined_entity_masks = np.bitwise_or(front_entity_masks, numbers_to_mask_batch(history_pair_matrix)) if len(history_front_matrix) else np.zeros(0, dtype=np.uint64)
            entity_bridge_slice = np.zeros(len(hist_idx), dtype=np.int8)
            for local_index, hist_draw_index in enumerate(hist_idx):
                front_mask_value = int(numbers_to_mask_batch(np.array([draws[hist_draw_index].front_numbers], dtype=np.int16))[0])
                neighbor_mask = int(pair_neighbor_mask(tuple(draws[hist_draw_index].back_numbers)))
                entity_bridge_slice[local_index] = int((front_mask_value & neighbor_mask) > 0)

            front_len_slice, front_group_slice, front_pattern_code_slice, _ = batch_run_stats(front_entity_masks)
            combined_len_slice, combined_group_slice, _, _ = batch_run_stats(combined_entity_masks)
            front_pattern_ids = np.searchsorted(front_pattern_codes, front_pattern_code_slice)
            front_entity_len_bonus[row_index] += scale * centered_log_bonus(np.bincount(front_len_slice, minlength=6), alpha=1.0)
            combined_entity_len_bonus[row_index] += scale * centered_log_bonus(np.bincount(combined_len_slice, minlength=8), alpha=1.0)
            front_entity_pattern_bonus[row_index] += scale * centered_log_bonus(np.bincount(front_pattern_ids, minlength=front_pattern_count), alpha=1.0)
            front_entity_group_bonus[row_index] += scale * centered_log_bonus(np.bincount(front_group_slice, minlength=6), alpha=1.0)
            combined_entity_group_bonus[row_index] += scale * centered_log_bonus(np.bincount(combined_group_slice, minlength=8), alpha=1.0)
            entity_bridge_bonus[row_index] += scale * centered_log_bonus(np.bincount(entity_bridge_slice, minlength=2), alpha=1.0)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        front_raw=front_raw,
        pair_raw=pair_raw,
        base_tail_front_len_bonus=base_tail_front_len_bonus,
        base_tail_front_mask_bonus=base_tail_front_mask_bonus,
        base_tail_combined_group_bonus=base_tail_combined_group_bonus,
        base_tail_bridge_bonus=base_tail_bridge_bonus,
        front_entity_len_bonus=front_entity_len_bonus,
        combined_entity_len_bonus=combined_entity_len_bonus,
        front_entity_pattern_bonus=front_entity_pattern_bonus,
        front_entity_group_bonus=front_entity_group_bonus,
        combined_entity_group_bonus=combined_entity_group_bonus,
        entity_bridge_bonus=entity_bridge_bonus,
        truth_fronts=truth_fronts,
        truth_backs=truth_backs,
        issue_ids=issue_ids,
        draw_date_strs=draw_date_strs,
        excluded_pair_indices=excluded_pair_indices,
        prize_level_tables=prize_level_tables,
        payout_tables=payout_tables,
        selector_front_count=np.array([int(selector["fronts"].shape[0])], dtype=np.int32),
        selector_pattern_count=np.array([int(len(selector["front_entity_pattern_codes"]))], dtype=np.int32),
    )
    payload = np.load(cache_path, allow_pickle=False)
    return {key: payload[key] for key in payload.files}


def init_worker(cache_path: str, selector_path: str, back_weight: float, base_tail_feature_keys: list[str]) -> None:
    payload = np.load(cache_path, allow_pickle=False)
    selector = np.load(selector_path, allow_pickle=False)
    CTX.clear()
    CTX.update({key: payload[key] for key in payload.files})
    CTX["selector"] = {key: selector[key] for key in selector.files}
    CTX["back_weight"] = float(back_weight)
    CTX["base_tail_flags"] = {
        "front_tail_len": "front_tail_len" in base_tail_feature_keys,
        "front_tail_mask": "front_tail_mask" in base_tail_feature_keys,
        "combined_tail_group_count": "combined_tail_group_count" in base_tail_feature_keys,
        "cross_zone_bridge": "cross_zone_bridge" in base_tail_feature_keys,
    }


def summarize_result(case: dict[str, object], *, total_profit: float, winning_ticket_count: int, issues_with_any_prize: int, total_back_atomic_hit_count: float, total_back_full_hit_count: float, total_front_hit_count: float, total_priority_score: float, atomic_counts: np.ndarray, prize_level_counts: np.ndarray, best_issue: dict[str, object] | None, issue_count: int) -> dict[str, object]:
    atomic_named = {f"{f}+{b}": int(atomic_counts[f, b]) for f in range(6) for b in range(3) if int(atomic_counts[f, b]) > 0}
    prize_counts_named = {f"level_{level}": int(prize_level_counts[level]) for level in range(1, len(prize_level_counts)) if int(prize_level_counts[level]) > 0}
    return {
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
        "high_grade_hit_count": int(atomic_counts[5, 2] + atomic_counts[5, 1] + atomic_counts[5, 0] + atomic_counts[4, 2] + atomic_counts[4, 1]),
    }

def build_entity_cases() -> list[dict[str, object]]:
    cases = [{"combo_id": "entity_000", "combo_name": "baseline_plus_tail202", "feature_mask": 0, "feature_keys": [], "feature_labels": []}]
    for mask in range(1, 1 << len(ENTITY_FEATURES)):
        keys = [ENTITY_FEATURES[idx]["key"] for idx in range(len(ENTITY_FEATURES)) if mask & (1 << idx)]
        labels = [ENTITY_FEATURES[idx]["label"] for idx in range(len(ENTITY_FEATURES)) if mask & (1 << idx)]
        cases.append({"combo_id": f"entity_{mask:03d}", "combo_name": "+".join(keys), "feature_mask": int(mask), "feature_keys": keys, "feature_labels": labels})
    return cases


def evaluate_case(case: dict[str, object], include_rows: bool) -> tuple[dict[str, object], list[dict[str, object]] | None]:
    selector = CTX["selector"]
    back_weight = float(CTX["back_weight"])
    issue_count = int(CTX["truth_fronts"].shape[0])
    base_tail_flags = dict(CTX["base_tail_flags"])
    fronts = selector["fronts"]
    tail_masks = selector["tail_masks"]
    ranks = selector["ranks"]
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
    entity_flags = feature_flags(int(case["feature_mask"]))
    gate_flag = bool(entity_flags[ENTITY_INDEX["gate_combined_entity_run"]])

    for issue_index in range(issue_count):
        number_scores = np.maximum(CTX["front_raw"][issue_index], EPS)
        front_log_scores = (
            np.log(number_scores[fronts[:, 0] - 1])
            + np.log(number_scores[fronts[:, 1] - 1])
            + np.log(number_scores[fronts[:, 2] - 1])
            + np.log(number_scores[fronts[:, 3] - 1])
            + np.log(number_scores[fronts[:, 4] - 1])
        ).astype(np.float32)
        base_front_bonus = np.zeros(fronts.shape[0], dtype=np.float32)
        if base_tail_flags["front_tail_len"]:
            base_front_bonus += CTX["base_tail_front_len_bonus"][issue_index][selector["front_tail_len_by_front"]]
        if base_tail_flags["front_tail_mask"]:
            base_front_bonus += CTX["base_tail_front_mask_bonus"][issue_index][tail_masks]
        entity_front_bonus = np.zeros(fronts.shape[0], dtype=np.float32)
        if entity_flags[ENTITY_INDEX["front_entity_run_len"]]:
            entity_front_bonus += CTX["front_entity_len_bonus"][issue_index][selector["front_entity_len"]]
        if entity_flags[ENTITY_INDEX["front_entity_run_pattern"]]:
            entity_front_bonus += CTX["front_entity_pattern_bonus"][issue_index][selector["front_entity_pattern_id"]]
        if entity_flags[ENTITY_INDEX["front_entity_group_count"]]:
            entity_front_bonus += CTX["front_entity_group_bonus"][issue_index][selector["front_entity_group_count"]]

        pair_scores = np.maximum(CTX["pair_raw"][issue_index], 0.0)
        pair_log_scores = np.full(len(ALL_BACK_PAIRS), -np.inf, dtype=np.float32)
        positive = pair_scores > 0.0
        pair_log_scores[positive] = np.log(pair_scores[positive]).astype(np.float32)

        base_combined_bonus = np.zeros((fronts.shape[0], len(ALL_BACK_PAIRS)), dtype=np.float32)
        if base_tail_flags["combined_tail_group_count"]:
            base_combined_bonus += CTX["base_tail_combined_group_bonus"][issue_index][selector["tail_combined_group_table"]]
        if base_tail_flags["cross_zone_bridge"]:
            base_combined_bonus += CTX["base_tail_bridge_bonus"][issue_index][selector["tail_bridge_table"]]
        entity_combined_bonus = np.zeros_like(base_combined_bonus)
        if entity_flags[ENTITY_INDEX["combined_entity_run_len"]]:
            entity_combined_bonus += CTX["combined_entity_len_bonus"][issue_index][selector["combined_entity_len_table"]]
        if entity_flags[ENTITY_INDEX["combined_entity_group_count"]]:
            entity_combined_bonus += CTX["combined_entity_group_bonus"][issue_index][selector["combined_entity_group_count_table"]]
        if entity_flags[ENTITY_INDEX["cross_zone_entity_bridge"]]:
            entity_combined_bonus += CTX["entity_bridge_bonus"][issue_index][selector["combined_entity_bridge_table"]]

        total_scores = (front_log_scores[:, None] + base_front_bonus[:, None] + entity_front_bonus[:, None] + base_combined_bonus + entity_combined_bonus + float(back_weight) * pair_log_scores[None, :]).astype(np.float32)
        if gate_flag:
            total_scores = np.where(selector["combined_entity_has_run_table"], total_scores, -np.inf)

        flat_index = int(np.argmax(total_scores))
        front_index = int(flat_index // len(ALL_BACK_PAIRS))
        pair_index = int(flat_index % len(ALL_BACK_PAIRS))
        chosen_front = tuple(int(value) for value in fronts[front_index].tolist())
        chosen_pair = tuple(int(value) for value in PAIR_ARRAY[pair_index].tolist())
        truth_front = tuple(int(value) for value in CTX["truth_fronts"][issue_index].tolist())
        truth_back = tuple(int(value) for value in CTX["truth_backs"][issue_index].tolist())
        front_hits = int(len(set(chosen_front) & set(truth_front)))
        back_hits = int(len(set(chosen_pair) & set(truth_back)))
        atomic_counts[front_hits, back_hits] += 1
        total_front_hit_count += float(front_hits)
        total_back_atomic_hit_count += float(back_hits)
        if back_hits == 2:
            total_back_full_hit_count += 1.0
        prize_level = int(CTX["prize_level_tables"][issue_index][front_hits, back_hits])
        ticket_revenue = float(CTX["payout_tables"][issue_index][front_hits, back_hits])
        ticket_profit = ticket_revenue - 2.0
        total_profit += ticket_profit
        total_priority_score += float(front_hits * 100 + back_hits * 10 + prize_level)
        if prize_level > 0:
            winning_ticket_count += 1
            issues_with_any_prize += 1
            prize_level_counts[prize_level] += 1
        if ticket_profit > best_issue_profit:
            best_issue_profit = ticket_profit
            best_issue_payload = {"issue_id": str(CTX["issue_ids"][issue_index]), "draw_date": str(CTX["draw_date_strs"][issue_index]), "ticket_profit": round(ticket_profit, 6), "ticket_revenue": round(ticket_revenue, 6)}
        if include_rows:
            rows.append({"issue_id": str(CTX["issue_ids"][issue_index]), "draw_date": str(CTX["draw_date_strs"][issue_index]), "ticket_front": list(chosen_front), "ticket_back": list(chosen_pair), "truth_front": list(truth_front), "truth_back": list(truth_back), "front_hits": front_hits, "back_hits": back_hits, "prize_level": prize_level, "ticket_revenue": round(ticket_revenue, 6), "ticket_profit": round(ticket_profit, 6)})

    summary = summarize_result(case, total_profit=total_profit, winning_ticket_count=winning_ticket_count, issues_with_any_prize=issues_with_any_prize, total_back_atomic_hit_count=total_back_atomic_hit_count, total_back_full_hit_count=total_back_full_hit_count, total_front_hit_count=total_front_hit_count, total_priority_score=total_priority_score, atomic_counts=atomic_counts, prize_level_counts=prize_level_counts, best_issue=best_issue_payload, issue_count=issue_count)
    return summary, rows if include_rows else None


def eval_chunk(task: dict[str, object]) -> list[dict[str, object]]:
    return [evaluate_case(case, include_rows=False)[0] for case in task["cases"]]


def run_period(*, cache_path: Path, selector_path: Path, base_tail_feature_keys: list[str], back_weight: float, workers: int, chunk_size: int) -> dict[str, object]:
    cases = build_entity_cases()
    case_lookup = {str(case["combo_id"]): case for case in cases}
    tasks = [
        {"cases": cases[start : start + max(1, int(chunk_size))]}
        for start in range(0, len(cases), max(1, int(chunk_size)))
    ]
    ranked_results: list[dict[str, object]] = []
    with ProcessPoolExecutor(max_workers=max(1, int(workers)), initializer=init_worker, initargs=(str(cache_path), str(selector_path), float(back_weight), list(base_tail_feature_keys))) as executor:
        future_map = {executor.submit(eval_chunk, task): task for task in tasks}
        for future in as_completed(future_map):
            ranked_results.extend(future.result())
    ranked_results = sorted(ranked_results, key=combo_rank_key, reverse=True)
    best_case = case_lookup[str(ranked_results[0]["combo_id"])]
    init_worker(str(cache_path), str(selector_path), float(back_weight), list(base_tail_feature_keys))
    best_summary, best_rows = evaluate_case(best_case, include_rows=True)
    return {"result_count": len(ranked_results), "ranked_results": ranked_results, "best": best_summary, "best_rows": best_rows}

def build_prediction(*, draws, selector: dict[str, np.ndarray], base_windows: list[str], base_tail_feature_keys: list[str], case: dict[str, object], pair_cfg: dict[str, object], front_cfg: dict[str, object], back_weight: float) -> dict[str, object]:
    front_raw = np.zeros(35, dtype=np.float64)
    pair_raw = np.zeros(66, dtype=np.float64)
    base_tail_front_len_bonus = np.zeros(6, dtype=np.float64)
    base_tail_front_mask_bonus = np.zeros(MASK_SPACE, dtype=np.float64)
    base_tail_combined_group_bonus = np.zeros(8, dtype=np.float64)
    base_tail_bridge_bonus = np.zeros(2, dtype=np.float64)
    front_entity_len_bonus = np.zeros(6, dtype=np.float64)
    combined_entity_len_bonus = np.zeros(8, dtype=np.float64)
    front_entity_pattern_bonus = np.zeros(len(selector["front_entity_pattern_codes"]), dtype=np.float64)
    front_entity_group_bonus = np.zeros(6, dtype=np.float64)
    combined_entity_group_bonus = np.zeros(8, dtype=np.float64)
    entity_bridge_bonus = np.zeros(2, dtype=np.float64)
    weight = 1.0 / max(1, len(base_windows))

    for window_key in base_windows:
        idx = hist_draws(len(draws), int(WINDOW_VALUES[window_key]))
        history_fronts = [draws[i].front_numbers for i in idx if len(draws[i].front_numbers) == 5]
        history_pairs = [draws[i].back_numbers for i in idx]
        pair_prediction = predict_pair_dirichlet(history_pairs, window=max(1, len(history_pairs)), decay=float(pair_cfg.get("decay", 0.01)), gamma=float(pair_cfg.get("gamma", 1.0)), topk=66, recency_layers=None)
        front_prediction = predict_front_dirichlet(history_fronts, window=max(1, len(history_fronts)), decay=float(front_cfg.get("decay", 0.01)), alpha=float(front_cfg.get("alpha", 1.0)), gap_beta=0.0, number_pool_size=int(front_cfg.get("number_pool_size", 8)), topk=1, recency_layers=None, include_history_fronts=False)
        for number in range(1, 36):
            front_raw[number - 1] += weight * float(front_prediction.number_scores.get(number, 0.0))
        for pair_index, pair in enumerate(ALL_BACK_PAIRS):
            pair_raw[pair_index] += weight * float(pair_prediction.pair_scores.get(pair, 0.0))
        front_tail_slice = np.array([tail_digit_mask(front) for front in history_fronts], dtype=np.uint16)
        combined_tail_slice = np.array([tail_digit_mask(tuple(draws[i].front_numbers) + tuple(draws[i].back_numbers)) for i in idx], dtype=np.uint16)
        tail_bridge_slice = np.array([int(has_cross_zone_bridge(tail_digit_mask(draws[i].front_numbers), tail_digit_mask(draws[i].back_numbers))) for i in idx], dtype=np.int8)
        base_tail_front_len_bonus += weight * centered_log_bonus(np.bincount(MASK_LONGEST_RUN[front_tail_slice], minlength=6), alpha=1.0)
        base_tail_front_mask_bonus += weight * centered_log_bonus(np.bincount(front_tail_slice, minlength=MASK_SPACE), alpha=0.1)
        base_tail_combined_group_bonus += weight * centered_log_bonus(np.bincount(MASK_GROUP_COUNT[combined_tail_slice], minlength=8), alpha=1.0)
        base_tail_bridge_bonus += weight * centered_log_bonus(np.bincount(tail_bridge_slice, minlength=2), alpha=1.0)
        history_front_matrix = np.array(history_fronts, dtype=np.int16) if history_fronts else np.zeros((0, 5), dtype=np.int16)
        history_pair_matrix = np.array(history_pairs, dtype=np.int16) if history_pairs else np.zeros((0, 2), dtype=np.int16)
        front_entity_masks = numbers_to_mask_batch(history_front_matrix) if len(history_front_matrix) else np.zeros(0, dtype=np.uint64)
        combined_entity_masks = np.bitwise_or(front_entity_masks, numbers_to_mask_batch(history_pair_matrix)) if len(history_front_matrix) else np.zeros(0, dtype=np.uint64)
        entity_bridge_slice = np.zeros(len(idx), dtype=np.int8)
        for local_index, hist_draw_index in enumerate(idx):
            front_mask_value = int(numbers_to_mask_batch(np.array([draws[hist_draw_index].front_numbers], dtype=np.int16))[0])
            neighbor_mask = int(pair_neighbor_mask(tuple(draws[hist_draw_index].back_numbers)))
            entity_bridge_slice[local_index] = int((front_mask_value & neighbor_mask) > 0)
        front_len_slice, front_group_slice, front_pattern_code_slice, _ = batch_run_stats(front_entity_masks)
        combined_len_slice, combined_group_slice, _, _ = batch_run_stats(combined_entity_masks)
        front_pattern_ids = np.searchsorted(selector["front_entity_pattern_codes"], front_pattern_code_slice)
        front_entity_len_bonus += weight * centered_log_bonus(np.bincount(front_len_slice, minlength=6), alpha=1.0)
        combined_entity_len_bonus += weight * centered_log_bonus(np.bincount(combined_len_slice, minlength=8), alpha=1.0)
        front_entity_pattern_bonus += weight * centered_log_bonus(np.bincount(front_pattern_ids, minlength=len(selector["front_entity_pattern_codes"])), alpha=1.0)
        front_entity_group_bonus += weight * centered_log_bonus(np.bincount(front_group_slice, minlength=6), alpha=1.0)
        combined_entity_group_bonus += weight * centered_log_bonus(np.bincount(combined_group_slice, minlength=8), alpha=1.0)
        entity_bridge_bonus += weight * centered_log_bonus(np.bincount(entity_bridge_slice, minlength=2), alpha=1.0)

    base_tail_flags = {"front_tail_len": "front_tail_len" in base_tail_feature_keys, "front_tail_mask": "front_tail_mask" in base_tail_feature_keys, "combined_tail_group_count": "combined_tail_group_count" in base_tail_feature_keys, "cross_zone_bridge": "cross_zone_bridge" in base_tail_feature_keys}
    entity_flags = feature_flags(int(case["feature_mask"]))
    gate_flag = bool(entity_flags[ENTITY_INDEX["gate_combined_entity_run"]])
    front_scores = norm_rows(front_raw[None, :])[0]
    excluded_pair = least_frequent_back_pair([tuple(draw.back_numbers) for draw in draws])
    excluded_pair_index = np.array([PAIR_INDEX[excluded_pair]]) if excluded_pair is not None else np.array([-1], dtype=np.int16)
    pair_scores = norm_rows(pair_raw[None, :], excluded_pair_index)[0]
    fronts = selector["fronts"]
    number_scores = np.maximum(front_scores, EPS)
    front_log_scores = (np.log(number_scores[fronts[:, 0] - 1]) + np.log(number_scores[fronts[:, 1] - 1]) + np.log(number_scores[fronts[:, 2] - 1]) + np.log(number_scores[fronts[:, 3] - 1]) + np.log(number_scores[fronts[:, 4] - 1])).astype(np.float32)
    base_front_bonus = np.zeros(fronts.shape[0], dtype=np.float32)
    if base_tail_flags["front_tail_len"]:
        base_front_bonus += base_tail_front_len_bonus[selector["front_tail_len_by_front"]]
    if base_tail_flags["front_tail_mask"]:
        base_front_bonus += base_tail_front_mask_bonus[selector["tail_masks"]]
    entity_front_bonus = np.zeros(fronts.shape[0], dtype=np.float32)
    if entity_flags[ENTITY_INDEX["front_entity_run_len"]]:
        entity_front_bonus += front_entity_len_bonus[selector["front_entity_len"]]
    if entity_flags[ENTITY_INDEX["front_entity_run_pattern"]]:
        entity_front_bonus += front_entity_pattern_bonus[selector["front_entity_pattern_id"]]
    if entity_flags[ENTITY_INDEX["front_entity_group_count"]]:
        entity_front_bonus += front_entity_group_bonus[selector["front_entity_group_count"]]
    pair_positive = np.maximum(pair_scores, 0.0)
    pair_log_scores = np.full(len(pair_scores), -np.inf, dtype=np.float32)
    pair_log_scores[pair_positive > 0.0] = np.log(pair_positive[pair_positive > 0.0]).astype(np.float32)
    base_combined_bonus = np.zeros((fronts.shape[0], len(ALL_BACK_PAIRS)), dtype=np.float32)
    if base_tail_flags["combined_tail_group_count"]:
        base_combined_bonus += base_tail_combined_group_bonus[selector["tail_combined_group_table"]]
    if base_tail_flags["cross_zone_bridge"]:
        base_combined_bonus += base_tail_bridge_bonus[selector["tail_bridge_table"]]
    entity_combined_bonus = np.zeros_like(base_combined_bonus)
    if entity_flags[ENTITY_INDEX["combined_entity_run_len"]]:
        entity_combined_bonus += combined_entity_len_bonus[selector["combined_entity_len_table"]]
    if entity_flags[ENTITY_INDEX["combined_entity_group_count"]]:
        entity_combined_bonus += combined_entity_group_bonus[selector["combined_entity_group_count_table"]]
    if entity_flags[ENTITY_INDEX["cross_zone_entity_bridge"]]:
        entity_combined_bonus += entity_bridge_bonus[selector["combined_entity_bridge_table"]]
    total_scores = (front_log_scores[:, None] + base_front_bonus[:, None] + entity_front_bonus[:, None] + base_combined_bonus + entity_combined_bonus + float(back_weight) * pair_log_scores[None, :]).astype(np.float32)
    if gate_flag:
        total_scores = np.where(selector["combined_entity_has_run_table"], total_scores, -np.inf)
    history_exact = {(tuple(draw.front_numbers), tuple(draw.back_numbers)) for draw in draws}
    front_lookup = {tuple(front.tolist()): idx for idx, front in enumerate(fronts)}
    for hist_front, hist_back in history_exact:
        front_idx = front_lookup.get(hist_front)
        pair_idx = PAIR_INDEX.get(tuple(int(value) for value in hist_back))
        if front_idx is not None and pair_idx is not None:
            total_scores[int(front_idx), int(pair_idx)] = -np.inf
    flat_index = int(np.argmax(total_scores))
    front_index = int(flat_index // len(ALL_BACK_PAIRS))
    pair_index = int(flat_index % len(ALL_BACK_PAIRS))
    return {"predicted_issue_id": str(max(int(draw.issue_id) for draw in draws if str(draw.issue_id).isdigit()) + 1), "source_latest_issue": str(draws[-1].issue_id), "source_latest_draw_date": str(draws[-1].draw_date), "source_history_count": len(draws), "selection_mode": "window_combo_entity_feature_ablation_exact", "base_window_keys": list(base_windows), "base_window_combo_name": "+".join(base_windows), "base_tail_feature_keys": list(base_tail_feature_keys), "combo_id": str(case["combo_id"]), "combo_name": str(case["combo_name"]), "feature_mask": int(case["feature_mask"]), "feature_keys": list(case["feature_keys"]), "feature_labels": list(case["feature_labels"]), "ticket_front": fronts[front_index].astype(int).tolist(), "ticket_back": PAIR_ARRAY[pair_index].astype(int).tolist()}

def main() -> None:
    parser = argparse.ArgumentParser(description="Exact entity-run feature ablation on top of strongest window combo + feat_202")
    parser.add_argument("--source-file", default=None)
    parser.add_argument("--base-report", default=str(DEFAULT_BASE_REPORT))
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
    base_selection = load_base_selection(Path(args.base_report))
    base_windows = list(base_selection["window_keys"])
    base_tail_feature_keys = list(base_selection["base_tail_feature_keys"])
    source_file = resolve_source_file(ROOT_DIR, source_file=args.source_file, pattern=str(config.get("backtest.source_pattern", "data/raw/dlt_clean_*.json")))
    source_hash = file_sha256(source_file)
    rows = load_clean_rows(source_file)
    draws = attach_rule_versions(normalize_back_draw_rows(rows, source_file, source_hash), list(config.get("backtest.rule_versions", [])))
    draw_dates = [iso_date(draw.draw_date) for draw in draws]
    pair_cfg = dict(config.get("backtest.pair", {}))
    front_cfg = dict(config.get("backtest.front", {}))

    cache_root = paths.processed_dir / "window_combo_entity_feature_exact"
    cache_root.mkdir(parents=True, exist_ok=True)
    selector_path = cache_root / "static_selector_entity_v1.npz"
    build_static_selector(selector_path)
    selection_cache = cache_root / ("selection_" + cache_digest(source_hash, str(draws[-1].issue_id), str(args.selection_start), str(args.selection_end), base_windows, base_tail_feature_keys, pair_cfg, front_cfg) + ".npz")
    build_cache(draws=draws, draw_dates=draw_dates, selector=build_static_selector(selector_path), base_windows=base_windows, pair_cfg=pair_cfg, front_cfg=front_cfg, period_start=iso_date(args.selection_start), period_end=iso_date(args.selection_end), cache_path=selection_cache)
    validation_cache = cache_root / ("validation_" + cache_digest(source_hash, str(draws[-1].issue_id), str(args.validation_start), str(args.validation_end), base_windows, base_tail_feature_keys, pair_cfg, front_cfg) + ".npz")
    build_cache(draws=draws, draw_dates=draw_dates, selector=build_static_selector(selector_path), base_windows=base_windows, pair_cfg=pair_cfg, front_cfg=front_cfg, period_start=iso_date(args.validation_start), period_end=iso_date(args.validation_end), cache_path=validation_cache)

    start_selection = time.perf_counter()
    selection = run_period(cache_path=selection_cache, selector_path=selector_path, base_tail_feature_keys=base_tail_feature_keys, back_weight=float(args.back_weight), workers=int(args.workers), chunk_size=int(args.chunk_size))
    selection_runtime = round(time.perf_counter() - start_selection, 3)
    selection["period_start"] = str(args.selection_start)
    selection["period_end"] = str(args.selection_end)
    start_validation = time.perf_counter()
    validation = run_period(cache_path=validation_cache, selector_path=selector_path, base_tail_feature_keys=base_tail_feature_keys, back_weight=float(args.back_weight), workers=int(args.workers), chunk_size=int(args.chunk_size))
    validation_runtime = round(time.perf_counter() - start_validation, 3)
    validation["period_start"] = str(args.validation_start)
    validation["period_end"] = str(args.validation_end)
    selected_pair_validation = next(item for item in validation["ranked_results"] if str(item["combo_id"]) == str(selection["best"]["combo_id"]))
    selector = build_static_selector(selector_path)
    prediction = build_prediction(draws=draws, selector=selector, base_windows=base_windows, base_tail_feature_keys=base_tail_feature_keys, case=selection["best"], pair_cfg=pair_cfg, front_cfg=front_cfg, back_weight=float(args.back_weight))

    payload = {"created_at": datetime.now().isoformat(timespec="seconds"), "source_file": str(source_file), "source_hash": source_hash, "source_issue_count": len(draws), "source_latest_issue": str(draws[-1].issue_id), "source_latest_draw_date": str(draws[-1].draw_date), "base_report": str(base_selection["report_path"]), "base_window_keys": base_windows, "base_window_combo_name": str(base_selection["window_combo_name"]), "base_tail_combo_id": str(base_selection["base_tail_combo_id"]), "base_tail_feature_keys": base_tail_feature_keys, "candidate_entity_feature_count": len(ENTITY_FEATURES), "candidate_entity_case_count": len(build_entity_cases()), "selection_runtime_sec": selection_runtime, "validation_runtime_sec": validation_runtime, "ranking_rule": {"high_grade_threshold": "4+1", "priority_order": list(HIGH)}, "entity_features": [dict(item) for item in ENTITY_FEATURES], "selection": selection, "validation": validation, "selected_pair_validation": selected_pair_validation, "prediction": prediction}

    reports_dir = paths.reports_dir / "window_combo_entity_feature_exact"
    reports_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = reports_dir / f"window_combo_entity_feature_exact_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    json_path = run_dir / "window_combo_entity_feature_exact.json"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    (reports_dir / "window_combo_entity_feature_exact_latest.json").write_text(json_path.read_text(encoding="utf-8"), encoding="utf-8")
    selection_rows_path = run_dir / "selection_best_rows.jsonl"
    with selection_rows_path.open("w", encoding="utf-8") as handle:
        for row in selection["best_rows"]:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    (reports_dir / "selection_best_rows_latest.jsonl").write_text(selection_rows_path.read_text(encoding="utf-8"), encoding="utf-8")
    validation_rows_path = run_dir / "validation_best_rows.jsonl"
    with validation_rows_path.open("w", encoding="utf-8") as handle:
        for row in validation["best_rows"]:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    (reports_dir / "validation_best_rows_latest.jsonl").write_text(validation_rows_path.read_text(encoding="utf-8"), encoding="utf-8")
    prediction_dir = paths.reports_dir / "predictions"
    prediction_dir.mkdir(parents=True, exist_ok=True)
    prediction_path = run_dir / f"predict_{prediction['predicted_issue_id']}_window_combo_entity_feature_exact.json"
    prediction_path.write_text(json.dumps(prediction, ensure_ascii=False, indent=2), encoding="utf-8")
    (prediction_dir / f"predict_{prediction['predicted_issue_id']}_window_combo_entity_feature_exact.json").write_text(prediction_path.read_text(encoding="utf-8"), encoding="utf-8")
    print(json.dumps({"selection_best": selection["best"], "selected_pair_validation": selected_pair_validation, "validation_best": validation["best"], "prediction": prediction}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
