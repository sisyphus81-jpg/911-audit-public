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
from src.dlt_back.generate.hard_exclusions import least_frequent_back_pair
from src.dlt_back.generate.topk_pairs import ALL_BACK_PAIRS
from src.dlt_back.io import file_sha256, load_clean_rows, resolve_source_file
from src.utils import AppConfig, PathManager, setup_logging
from scripts.run_window_combo_entity_feature_ablation_exact import (
    WINDOW_VALUES,
    batch_run_stats,
    build_cache as build_entity_cache,
    build_static_selector,
    cache_digest as entity_cache_digest,
    numbers_to_mask_batch,
    pair_neighbor_mask,
)
from scripts.run_window_combo_feature_top3_exact import (
    EPS,
    HIGH,
    MASK_GROUP_COUNT,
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

BASE_WINDOWS = [
    "draw4",
    "draw52",
    "draw57",
    "draw53",
    "draw56",
    "draw54",
    "draw55",
]
SHORT_WINDOW = "draw4"
LONG_WINDOWS = ["draw52", "draw57", "draw53", "draw56", "draw54", "draw55"]
BASE_TAIL_202 = ["front_tail_len", "front_tail_mask", "combined_tail_group_count", "cross_zone_bridge"]
ENTITY_012 = ["combined_entity_run_len", "front_entity_run_pattern"]
ENTITY_097 = ["gate_combined_entity_run", "combined_entity_group_count", "cross_zone_entity_bridge"]
BASE_MODES = {
    "independent": ([], []),
    "tail202": (BASE_TAIL_202, []),
    "tail202_entity012": (BASE_TAIL_202, ENTITY_012),
    "tail202_entity097": (BASE_TAIL_202, ENTITY_097),
}

TREND_FEATURES = (
    {"key": "front_number_short_lift", "label": "front_number_short_lift"},
    {"key": "front_tail_digit_short_lift", "label": "front_tail_digit_short_lift"},
    {"key": "front_segment_pattern_short_lift", "label": "front_segment_pattern_short_lift"},
    {"key": "front_internal_pair_short_lift", "label": "front_internal_pair_short_lift"},
    {"key": "back_number_short_lift", "label": "back_number_short_lift"},
    {"key": "back_pair_short_lift", "label": "back_pair_short_lift"},
    {"key": "combined_tail_group_short_lift", "label": "combined_tail_group_short_lift"},
    {"key": "combined_entity_group_short_lift", "label": "combined_entity_group_short_lift"},
    {"key": "cross_zone_entity_bridge_short_lift", "label": "cross_zone_entity_bridge_short_lift"},
)
TREND_INDEX = {item["key"]: idx for idx, item in enumerate(TREND_FEATURES)}
SEGMENT_PATTERN_SIZE = 6**4
FRONT_PAIR_LIST = [(left, right) for left in range(1, 36) for right in range(left + 1, 36)]
FRONT_PAIR_INDEX = {pair: idx for idx, pair in enumerate(FRONT_PAIR_LIST)}
CTX: dict[str, object] = {}


def cupy_available() -> bool:
    try:
        import cupy as cp  # type: ignore

        return int(cp.cuda.runtime.getDeviceCount()) > 0
    except Exception:
        return False


def resolve_device(requested: str) -> str:
    value = str(requested).lower()
    if value == "auto":
        return "cuda" if cupy_available() else "cpu"
    if value == "cuda" and not cupy_available():
        raise RuntimeError("CUDA requested but CuPy/GPU is not available.")
    if value not in {"cpu", "cuda"}:
        raise ValueError(f"unknown device: {requested}")
    return value


def trend_flags(feature_mask: int) -> np.ndarray:
    return np.array([1 if feature_mask & (1 << idx) else 0 for idx in range(len(TREND_FEATURES))], dtype=np.int8)


def segment_id(number: int) -> int:
    value = int(number)
    if value <= 9:
        return 0
    if value <= 19:
        return 1
    if value <= 29:
        return 2
    return 3


def segment_pattern_code(numbers: tuple[int, ...] | list[int] | np.ndarray) -> int:
    counts = [0, 0, 0, 0]
    for number in numbers:
        counts[segment_id(int(number))] += 1
    return int(counts[0] + 6 * counts[1] + 36 * counts[2] + 216 * counts[3])


def front_internal_pair_indices(numbers: tuple[int, ...] | list[int] | np.ndarray) -> list[int]:
    values = [int(value) for value in numbers]
    return [FRONT_PAIR_INDEX[(values[left], values[right])] for left in range(5) for right in range(left + 1, 5)]


def build_trend_selector(*, entity_selector_path: Path, cache_path: Path) -> dict[str, np.ndarray]:
    if cache_path.exists():
        payload = np.load(cache_path, allow_pickle=False)
        return {key: payload[key] for key in payload.files}

    entity_selector = np.load(entity_selector_path, allow_pickle=False)
    fronts = entity_selector["fronts"].astype(np.int16)
    segment_codes = np.zeros(fronts.shape[0], dtype=np.int16)
    internal_pairs = np.zeros((fronts.shape[0], 10), dtype=np.int16)
    for index, front in enumerate(fronts):
        values = front.astype(int).tolist()
        segment_codes[index] = segment_pattern_code(values)
        internal_pairs[index] = np.array(front_internal_pair_indices(values), dtype=np.int16)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        front_segment_pattern_codes=segment_codes,
        front_internal_pair_indices=internal_pairs,
    )
    payload = np.load(cache_path, allow_pickle=False)
    return {key: payload[key] for key in payload.files}


def trend_cache_digest(
    source_hash: str,
    latest_issue: str,
    period_start: str,
    period_end: str,
    base_windows: list[str],
) -> str:
    payload = {
        "source_hash": source_hash,
        "latest_issue": latest_issue,
        "period_start": period_start,
        "period_end": period_end,
        "base_windows": base_windows,
        "short_window": SHORT_WINDOW,
        "long_windows": LONG_WINDOWS,
        "trend_features": TREND_FEATURES,
        "version": 1,
    }
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def draw_index_counts(draws, indices: list[int], front_pattern_codes: np.ndarray) -> dict[str, np.ndarray]:
    front_number_counts = np.zeros(35, dtype=np.int32)
    front_tail_counts = np.zeros(10, dtype=np.int32)
    front_segment_pattern_counts = np.zeros(SEGMENT_PATTERN_SIZE, dtype=np.int32)
    front_internal_pair_counts = np.zeros(len(FRONT_PAIR_LIST), dtype=np.int32)
    back_number_counts = np.zeros(12, dtype=np.int32)
    back_pair_counts = np.zeros(len(ALL_BACK_PAIRS), dtype=np.int32)
    combined_tail_group_counts = np.zeros(8, dtype=np.int32)
    combined_entity_group_counts = np.zeros(8, dtype=np.int32)
    cross_zone_entity_bridge_counts = np.zeros(2, dtype=np.int32)
    front_entity_pattern_counts = np.zeros(len(front_pattern_codes), dtype=np.int32)

    if not indices:
        return {
            "front_number": front_number_counts,
            "front_tail": front_tail_counts,
            "front_segment_pattern": front_segment_pattern_counts,
            "front_internal_pair": front_internal_pair_counts,
            "back_number": back_number_counts,
            "back_pair": back_pair_counts,
            "combined_tail_group": combined_tail_group_counts,
            "combined_entity_group": combined_entity_group_counts,
            "cross_zone_entity_bridge": cross_zone_entity_bridge_counts,
            "front_entity_pattern": front_entity_pattern_counts,
        }

    front_matrix = np.array([draws[index].front_numbers for index in indices], dtype=np.int16)
    back_matrix = np.array([draws[index].back_numbers for index in indices], dtype=np.int16)
    front_masks = numbers_to_mask_batch(front_matrix)
    combined_masks = np.bitwise_or(front_masks, numbers_to_mask_batch(back_matrix))
    _, _, front_pattern_slice, _ = batch_run_stats(front_masks)
    _, combined_group_slice, _, _ = batch_run_stats(combined_masks)
    front_pattern_ids = np.searchsorted(front_pattern_codes, front_pattern_slice)

    for local_index, draw_index in enumerate(indices):
        front = tuple(int(value) for value in draws[draw_index].front_numbers)
        back = tuple(int(value) for value in draws[draw_index].back_numbers)
        for number in front:
            front_number_counts[number - 1] += 1
            front_tail_counts[number % 10] += 1
        for pair_index in front_internal_pair_indices(front):
            front_internal_pair_counts[pair_index] += 1
        front_segment_pattern_counts[segment_pattern_code(front)] += 1
        for number in back:
            back_number_counts[number - 1] += 1
        back_pair_counts[PAIR_INDEX[back]] += 1
        combined_tail_group_counts[int(MASK_GROUP_COUNT[tail_digit_mask(front + back)])] += 1
        front_mask_value = int(front_masks[local_index])
        neighbor_mask = int(pair_neighbor_mask(back))
        cross_zone_entity_bridge_counts[int((front_mask_value & neighbor_mask) > 0)] += 1

    combined_entity_group_counts += np.bincount(combined_group_slice, minlength=8).astype(np.int32)
    front_entity_pattern_counts += np.bincount(front_pattern_ids, minlength=len(front_pattern_codes)).astype(np.int32)
    return {
        "front_number": front_number_counts,
        "front_tail": front_tail_counts,
        "front_segment_pattern": front_segment_pattern_counts,
        "front_internal_pair": front_internal_pair_counts,
        "back_number": back_number_counts,
        "back_pair": back_pair_counts,
        "combined_tail_group": combined_tail_group_counts,
        "combined_entity_group": combined_entity_group_counts,
        "cross_zone_entity_bridge": cross_zone_entity_bridge_counts,
        "front_entity_pattern": front_entity_pattern_counts,
    }


def short_minus_long_bonus(short_counts: np.ndarray, long_counts: list[np.ndarray], *, alpha: float) -> np.ndarray:
    short_bonus = centered_log_bonus(short_counts, alpha=alpha).astype(np.float32)
    if not long_counts:
        return short_bonus
    long_bonus = np.zeros_like(short_bonus, dtype=np.float32)
    for counts in long_counts:
        long_bonus += centered_log_bonus(counts, alpha=alpha).astype(np.float32)
    long_bonus /= float(len(long_counts))
    return (short_bonus - long_bonus).astype(np.float32)


def build_trend_cache(
    *,
    draws,
    draw_dates,
    entity_selector: dict[str, np.ndarray],
    base_windows: list[str],
    period_start,
    period_end,
    cache_path: Path,
) -> dict[str, np.ndarray]:
    if cache_path.exists():
        payload = np.load(cache_path, allow_pickle=False)
        return {key: payload[key] for key in payload.files}

    issue_indices = [index for index, draw_date in enumerate(draw_dates) if period_start <= draw_date <= period_end]
    issue_count = len(issue_indices)
    front_pattern_codes = entity_selector["front_entity_pattern_codes"]

    front_number_trend_bonus = np.zeros((issue_count, 35), dtype=np.float32)
    front_tail_digit_trend_bonus = np.zeros((issue_count, 10), dtype=np.float32)
    front_segment_pattern_trend_bonus = np.zeros((issue_count, SEGMENT_PATTERN_SIZE), dtype=np.float32)
    front_internal_pair_trend_bonus = np.zeros((issue_count, len(FRONT_PAIR_LIST)), dtype=np.float32)
    back_number_trend_bonus = np.zeros((issue_count, 12), dtype=np.float32)
    back_pair_trend_bonus = np.zeros((issue_count, len(ALL_BACK_PAIRS)), dtype=np.float32)
    combined_tail_group_trend_bonus = np.zeros((issue_count, 8), dtype=np.float32)
    combined_entity_group_trend_bonus = np.zeros((issue_count, 8), dtype=np.float32)
    cross_zone_entity_bridge_trend_bonus = np.zeros((issue_count, 2), dtype=np.float32)
    front_entity_pattern_trend_bonus = np.zeros((issue_count, len(front_pattern_codes)), dtype=np.float32)

    long_windows = [window for window in base_windows if window != SHORT_WINDOW]
    for row_index, draw_index in enumerate(issue_indices):
        short_counts = draw_index_counts(draws, hist_draws(draw_index, int(WINDOW_VALUES[SHORT_WINDOW])), front_pattern_codes)
        long_count_rows = [
            draw_index_counts(draws, hist_draws(draw_index, int(WINDOW_VALUES[window_key])), front_pattern_codes)
            for window_key in long_windows
        ]

        front_number_trend_bonus[row_index] = short_minus_long_bonus(
            short_counts["front_number"],
            [row["front_number"] for row in long_count_rows],
            alpha=1.0,
        )
        front_tail_digit_trend_bonus[row_index] = short_minus_long_bonus(
            short_counts["front_tail"],
            [row["front_tail"] for row in long_count_rows],
            alpha=1.0,
        )
        front_segment_pattern_trend_bonus[row_index] = short_minus_long_bonus(
            short_counts["front_segment_pattern"],
            [row["front_segment_pattern"] for row in long_count_rows],
            alpha=0.5,
        )
        front_internal_pair_trend_bonus[row_index] = short_minus_long_bonus(
            short_counts["front_internal_pair"],
            [row["front_internal_pair"] for row in long_count_rows],
            alpha=0.3,
        )
        back_number_trend_bonus[row_index] = short_minus_long_bonus(
            short_counts["back_number"],
            [row["back_number"] for row in long_count_rows],
            alpha=1.0,
        )
        back_pair_trend_bonus[row_index] = short_minus_long_bonus(
            short_counts["back_pair"],
            [row["back_pair"] for row in long_count_rows],
            alpha=0.5,
        )
        combined_tail_group_trend_bonus[row_index] = short_minus_long_bonus(
            short_counts["combined_tail_group"],
            [row["combined_tail_group"] for row in long_count_rows],
            alpha=1.0,
        )
        combined_entity_group_trend_bonus[row_index] = short_minus_long_bonus(
            short_counts["combined_entity_group"],
            [row["combined_entity_group"] for row in long_count_rows],
            alpha=1.0,
        )
        cross_zone_entity_bridge_trend_bonus[row_index] = short_minus_long_bonus(
            short_counts["cross_zone_entity_bridge"],
            [row["cross_zone_entity_bridge"] for row in long_count_rows],
            alpha=1.0,
        )
        front_entity_pattern_trend_bonus[row_index] = short_minus_long_bonus(
            short_counts["front_entity_pattern"],
            [row["front_entity_pattern"] for row in long_count_rows],
            alpha=0.5,
        )

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        front_number_trend_bonus=front_number_trend_bonus,
        front_tail_digit_trend_bonus=front_tail_digit_trend_bonus,
        front_segment_pattern_trend_bonus=front_segment_pattern_trend_bonus,
        front_internal_pair_trend_bonus=front_internal_pair_trend_bonus,
        back_number_trend_bonus=back_number_trend_bonus,
        back_pair_trend_bonus=back_pair_trend_bonus,
        combined_tail_group_trend_bonus=combined_tail_group_trend_bonus,
        combined_entity_group_trend_bonus=combined_entity_group_trend_bonus,
        cross_zone_entity_bridge_trend_bonus=cross_zone_entity_bridge_trend_bonus,
        front_entity_pattern_trend_bonus=front_entity_pattern_trend_bonus,
    )
    payload = np.load(cache_path, allow_pickle=False)
    return {key: payload[key] for key in payload.files}


def init_worker(
    entity_cache_path: str,
    entity_selector_path: str,
    trend_cache_path: str,
    trend_selector_path: str,
    back_weight: float,
    base_tail_feature_keys: list[str],
    base_entity_feature_keys: list[str],
    device: str = "cpu",
) -> None:
    entity_payload = np.load(entity_cache_path, allow_pickle=False)
    entity_selector = np.load(entity_selector_path, allow_pickle=False)
    trend_payload = np.load(trend_cache_path, allow_pickle=False)
    trend_selector = np.load(trend_selector_path, allow_pickle=False)
    CTX.clear()
    CTX.update({key: entity_payload[key] for key in entity_payload.files})
    CTX["entity_selector"] = {key: entity_selector[key] for key in entity_selector.files}
    CTX.update({key: trend_payload[key] for key in trend_payload.files})
    CTX["trend_selector"] = {key: trend_selector[key] for key in trend_selector.files}
    CTX["back_weight"] = float(back_weight)
    CTX["base_tail_flags"] = {
        "front_tail_len": "front_tail_len" in base_tail_feature_keys,
        "front_tail_mask": "front_tail_mask" in base_tail_feature_keys,
        "combined_tail_group_count": "combined_tail_group_count" in base_tail_feature_keys,
        "cross_zone_bridge": "cross_zone_bridge" in base_tail_feature_keys,
    }
    CTX["base_entity_flags"] = {
        "gate_combined_entity_run": "gate_combined_entity_run" in base_entity_feature_keys,
        "front_entity_run_len": "front_entity_run_len" in base_entity_feature_keys,
        "combined_entity_run_len": "combined_entity_run_len" in base_entity_feature_keys,
        "front_entity_run_pattern": "front_entity_run_pattern" in base_entity_feature_keys,
        "front_entity_group_count": "front_entity_group_count" in base_entity_feature_keys,
        "combined_entity_group_count": "combined_entity_group_count" in base_entity_feature_keys,
        "cross_zone_entity_bridge": "cross_zone_entity_bridge" in base_entity_feature_keys,
    }
    CTX["device"] = str(device)
    if str(device) == "cuda":
        init_cuda_context()


def init_cuda_context() -> None:
    import cupy as cp  # type: ignore

    selector = CTX["entity_selector"]
    trend_selector = CTX["trend_selector"]
    gpu: dict[str, object] = {"cp": cp}
    selector_keys = [
        "fronts",
        "tail_masks",
        "front_tail_len_by_front",
        "front_entity_len",
        "front_entity_pattern_id",
        "front_entity_group_count",
        "tail_combined_group_table",
        "tail_bridge_table",
        "combined_entity_len_table",
        "combined_entity_group_count_table",
        "combined_entity_bridge_table",
        "combined_entity_has_run_table",
    ]
    for key in selector_keys:
        gpu[key] = cp.asarray(selector[key])
    gpu["fronts_minus1"] = cp.asarray(selector["fronts"].astype(np.int16) - 1)
    gpu["front_tail_digits"] = cp.asarray(np.mod(selector["fronts"], 10).astype(np.int16))
    gpu["pair_array"] = cp.asarray(PAIR_ARRAY)
    gpu["pair_array_minus1"] = cp.asarray(PAIR_ARRAY.astype(np.int16) - 1)
    gpu["front_segment_pattern_codes"] = cp.asarray(trend_selector["front_segment_pattern_codes"])
    gpu["front_internal_pair_indices"] = cp.asarray(trend_selector["front_internal_pair_indices"])

    data_keys = [
        "front_raw",
        "pair_raw",
        "base_tail_front_len_bonus",
        "base_tail_front_mask_bonus",
        "base_tail_combined_group_bonus",
        "base_tail_bridge_bonus",
        "front_entity_len_bonus",
        "combined_entity_len_bonus",
        "front_entity_pattern_bonus",
        "front_entity_group_bonus",
        "combined_entity_group_bonus",
        "entity_bridge_bonus",
        "front_number_trend_bonus",
        "front_tail_digit_trend_bonus",
        "front_segment_pattern_trend_bonus",
        "front_internal_pair_trend_bonus",
        "back_number_trend_bonus",
        "back_pair_trend_bonus",
        "combined_tail_group_trend_bonus",
        "combined_entity_group_trend_bonus",
        "cross_zone_entity_bridge_trend_bonus",
    ]
    for key in data_keys:
        gpu[key] = cp.asarray(CTX[key])
    CTX["gpu"] = gpu


def summarize_result(
    case: dict[str, object],
    *,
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
) -> dict[str, object]:
    atomic_named = {
        f"{front}+{back}": int(atomic_counts[front, back])
        for front in range(6)
        for back in range(3)
        if int(atomic_counts[front, back]) > 0
    }
    prize_counts_named = {
        f"level_{level}": int(prize_level_counts[level])
        for level in range(1, len(prize_level_counts))
        if int(prize_level_counts[level]) > 0
    }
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
        "high_grade_hit_count": int(
            atomic_counts[5, 2] + atomic_counts[5, 1] + atomic_counts[5, 0] + atomic_counts[4, 2] + atomic_counts[4, 1]
        ),
    }


def build_trend_cases(base_mode: str, feature_masks: list[int] | None = None) -> list[dict[str, object]]:
    if feature_masks is None:
        mask_values = list(range(0, 1 << len(TREND_FEATURES)))
    else:
        mask_values = sorted({int(mask) for mask in feature_masks})
        invalid = [mask for mask in mask_values if mask < 0 or mask >= (1 << len(TREND_FEATURES))]
        if invalid:
            raise ValueError(f"invalid feature masks: {invalid}")
    cases = [
        {
            "combo_id": f"trend_{mask:03d}",
            "combo_name": f"baseline_{base_mode}" if mask == 0 else "",
            "feature_mask": int(mask),
            "feature_keys": [],
            "feature_labels": [],
        }
        for mask in mask_values
        if mask == 0
    ]
    for mask in [value for value in mask_values if value != 0]:
        keys = [TREND_FEATURES[idx]["key"] for idx in range(len(TREND_FEATURES)) if mask & (1 << idx)]
        labels = [TREND_FEATURES[idx]["label"] for idx in range(len(TREND_FEATURES)) if mask & (1 << idx)]
        cases.append(
            {
                "combo_id": f"trend_{mask:03d}",
                "combo_name": "+".join(keys),
                "feature_mask": int(mask),
                "feature_keys": keys,
                "feature_labels": labels,
            }
        )
    return cases


def evaluate_case(case: dict[str, object], include_rows: bool) -> tuple[dict[str, object], list[dict[str, object]] | None]:
    selector = CTX["entity_selector"]
    trend_selector = CTX["trend_selector"]
    back_weight = float(CTX["back_weight"])
    issue_count = int(CTX["truth_fronts"].shape[0])
    base_tail_flags = dict(CTX["base_tail_flags"])
    base_entity_flags = dict(CTX["base_entity_flags"])
    fronts = selector["fronts"]
    tail_masks = selector["tail_masks"]
    front_tail_digits = np.mod(fronts, 10).astype(np.int16)
    pair_tail_digits = np.mod(PAIR_ARRAY, 10).astype(np.int16)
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
    flags = trend_flags(int(case["feature_mask"]))
    gate_flag = bool(base_entity_flags["gate_combined_entity_run"])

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
        if base_entity_flags["front_entity_run_len"]:
            entity_front_bonus += CTX["front_entity_len_bonus"][issue_index][selector["front_entity_len"]]
        if base_entity_flags["front_entity_run_pattern"]:
            entity_front_bonus += CTX["front_entity_pattern_bonus"][issue_index][selector["front_entity_pattern_id"]]
        if base_entity_flags["front_entity_group_count"]:
            entity_front_bonus += CTX["front_entity_group_bonus"][issue_index][selector["front_entity_group_count"]]

        trend_front_bonus = np.zeros(fronts.shape[0], dtype=np.float32)
        if flags[TREND_INDEX["front_number_short_lift"]]:
            trend_front_bonus += CTX["front_number_trend_bonus"][issue_index][fronts - 1].sum(axis=1)
        if flags[TREND_INDEX["front_tail_digit_short_lift"]]:
            trend_front_bonus += CTX["front_tail_digit_trend_bonus"][issue_index][front_tail_digits].sum(axis=1)
        if flags[TREND_INDEX["front_segment_pattern_short_lift"]]:
            trend_front_bonus += CTX["front_segment_pattern_trend_bonus"][issue_index][
                trend_selector["front_segment_pattern_codes"]
            ]
        if flags[TREND_INDEX["front_internal_pair_short_lift"]]:
            trend_front_bonus += CTX["front_internal_pair_trend_bonus"][issue_index][
                trend_selector["front_internal_pair_indices"]
            ].sum(axis=1)

        pair_scores = np.maximum(CTX["pair_raw"][issue_index], 0.0)
        pair_log_scores = np.full(len(PAIR_ARRAY), -np.inf, dtype=np.float32)
        positive = pair_scores > 0.0
        pair_log_scores[positive] = np.log(pair_scores[positive]).astype(np.float32)

        trend_pair_bonus = np.zeros(len(PAIR_ARRAY), dtype=np.float32)
        if flags[TREND_INDEX["back_number_short_lift"]]:
            trend_pair_bonus += CTX["back_number_trend_bonus"][issue_index][PAIR_ARRAY[:, 0] - 1]
            trend_pair_bonus += CTX["back_number_trend_bonus"][issue_index][PAIR_ARRAY[:, 1] - 1]
        if flags[TREND_INDEX["back_pair_short_lift"]]:
            trend_pair_bonus += CTX["back_pair_trend_bonus"][issue_index]

        base_combined_bonus = np.zeros((fronts.shape[0], len(PAIR_ARRAY)), dtype=np.float32)
        if base_tail_flags["combined_tail_group_count"]:
            base_combined_bonus += CTX["base_tail_combined_group_bonus"][issue_index][selector["tail_combined_group_table"]]
        if base_tail_flags["cross_zone_bridge"]:
            base_combined_bonus += CTX["base_tail_bridge_bonus"][issue_index][selector["tail_bridge_table"]]

        entity_combined_bonus = np.zeros_like(base_combined_bonus)
        if base_entity_flags["combined_entity_run_len"]:
            entity_combined_bonus += CTX["combined_entity_len_bonus"][issue_index][selector["combined_entity_len_table"]]
        if base_entity_flags["combined_entity_group_count"]:
            entity_combined_bonus += CTX["combined_entity_group_bonus"][issue_index][selector["combined_entity_group_count_table"]]
        if base_entity_flags["cross_zone_entity_bridge"]:
            entity_combined_bonus += CTX["entity_bridge_bonus"][issue_index][selector["combined_entity_bridge_table"]]

        trend_combined_bonus = np.broadcast_to(
            trend_pair_bonus[None, :],
            (fronts.shape[0], len(PAIR_ARRAY)),
        ).copy()
        if flags[TREND_INDEX["combined_tail_group_short_lift"]]:
            trend_combined_bonus += CTX["combined_tail_group_trend_bonus"][issue_index][selector["tail_combined_group_table"]]
        if flags[TREND_INDEX["combined_entity_group_short_lift"]]:
            trend_combined_bonus += CTX["combined_entity_group_trend_bonus"][issue_index][
                selector["combined_entity_group_count_table"]
            ]
        if flags[TREND_INDEX["cross_zone_entity_bridge_short_lift"]]:
            trend_combined_bonus += CTX["cross_zone_entity_bridge_trend_bonus"][issue_index][
                selector["combined_entity_bridge_table"]
            ]

        total_scores = (
            front_log_scores[:, None]
            + base_front_bonus[:, None]
            + entity_front_bonus[:, None]
            + trend_front_bonus[:, None]
            + base_combined_bonus
            + entity_combined_bonus
            + trend_combined_bonus
            + float(back_weight) * pair_log_scores[None, :]
        ).astype(np.float32)
        if gate_flag:
            total_scores = np.where(selector["combined_entity_has_run_table"], total_scores, -np.inf)

        flat_index = int(np.argmax(total_scores))
        front_index = int(flat_index // len(PAIR_ARRAY))
        pair_index = int(flat_index % len(PAIR_ARRAY))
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
            best_issue_payload = {
                "issue_id": str(CTX["issue_ids"][issue_index]),
                "draw_date": str(CTX["draw_date_strs"][issue_index]),
                "ticket_profit": round(ticket_profit, 6),
                "ticket_revenue": round(ticket_revenue, 6),
            }
        if include_rows:
            rows.append(
                {
                    "issue_id": str(CTX["issue_ids"][issue_index]),
                    "draw_date": str(CTX["draw_date_strs"][issue_index]),
                    "ticket_front": list(chosen_front),
                    "ticket_back": list(chosen_pair),
                    "truth_front": list(truth_front),
                    "truth_back": list(truth_back),
                    "front_hits": front_hits,
                    "back_hits": back_hits,
                    "atomic": f"{front_hits}+{back_hits}",
                    "prize_level": prize_level,
                    "ticket_revenue": round(ticket_revenue, 6),
                    "ticket_profit": round(ticket_profit, 6),
                    "selection_mode": "window_combo_trend_feature_ablation_exact",
                    "ticket_selection_meta": {
                        "front_rank": int(selector["ranks"][front_index]),
                        "back_rank": int(pair_index + 1),
                    },
                }
            )

    summary = summarize_result(
        case,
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
    )
    return summary, rows if include_rows else None


def evaluate_case_cuda(case: dict[str, object], include_rows: bool) -> tuple[dict[str, object], list[dict[str, object]] | None]:
    gpu = CTX["gpu"]
    cp = gpu["cp"]
    selector = CTX["entity_selector"]
    back_weight = float(CTX["back_weight"])
    issue_count = int(CTX["truth_fronts"].shape[0])
    base_tail_flags = dict(CTX["base_tail_flags"])
    base_entity_flags = dict(CTX["base_entity_flags"])
    fronts_cpu = selector["fronts"]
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
    flags = trend_flags(int(case["feature_mask"]))
    gate_flag = bool(base_entity_flags["gate_combined_entity_run"])
    front_count = int(fronts_cpu.shape[0])
    pair_count = int(PAIR_ARRAY.shape[0])

    for issue_index in range(issue_count):
        number_scores = cp.maximum(gpu["front_raw"][issue_index], np.float32(EPS))
        front_log_scores = cp.log(number_scores[gpu["fronts_minus1"]]).sum(axis=1).astype(cp.float32)

        front_component = front_log_scores
        if base_tail_flags["front_tail_len"]:
            front_component = front_component + gpu["base_tail_front_len_bonus"][issue_index][gpu["front_tail_len_by_front"]]
        if base_tail_flags["front_tail_mask"]:
            front_component = front_component + gpu["base_tail_front_mask_bonus"][issue_index][gpu["tail_masks"]]
        if base_entity_flags["front_entity_run_len"]:
            front_component = front_component + gpu["front_entity_len_bonus"][issue_index][gpu["front_entity_len"]]
        if base_entity_flags["front_entity_run_pattern"]:
            front_component = front_component + gpu["front_entity_pattern_bonus"][issue_index][gpu["front_entity_pattern_id"]]
        if base_entity_flags["front_entity_group_count"]:
            front_component = front_component + gpu["front_entity_group_bonus"][issue_index][gpu["front_entity_group_count"]]
        if flags[TREND_INDEX["front_number_short_lift"]]:
            front_component = front_component + gpu["front_number_trend_bonus"][issue_index][gpu["fronts_minus1"]].sum(axis=1)
        if flags[TREND_INDEX["front_tail_digit_short_lift"]]:
            front_component = front_component + gpu["front_tail_digit_trend_bonus"][issue_index][gpu["front_tail_digits"]].sum(axis=1)
        if flags[TREND_INDEX["front_segment_pattern_short_lift"]]:
            front_component = front_component + gpu["front_segment_pattern_trend_bonus"][issue_index][
                gpu["front_segment_pattern_codes"]
            ]
        if flags[TREND_INDEX["front_internal_pair_short_lift"]]:
            front_component = front_component + gpu["front_internal_pair_trend_bonus"][issue_index][
                gpu["front_internal_pair_indices"]
            ].sum(axis=1)

        pair_scores = cp.maximum(gpu["pair_raw"][issue_index], 0.0)
        positive = pair_scores > 0.0
        safe_pair_scores = cp.where(positive, pair_scores, 1.0)
        pair_log_scores = cp.where(positive, cp.log(safe_pair_scores), -cp.inf).astype(cp.float32)
        pair_component = float(back_weight) * pair_log_scores
        if flags[TREND_INDEX["back_number_short_lift"]]:
            pair_component = pair_component + gpu["back_number_trend_bonus"][issue_index][gpu["pair_array_minus1"][:, 0]]
            pair_component = pair_component + gpu["back_number_trend_bonus"][issue_index][gpu["pair_array_minus1"][:, 1]]
        if flags[TREND_INDEX["back_pair_short_lift"]]:
            pair_component = pair_component + gpu["back_pair_trend_bonus"][issue_index]

        total_scores = (front_component[:, None] + pair_component[None, :]).astype(cp.float32)
        if base_tail_flags["combined_tail_group_count"]:
            total_scores = total_scores + gpu["base_tail_combined_group_bonus"][issue_index][gpu["tail_combined_group_table"]]
        if base_tail_flags["cross_zone_bridge"]:
            total_scores = total_scores + gpu["base_tail_bridge_bonus"][issue_index][gpu["tail_bridge_table"]]
        if base_entity_flags["combined_entity_run_len"]:
            total_scores = total_scores + gpu["combined_entity_len_bonus"][issue_index][gpu["combined_entity_len_table"]]
        if base_entity_flags["combined_entity_group_count"]:
            total_scores = total_scores + gpu["combined_entity_group_bonus"][issue_index][
                gpu["combined_entity_group_count_table"]
            ]
        if base_entity_flags["cross_zone_entity_bridge"]:
            total_scores = total_scores + gpu["entity_bridge_bonus"][issue_index][gpu["combined_entity_bridge_table"]]
        if flags[TREND_INDEX["combined_tail_group_short_lift"]]:
            total_scores = total_scores + gpu["combined_tail_group_trend_bonus"][issue_index][gpu["tail_combined_group_table"]]
        if flags[TREND_INDEX["combined_entity_group_short_lift"]]:
            total_scores = total_scores + gpu["combined_entity_group_trend_bonus"][issue_index][
                gpu["combined_entity_group_count_table"]
            ]
        if flags[TREND_INDEX["cross_zone_entity_bridge_short_lift"]]:
            total_scores = total_scores + gpu["cross_zone_entity_bridge_trend_bonus"][issue_index][
                gpu["combined_entity_bridge_table"]
            ]
        if gate_flag:
            total_scores = cp.where(gpu["combined_entity_has_run_table"], total_scores, -cp.inf)

        flat_index = int(cp.argmax(total_scores).get())
        front_index = int(flat_index // pair_count)
        pair_index = int(flat_index % pair_count)
        chosen_front = tuple(int(value) for value in fronts_cpu[front_index].tolist())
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
            best_issue_payload = {
                "issue_id": str(CTX["issue_ids"][issue_index]),
                "draw_date": str(CTX["draw_date_strs"][issue_index]),
                "ticket_profit": round(ticket_profit, 6),
                "ticket_revenue": round(ticket_revenue, 6),
            }
        if include_rows:
            rows.append(
                {
                    "issue_id": str(CTX["issue_ids"][issue_index]),
                    "draw_date": str(CTX["draw_date_strs"][issue_index]),
                    "ticket_front": list(chosen_front),
                    "ticket_back": list(chosen_pair),
                    "truth_front": list(truth_front),
                    "truth_back": list(truth_back),
                    "front_hits": front_hits,
                    "back_hits": back_hits,
                    "atomic": f"{front_hits}+{back_hits}",
                    "prize_level": prize_level,
                    "ticket_revenue": round(ticket_revenue, 6),
                    "ticket_profit": round(ticket_profit, 6),
                    "selection_mode": "window_combo_trend_feature_ablation_exact_cuda",
                    "ticket_selection_meta": {
                        "front_rank": int(selector["ranks"][front_index]),
                        "back_rank": int(pair_index + 1),
                    },
                }
            )

    cp.cuda.Stream.null.synchronize()
    summary = summarize_result(
        case,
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
    )
    return summary, rows if include_rows else None


def eval_chunk(task: dict[str, object]) -> list[dict[str, object]]:
    evaluator = evaluate_case_cuda if CTX.get("device") == "cuda" else evaluate_case
    return [evaluator(case, include_rows=False)[0] for case in task["cases"]]


def run_period(
    *,
    entity_cache_path: Path,
    entity_selector_path: Path,
    trend_cache_path: Path,
    trend_selector_path: Path,
    base_tail_feature_keys: list[str],
    base_entity_feature_keys: list[str],
    base_mode: str,
    feature_masks: list[int] | None,
    device: str,
    back_weight: float,
    workers: int,
    chunk_size: int,
) -> dict[str, object]:
    cases = build_trend_cases(base_mode, feature_masks=feature_masks)
    case_lookup = {str(case["combo_id"]): case for case in cases}
    tasks = [
        {"cases": cases[start : start + max(1, int(chunk_size))]}
        for start in range(0, len(cases), max(1, int(chunk_size)))
    ]
    ranked_results: list[dict[str, object]] = []
    if str(device) == "cuda":
        init_worker(
            str(entity_cache_path),
            str(entity_selector_path),
            str(trend_cache_path),
            str(trend_selector_path),
            float(back_weight),
            list(base_tail_feature_keys),
            list(base_entity_feature_keys),
            "cuda",
        )
        for task in tasks:
            ranked_results.extend(eval_chunk(task))
    else:
        with ProcessPoolExecutor(
            max_workers=max(1, int(workers)),
            initializer=init_worker,
            initargs=(
                str(entity_cache_path),
                str(entity_selector_path),
                str(trend_cache_path),
                str(trend_selector_path),
                float(back_weight),
                list(base_tail_feature_keys),
                list(base_entity_feature_keys),
                "cpu",
            ),
        ) as executor:
            future_map = {executor.submit(eval_chunk, task): task for task in tasks}
            for future in as_completed(future_map):
                ranked_results.extend(future.result())
    ranked_results = sorted(ranked_results, key=combo_rank_key, reverse=True)
    best_case = case_lookup[str(ranked_results[0]["combo_id"])]
    init_worker(
        str(entity_cache_path),
        str(entity_selector_path),
        str(trend_cache_path),
        str(trend_selector_path),
        float(back_weight),
        list(base_tail_feature_keys),
        list(base_entity_feature_keys),
        str(device),
    )
    best_summary, best_rows = (evaluate_case_cuda if str(device) == "cuda" else evaluate_case)(
        best_case,
        include_rows=True,
    )
    return {
        "result_count": len(ranked_results),
        "ranked_results": ranked_results,
        "best": best_summary,
        "best_rows": best_rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Exact trend feature ablation derived only from the fixed 7-window system")
    parser.add_argument("--source-file", default=None)
    parser.add_argument("--selection-start", default="2023-01-01")
    parser.add_argument("--selection-end", default="2025-12-31")
    parser.add_argument("--validation-start", default="2026-01-01")
    parser.add_argument("--validation-end", default="2026-12-31")
    parser.add_argument("--base-mode", choices=sorted(BASE_MODES), default="independent")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument(
        "--feature-masks",
        default=None,
        help="Comma-separated masks for smoke tests only. Omit for the full exact 512-case run.",
    )
    parser.add_argument("--workers", type=int, default=6)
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
    base_tail_feature_keys, base_entity_feature_keys = BASE_MODES[str(args.base_mode)]
    feature_masks = (
        [int(value.strip()) for value in str(args.feature_masks).split(",") if value.strip()]
        if args.feature_masks is not None
        else None
    )
    actual_device = resolve_device(str(args.device))

    cache_root = paths.processed_dir / "window_combo_trend_feature_ablation_exact"
    cache_root.mkdir(parents=True, exist_ok=True)
    entity_selector_path = cache_root / "static_selector_entity_v1.npz"
    entity_selector = build_static_selector(entity_selector_path)
    trend_selector_path = cache_root / "static_selector_trend_v1.npz"
    trend_selector = build_trend_selector(entity_selector_path=entity_selector_path, cache_path=trend_selector_path)

    selection_entity_cache = cache_root / (
        f"selection_entity_{args.base_mode}_"
        + entity_cache_digest(
            source_hash,
            str(draws[-1].issue_id),
            str(args.selection_start),
            str(args.selection_end),
            BASE_WINDOWS,
            list(base_tail_feature_keys),
            pair_cfg,
            front_cfg,
        )
        + ".npz"
    )
    build_entity_cache(
        draws=draws,
        draw_dates=draw_dates,
        selector=entity_selector,
        base_windows=BASE_WINDOWS,
        pair_cfg=pair_cfg,
        front_cfg=front_cfg,
        period_start=iso_date(args.selection_start),
        period_end=iso_date(args.selection_end),
        cache_path=selection_entity_cache,
    )
    validation_entity_cache = cache_root / (
        f"validation_entity_{args.base_mode}_"
        + entity_cache_digest(
            source_hash,
            str(draws[-1].issue_id),
            str(args.validation_start),
            str(args.validation_end),
            BASE_WINDOWS,
            list(base_tail_feature_keys),
            pair_cfg,
            front_cfg,
        )
        + ".npz"
    )
    build_entity_cache(
        draws=draws,
        draw_dates=draw_dates,
        selector=entity_selector,
        base_windows=BASE_WINDOWS,
        pair_cfg=pair_cfg,
        front_cfg=front_cfg,
        period_start=iso_date(args.validation_start),
        period_end=iso_date(args.validation_end),
        cache_path=validation_entity_cache,
    )

    selection_trend_cache = cache_root / (
        "selection_trend_"
        + trend_cache_digest(
            source_hash,
            str(draws[-1].issue_id),
            str(args.selection_start),
            str(args.selection_end),
            BASE_WINDOWS,
        )
        + ".npz"
    )
    build_trend_cache(
        draws=draws,
        draw_dates=draw_dates,
        entity_selector=entity_selector,
        base_windows=BASE_WINDOWS,
        period_start=iso_date(args.selection_start),
        period_end=iso_date(args.selection_end),
        cache_path=selection_trend_cache,
    )
    validation_trend_cache = cache_root / (
        "validation_trend_"
        + trend_cache_digest(
            source_hash,
            str(draws[-1].issue_id),
            str(args.validation_start),
            str(args.validation_end),
            BASE_WINDOWS,
        )
        + ".npz"
    )
    build_trend_cache(
        draws=draws,
        draw_dates=draw_dates,
        entity_selector=entity_selector,
        base_windows=BASE_WINDOWS,
        period_start=iso_date(args.validation_start),
        period_end=iso_date(args.validation_end),
        cache_path=validation_trend_cache,
    )

    start_selection = time.perf_counter()
    selection = run_period(
        entity_cache_path=selection_entity_cache,
        entity_selector_path=entity_selector_path,
        trend_cache_path=selection_trend_cache,
        trend_selector_path=trend_selector_path,
        base_tail_feature_keys=list(base_tail_feature_keys),
        base_entity_feature_keys=list(base_entity_feature_keys),
        base_mode=str(args.base_mode),
        feature_masks=feature_masks,
        device=actual_device,
        back_weight=float(args.back_weight),
        workers=int(args.workers),
        chunk_size=int(args.chunk_size),
    )
    selection_runtime = round(time.perf_counter() - start_selection, 3)
    selection["period_start"] = str(args.selection_start)
    selection["period_end"] = str(args.selection_end)

    start_validation = time.perf_counter()
    validation = run_period(
        entity_cache_path=validation_entity_cache,
        entity_selector_path=entity_selector_path,
        trend_cache_path=validation_trend_cache,
        trend_selector_path=trend_selector_path,
        base_tail_feature_keys=list(base_tail_feature_keys),
        base_entity_feature_keys=list(base_entity_feature_keys),
        base_mode=str(args.base_mode),
        feature_masks=feature_masks,
        device=actual_device,
        back_weight=float(args.back_weight),
        workers=int(args.workers),
        chunk_size=int(args.chunk_size),
    )
    validation_runtime = round(time.perf_counter() - start_validation, 3)
    validation["period_start"] = str(args.validation_start)
    validation["period_end"] = str(args.validation_end)
    selected_pair_validation = next(
        item for item in validation["ranked_results"] if str(item["combo_id"]) == str(selection["best"]["combo_id"])
    )

    payload = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "source_file": str(source_file),
        "source_hash": source_hash,
        "source_issue_count": len(draws),
        "source_latest_issue": str(draws[-1].issue_id),
        "source_latest_draw_date": str(draws[-1].draw_date),
        "base_mode": str(args.base_mode),
        "device": actual_device,
        "base_window_keys": list(BASE_WINDOWS),
        "base_window_combo_name": "+".join(BASE_WINDOWS),
        "short_window": SHORT_WINDOW,
        "long_windows": list(LONG_WINDOWS),
        "base_tail_feature_keys": list(base_tail_feature_keys),
        "base_entity_feature_keys": list(base_entity_feature_keys),
        "candidate_trend_feature_count": len(TREND_FEATURES),
        "candidate_trend_case_count": len(build_trend_cases(str(args.base_mode), feature_masks=feature_masks)),
        "feature_masks_override": feature_masks,
        "selection_runtime_sec": selection_runtime,
        "validation_runtime_sec": validation_runtime,
        "ranking_rule": {
            "high_grade_threshold": "4+1",
            "priority_order": list(HIGH),
        },
        "trend_features": [dict(item) for item in TREND_FEATURES],
        "selection": selection,
        "validation": validation,
        "selected_pair_validation": selected_pair_validation,
    }

    reports_dir = paths.reports_dir / "window_combo_trend_feature_ablation_exact" / str(args.base_mode)
    reports_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = reports_dir / f"window_combo_trend_feature_ablation_exact_{args.base_mode}_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    json_path = run_dir / "window_combo_trend_feature_ablation_exact.json"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    (reports_dir / "window_combo_trend_feature_ablation_exact_latest.json").write_text(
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

    print(
        json.dumps(
            {
                "base_mode": str(args.base_mode),
                "device": actual_device,
                "selection_best": selection["best"],
                "selected_pair_validation": selected_pair_validation,
                "validation_best": validation["best"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
