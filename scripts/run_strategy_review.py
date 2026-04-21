from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import random
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.dlt_back.clean import attach_rule_versions, normalize_back_draw_rows
from src.dlt_back.io import file_sha256, load_clean_rows, resolve_source_file
from src.utils import AppConfig, PathManager, setup_logging
from scripts.run_window_combo_entity_feature_ablation_exact import (
    WINDOW_VALUES,
    build_cache as build_entity_cache,
    build_static_selector as build_entity_selector,
    cache_digest as entity_cache_digest,
    numbers_to_mask_batch,
)
from scripts.run_window_combo_feature_top3_exact import (
    EPS,
    HIGH,
    PAIR_ARRAY,
    centered_log_bonus,
    hist_draws,
    iso_date,
)
from scripts.run_window_combo_repeat_feature_ablation_exact import load_entity_base_selection


DEFAULT_BASE_REPORT = (
    ROOT_DIR
    / "data"
    / "reports"
    / "window_combo_entity_feature_exact"
    / "window_combo_entity_feature_exact_latest.json"
)

STRATEGY_VARIANTS: tuple[dict[str, Any], ...] = (
    {
        "candidate_id": "baseline_window",
        "label": "窗口基线",
        "tail": False,
        "entity": False,
        "repeat_front": (),
        "repeat_back": (),
        "clean_front": (),
        "back_singleton": (),
    },
    {
        "candidate_id": "tail_structure_first",
        "label": "尾数结构优先",
        "tail": True,
        "entity": False,
        "repeat_front": (),
        "repeat_back": (),
        "clean_front": (),
        "back_singleton": (),
    },
    {
        "candidate_id": "entity_structure_first",
        "label": "真实连号结构优先",
        "tail": True,
        "entity": True,
        "repeat_front": (),
        "repeat_back": (),
        "clean_front": (),
        "back_singleton": (),
    },
    {
        "candidate_id": "repeat_safe",
        "label": "重号安全",
        "tail": True,
        "entity": True,
        "repeat_front": ("prev2", "prev4"),
        "repeat_back": ("prev2",),
        "clean_front": (),
        "back_singleton": (),
    },
    {
        "candidate_id": "clean_release_adjusted",
        "label": "干净释放调整",
        "tail": True,
        "entity": True,
        "repeat_front": (),
        "repeat_back": (),
        "clean_front": ("prev1", "prev4", "prev10"),
        "back_singleton": (),
    },
    {
        "candidate_id": "back_singleton_adjusted",
        "label": "后区单点调整",
        "tail": True,
        "entity": True,
        "repeat_front": (),
        "repeat_back": (),
        "clean_front": (),
        "back_singleton": ("mean",),
    },
    {
        "candidate_id": "risk_balanced",
        "label": "风险平衡",
        "tail": True,
        "entity": True,
        "repeat_front": ("prev2",),
        "repeat_back": (),
        "clean_front": ("prev4",),
        "back_singleton": ("mean",),
    },
)

STRATEGY_CANDIDATE_IDS: tuple[str, ...] = tuple(str(item["candidate_id"]) for item in STRATEGY_VARIANTS)
STRATEGY_LABEL_BY_ID: dict[str, str] = {str(item["candidate_id"]): str(item["label"]) for item in STRATEGY_VARIANTS}
DEFAULT_SELECTOR_REFERENCE_CANDIDATE_ID = "entity_structure_first"
SELECTOR_NON_DEFAULT_CANDIDATES: tuple[str, ...] = tuple(
    candidate_id for candidate_id in STRATEGY_CANDIDATE_IDS if candidate_id != DEFAULT_SELECTOR_REFERENCE_CANDIDATE_ID
)
SELECTOR_BASELINE_VERSION = "selector_baseline_v1"
SELECTOR_BASELINE_FILE = "selector_baseline_v1.json"
SELECTOR_BASELINE_MD_FILE = "selector_baseline_v1.md"
FIXED_SHARE_WEIGHT_TRACE_FILE = "selector_weight_trace.jsonl"
FIXED_SHARE_WEIGHT_SUMMARY_FILE = "selector_weight_summary.md"
FIXED_SHARE_COMPARE_JSON_FILE = "selector_validation_compare.json"
FIXED_SHARE_COMPARE_MD_FILE = "selector_validation_compare.md"
SELECTOR_REVIEW_RISK_JSON_FILE = "selector_review_risk.json"
SELECTOR_REVIEW_RISK_MD_FILE = "selector_review_risk.md"
FOCUS_VALIDATION_ISSUES: tuple[str, ...] = ("26027", "26029")

SELECTOR_ATOM_LABELS: dict[str, str] = {
    "rep_le1": "front_repeat<=1",
    "rep_le2": "front_repeat<=2",
    "rep_ge3": "front_repeat>=3",
    "clean_ge2": "front_clean>=2",
    "clean_ge3": "front_clean>=3",
    "clean_le1": "front_clean<=1",
    "sing_pos": "back_singleton>0",
    "sing_ge02": "back_singleton>=0.2",
    "tailgrp_le2": "tail_groups<=2",
    "tailgrp_eq3": "tail_groups==3",
    "tailgrp_ge4": "tail_groups>=4",
    "entrun_ge3": "entity_run>=3",
    "entrun_ge4": "entity_run>=4",
    "entgrp_le4": "entity_groups<=4",
    "entgrp_ge6": "entity_groups>=6",
    "entbridge0": "entity_bridge==0",
    "drep_le-1": "delta_repeat<=-1",
    "drep_le-2": "delta_repeat<=-2",
    "drep_ge1": "delta_repeat>=1",
    "dclean_ge1": "delta_clean>=1",
    "dclean_ge2": "delta_clean>=2",
    "dclean_le-1": "delta_clean<=-1",
    "dclean_le-2": "delta_clean<=-2",
    "dsing_ge01": "delta_back_singleton>=0.1",
    "dtailgrp_le-1": "delta_tail_groups<=-1",
    "dtailgrp_ge1": "delta_tail_groups>=1",
    "dentrun_ge1": "delta_entity_run>=1",
    "dentgrp_le-1": "delta_entity_groups<=-1",
    "dentgrp_le-2": "delta_entity_groups<=-2",
    "dentgrp_ge1": "delta_entity_groups>=1",
    "dentbridge0": "delta_entity_bridge->0",
    "frontswap_eq1": "front_swap==1",
    "frontswap_eq2": "front_swap==2",
    "frontswap_ge3": "front_swap>=3",
    "backswap_eq0": "back_swap==0",
    "backswap_ge1": "back_swap>=1",
    "dscore_ge1": "delta_score>=1",
    "dscore_ge2": "delta_score>=2",
    "dscore_le-2": "delta_score<=-2",
    "dscore_le-6": "delta_score<=-6",
}

CLOSE_PATTERNS = {
    (5, 2),
    (5, 1),
    (5, 0),
    (4, 2),
    (4, 1),
    (4, 0),
    (3, 2),
}


def draw_zone_mask(numbers: tuple[int, ...] | list[int]) -> np.uint64:
    mask = np.uint64(0)
    for number in numbers:
        mask |= np.left_shift(np.uint64(1), np.uint64(int(number) - 1))
    return mask


def rolling_union_masks(zone_masks: np.ndarray, lookback: int) -> np.ndarray:
    output = np.zeros(zone_masks.shape[0], dtype=np.uint64)
    for index in range(zone_masks.shape[0]):
        start = max(0, index - int(lookback))
        value = np.uint64(0)
        for prev_index in range(start, index):
            value |= zone_masks[prev_index]
        output[index] = value
    return output


def mask_to_digits(mask: int) -> list[int]:
    return [digit for digit in range(10) if int(mask) & (1 << digit)]


def prize_quality(prize_level: int) -> int:
    return 100 - int(prize_level) if int(prize_level) > 0 else 0


def is_high_grade(front_hits: int, back_hits: int) -> bool:
    return (int(front_hits), int(back_hits)) in {(5, 2), (5, 1), (5, 0), (4, 2), (4, 1)}


def is_close(front_hits: int, back_hits: int) -> bool:
    return (int(front_hits), int(back_hits)) in CLOSE_PATTERNS


def priority_score(front_hits: int, back_hits: int, prize_level: int, ticket_revenue: float) -> float:
    level_bonus = 0.0 if int(prize_level) <= 0 else float(10 - int(prize_level))
    revenue_tiebreak = min(float(ticket_revenue), 1_000_000.0) / 1_000_000.0
    return round(float(front_hits) * 100.0 + float(back_hits) * 10.0 + level_bonus + revenue_tiebreak, 6)


def priority_rank_tuple(row: dict[str, Any]) -> tuple[float, ...]:
    return (
        float(row["priority_score"]),
        float(row["ticket_profit"]),
        prize_quality(int(row["prize_level"])),
        float(row["ticket_revenue"]),
        float(row["front_hits"]),
        float(row["back_hits"]),
    )


def profit_rank_tuple(row: dict[str, Any]) -> tuple[float, ...]:
    return (
        float(row["ticket_profit"]),
        float(row["ticket_revenue"]),
        prize_quality(int(row["prize_level"])),
        float(row["priority_score"]),
        float(row["front_hits"]),
        float(row["back_hits"]),
    )


def prize_rank_tuple(row: dict[str, Any]) -> tuple[float, ...]:
    return (
        prize_quality(int(row["prize_level"])),
        float(row["ticket_profit"]),
        float(row["ticket_revenue"]),
        float(row["priority_score"]),
        float(row["front_hits"]),
        float(row["back_hits"]),
    )


def better_by_priority(left: dict[str, Any], right: dict[str, Any]) -> bool:
    return priority_rank_tuple(left) > priority_rank_tuple(right)


def better_by_profit(left: dict[str, Any], right: dict[str, Any]) -> bool:
    return profit_rank_tuple(left) > profit_rank_tuple(right)


def better_by_prize(left: dict[str, Any], right: dict[str, Any]) -> bool:
    return prize_rank_tuple(left) > prize_rank_tuple(right)


def strictly_better_profit(left: dict[str, Any], right: dict[str, Any]) -> bool:
    return float(left["ticket_profit"]) > float(right["ticket_profit"])


def strictly_better_prize(left: dict[str, Any], right: dict[str, Any]) -> bool:
    return prize_quality(int(left["prize_level"])) > prize_quality(int(right["prize_level"]))


def make_issue_key(phase: str, issue_id: str) -> str:
    return f"{str(phase)}::{str(issue_id)}"


def ticket_swap_count(left_numbers: list[int] | tuple[int, ...], right_numbers: list[int] | tuple[int, ...]) -> int:
    return int(len(set(int(value) for value in left_numbers) ^ set(int(value) for value in right_numbers)) // 2)


def build_rows_by_issue(candidate_rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    by_issue: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in candidate_rows:
        by_issue[make_issue_key(str(row["phase"]), str(row["issue_id"]))].append(row)
    return by_issue


def selector_atom_values(row: dict[str, Any], entity_row: dict[str, Any]) -> dict[str, bool]:
    front_swap = ticket_swap_count(row["ticket_front"], entity_row["ticket_front"])
    back_swap = ticket_swap_count(row["ticket_back"], entity_row["ticket_back"])
    score_delta = float(row["selection_score_log"]) - float(entity_row["selection_score_log"])
    singleton_delta = float(row["back_singleton_score_summary"]["mean"]) - float(entity_row["back_singleton_score_summary"]["mean"])
    tail_group_delta = int(row["tail_structure_state"]["combined_tail_group_count"]) - int(
        entity_row["tail_structure_state"]["combined_tail_group_count"]
    )
    entity_run_delta = int(row["entity_structure_state"]["combined_entity_run_len"]) - int(
        entity_row["entity_structure_state"]["combined_entity_run_len"]
    )
    entity_group_delta = int(row["entity_structure_state"]["combined_entity_group_count"]) - int(
        entity_row["entity_structure_state"]["combined_entity_group_count"]
    )
    entity_bridge_value = int(row["entity_structure_state"]["cross_zone_entity_bridge"])
    entity_bridge_delta = entity_bridge_value - int(entity_row["entity_structure_state"]["cross_zone_entity_bridge"])
    repeat_delta = int(row["front_repeat_count"]) - int(entity_row["front_repeat_count"])
    clean_delta = int(row["front_clean_release_count"]) - int(entity_row["front_clean_release_count"])
    return {
        "rep_le1": int(row["front_repeat_count"]) <= 1,
        "rep_le2": int(row["front_repeat_count"]) <= 2,
        "rep_ge3": int(row["front_repeat_count"]) >= 3,
        "clean_ge2": int(row["front_clean_release_count"]) >= 2,
        "clean_ge3": int(row["front_clean_release_count"]) >= 3,
        "clean_le1": int(row["front_clean_release_count"]) <= 1,
        "sing_pos": float(row["back_singleton_score_summary"]["mean"]) > 0.0,
        "sing_ge02": float(row["back_singleton_score_summary"]["mean"]) >= 0.2,
        "tailgrp_le2": int(row["tail_structure_state"]["combined_tail_group_count"]) <= 2,
        "tailgrp_eq3": int(row["tail_structure_state"]["combined_tail_group_count"]) == 3,
        "tailgrp_ge4": int(row["tail_structure_state"]["combined_tail_group_count"]) >= 4,
        "entrun_ge3": int(row["entity_structure_state"]["combined_entity_run_len"]) >= 3,
        "entrun_ge4": int(row["entity_structure_state"]["combined_entity_run_len"]) >= 4,
        "entgrp_le4": int(row["entity_structure_state"]["combined_entity_group_count"]) <= 4,
        "entgrp_ge6": int(row["entity_structure_state"]["combined_entity_group_count"]) >= 6,
        "entbridge0": entity_bridge_value == 0,
        "drep_le-1": repeat_delta <= -1,
        "drep_le-2": repeat_delta <= -2,
        "drep_ge1": repeat_delta >= 1,
        "dclean_ge1": clean_delta >= 1,
        "dclean_ge2": clean_delta >= 2,
        "dclean_le-1": clean_delta <= -1,
        "dclean_le-2": clean_delta <= -2,
        "dsing_ge01": singleton_delta >= 0.1,
        "dtailgrp_le-1": tail_group_delta <= -1,
        "dtailgrp_ge1": tail_group_delta >= 1,
        "dentrun_ge1": entity_run_delta >= 1,
        "dentgrp_le-1": entity_group_delta <= -1,
        "dentgrp_le-2": entity_group_delta <= -2,
        "dentgrp_ge1": entity_group_delta >= 1,
        "dentbridge0": entity_bridge_value == 0 and entity_bridge_delta <= -1,
        "frontswap_eq1": front_swap == 1,
        "frontswap_eq2": front_swap == 2,
        "frontswap_ge3": front_swap >= 3,
        "backswap_eq0": back_swap == 0,
        "backswap_ge1": back_swap >= 1,
        "dscore_ge1": score_delta >= 1.0,
        "dscore_ge2": score_delta >= 2.0,
        "dscore_le-2": score_delta <= -2.0,
        "dscore_le-6": score_delta <= -6.0,
    }


def selector_rule_description(atom_ids: tuple[str, ...]) -> str:
    return " and ".join(SELECTOR_ATOM_LABELS[atom_id] for atom_id in atom_ids)


def candidate_action_tags(candidate_row: dict[str, Any], chosen_row: dict[str, Any]) -> list[str]:
    candidate_id = str(candidate_row["candidate_id"])
    tags: list[str] = []
    if candidate_id == "baseline_window":
        tags.append("baseline_helped" if better_by_priority(candidate_row, chosen_row) else "baseline_hurt")
    elif candidate_id == "tail_structure_first":
        tags.append("tail_helped" if better_by_priority(candidate_row, chosen_row) else "tail_hurt")
    elif candidate_id == "clean_release_adjusted":
        tags.append("clean_release_helped" if better_by_priority(candidate_row, chosen_row) else "clean_release_hurt")
    elif candidate_id == "repeat_safe":
        tags.append("repeat_safe_helped" if better_by_priority(candidate_row, chosen_row) else "repeat_safe_hurt")
    elif candidate_id == "back_singleton_adjusted":
        tags.append("back_singleton_helped" if better_by_priority(candidate_row, chosen_row) else "back_singleton_hurt")
    elif candidate_id == "risk_balanced":
        tags.append("risk_balanced_helped" if better_by_priority(candidate_row, chosen_row) else "risk_balanced_hurt")
    return tags


def selector_track_metric_tuple(track_summary: dict[str, Any]) -> tuple[float, ...]:
    right_tail = dict(track_summary["right_tail_metrics"])
    return (
        float(track_summary["high_grade_hit_count"]),
        float(track_summary["close_count"]),
        float(track_summary["avg_priority_score"]),
        float(right_tail["profit_without_top3_issues"]),
        float(track_summary["total_profit"]),
        float(right_tail["profit_without_best_issue"]),
    )


def aux_cache_digest(
    *,
    source_hash: str,
    latest_issue: str,
    period_start: str,
    period_end: str,
    base_windows: list[str],
) -> str:
    payload = {
        "version": "strategy_review_aux_v2",
        "source_hash": source_hash,
        "latest_issue": latest_issue,
        "period_start": period_start,
        "period_end": period_end,
        "base_windows": base_windows,
        "features": ["clean_release", "repeat_safe", "back_singleton"],
    }
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def build_actual_arrays(draws) -> dict[str, np.ndarray]:
    front_masks = np.array([draw_zone_mask(draw.front_numbers) for draw in draws], dtype=np.uint64)
    back_masks = np.array([draw_zone_mask(draw.back_numbers) for draw in draws], dtype=np.uint64)
    front_prev1 = rolling_union_masks(front_masks, 1)
    front_prev2 = rolling_union_masks(front_masks, 2)
    front_prev4 = rolling_union_masks(front_masks, 4)
    front_prev10 = rolling_union_masks(front_masks, 10)
    back_prev2 = rolling_union_masks(back_masks, 2)

    front_clean_prev1 = (5 - np.bitwise_count(front_masks & front_prev1).astype(np.int16)).astype(np.int8)
    front_clean_prev4 = (5 - np.bitwise_count(front_masks & front_prev4).astype(np.int16)).astype(np.int8)
    front_clean_prev10 = (5 - np.bitwise_count(front_masks & front_prev10).astype(np.int16)).astype(np.int8)
    front_repeat_prev2 = np.bitwise_count(front_masks & front_prev2).astype(np.int8)
    front_repeat_prev4 = np.bitwise_count(front_masks & front_prev4).astype(np.int8)
    back_repeat_prev2 = np.bitwise_count(back_masks & back_prev2).astype(np.int8)

    return {
        "front_masks": front_masks,
        "back_masks": back_masks,
        "front_prev1": front_prev1,
        "front_prev2": front_prev2,
        "front_prev4": front_prev4,
        "front_prev10": front_prev10,
        "back_prev2": back_prev2,
        "front_clean_prev1": front_clean_prev1,
        "front_clean_prev4": front_clean_prev4,
        "front_clean_prev10": front_clean_prev10,
        "front_repeat_prev2": front_repeat_prev2,
        "front_repeat_prev4": front_repeat_prev4,
        "back_repeat_prev2": back_repeat_prev2,
    }


def build_review_aux_cache(
    *,
    draws,
    draw_dates,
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
    actual = build_actual_arrays(draws)
    window_weights = np.full(len(base_windows), 1.0 / max(1, len(base_windows)), dtype=np.float32)

    front_prev1_mask = np.zeros(issue_count, dtype=np.uint64)
    front_prev2_mask = np.zeros(issue_count, dtype=np.uint64)
    front_prev4_mask = np.zeros(issue_count, dtype=np.uint64)
    front_prev10_mask = np.zeros(issue_count, dtype=np.uint64)
    back_prev2_mask = np.zeros(issue_count, dtype=np.uint64)

    front_clean_prev1_bonus = np.zeros((issue_count, 6), dtype=np.float32)
    front_clean_prev4_bonus = np.zeros((issue_count, 6), dtype=np.float32)
    front_clean_prev10_bonus = np.zeros((issue_count, 6), dtype=np.float32)
    front_repeat_prev2_bonus = np.zeros((issue_count, 6), dtype=np.float32)
    front_repeat_prev4_bonus = np.zeros((issue_count, 6), dtype=np.float32)
    back_repeat_prev2_bonus = np.zeros((issue_count, 3), dtype=np.float32)
    back_singleton_bonus = np.zeros((issue_count, 12), dtype=np.float32)

    for row_index, draw_index in enumerate(issue_indices):
        front_prev1_mask[row_index] = actual["front_prev1"][draw_index]
        front_prev2_mask[row_index] = actual["front_prev2"][draw_index]
        front_prev4_mask[row_index] = actual["front_prev4"][draw_index]
        front_prev10_mask[row_index] = actual["front_prev10"][draw_index]
        back_prev2_mask[row_index] = actual["back_prev2"][draw_index]

        for scalar, window_key in zip(window_weights.tolist(), base_windows):
            hist_idx = hist_draws(draw_index, int(WINDOW_VALUES[window_key]))
            scale = float(scalar)
            front_clean_prev1_bonus[row_index] += scale * centered_log_bonus(
                np.bincount(actual["front_clean_prev1"][hist_idx], minlength=6),
                alpha=1.0,
            )
            front_clean_prev4_bonus[row_index] += scale * centered_log_bonus(
                np.bincount(actual["front_clean_prev4"][hist_idx], minlength=6),
                alpha=1.0,
            )
            front_clean_prev10_bonus[row_index] += scale * centered_log_bonus(
                np.bincount(actual["front_clean_prev10"][hist_idx], minlength=6),
                alpha=1.0,
            )
            front_repeat_prev2_bonus[row_index] += scale * centered_log_bonus(
                np.bincount(actual["front_repeat_prev2"][hist_idx], minlength=6),
                alpha=1.0,
            )
            front_repeat_prev4_bonus[row_index] += scale * centered_log_bonus(
                np.bincount(actual["front_repeat_prev4"][hist_idx], minlength=6),
                alpha=1.0,
            )
            back_repeat_prev2_bonus[row_index] += scale * centered_log_bonus(
                np.bincount(actual["back_repeat_prev2"][hist_idx], minlength=3),
                alpha=1.0,
            )
            singleton_counts = np.zeros(12, dtype=np.int32)
            for hist_draw_index in hist_idx:
                for number in draws[hist_draw_index].back_numbers:
                    singleton_counts[int(number) - 1] += 1
            back_singleton_bonus[row_index] += scale * centered_log_bonus(singleton_counts, alpha=1.0)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        issue_indices=np.array(issue_indices, dtype=np.int32),
        front_prev1_mask=front_prev1_mask,
        front_prev2_mask=front_prev2_mask,
        front_prev4_mask=front_prev4_mask,
        front_prev10_mask=front_prev10_mask,
        back_prev2_mask=back_prev2_mask,
        front_clean_prev1_bonus=front_clean_prev1_bonus,
        front_clean_prev4_bonus=front_clean_prev4_bonus,
        front_clean_prev10_bonus=front_clean_prev10_bonus,
        front_repeat_prev2_bonus=front_repeat_prev2_bonus,
        front_repeat_prev4_bonus=front_repeat_prev4_bonus,
        back_repeat_prev2_bonus=back_repeat_prev2_bonus,
        back_singleton_bonus=back_singleton_bonus,
    )
    payload = np.load(cache_path, allow_pickle=False)
    return {key: payload[key] for key in payload.files}


def base_tail_flags(feature_keys: list[str]) -> dict[str, bool]:
    return {
        "front_tail_len": "front_tail_len" in feature_keys,
        "front_tail_mask": "front_tail_mask" in feature_keys,
        "combined_tail_group_count": "combined_tail_group_count" in feature_keys,
        "cross_zone_bridge": "cross_zone_bridge" in feature_keys,
    }


def base_entity_flags(feature_keys: list[str]) -> dict[str, bool]:
    return {
        "gate_combined_entity_run": "gate_combined_entity_run" in feature_keys,
        "front_entity_run_len": "front_entity_run_len" in feature_keys,
        "combined_entity_run_len": "combined_entity_run_len" in feature_keys,
        "front_entity_run_pattern": "front_entity_run_pattern" in feature_keys,
        "front_entity_group_count": "front_entity_group_count" in feature_keys,
        "combined_entity_group_count": "combined_entity_group_count" in feature_keys,
        "cross_zone_entity_bridge": "cross_zone_entity_bridge" in feature_keys,
    }


def score_candidate(
    *,
    row_index: int,
    variant: dict[str, Any],
    entity_cache: dict[str, np.ndarray],
    entity_selector: dict[str, np.ndarray],
    aux_cache: dict[str, np.ndarray],
    front_masks: np.ndarray,
    pair_masks: np.ndarray,
    tail_flags: dict[str, bool],
    entity_flags: dict[str, bool],
    back_weight: float,
) -> dict[str, Any]:
    fronts = entity_selector["fronts"]
    tail_masks = entity_selector["tail_masks"]
    number_scores = np.maximum(entity_cache["front_raw"][row_index], EPS)
    front_log_scores = (
        np.log(number_scores[fronts[:, 0] - 1])
        + np.log(number_scores[fronts[:, 1] - 1])
        + np.log(number_scores[fronts[:, 2] - 1])
        + np.log(number_scores[fronts[:, 3] - 1])
        + np.log(number_scores[fronts[:, 4] - 1])
    ).astype(np.float32)

    front_bonus = np.zeros(fronts.shape[0], dtype=np.float32)
    if bool(variant["tail"]):
        if tail_flags["front_tail_len"]:
            front_bonus += entity_cache["base_tail_front_len_bonus"][row_index][entity_selector["front_tail_len_by_front"]]
        if tail_flags["front_tail_mask"]:
            front_bonus += entity_cache["base_tail_front_mask_bonus"][row_index][tail_masks]
    if bool(variant["entity"]):
        if entity_flags["front_entity_run_len"]:
            front_bonus += entity_cache["front_entity_len_bonus"][row_index][entity_selector["front_entity_len"]]
        if entity_flags["front_entity_run_pattern"]:
            front_bonus += entity_cache["front_entity_pattern_bonus"][row_index][entity_selector["front_entity_pattern_id"]]
        if entity_flags["front_entity_group_count"]:
            front_bonus += entity_cache["front_entity_group_bonus"][row_index][entity_selector["front_entity_group_count"]]

    for key in variant["clean_front"]:
        mask = aux_cache[f"front_{key}_mask"][row_index]
        clean_count = (5 - np.bitwise_count(front_masks & mask).astype(np.int16)).astype(np.int8)
        front_bonus += aux_cache[f"front_clean_{key}_bonus"][row_index][clean_count]

    for key in variant["repeat_front"]:
        mask = aux_cache[f"front_{key}_mask"][row_index]
        repeat_count = np.bitwise_count(front_masks & mask).astype(np.int8)
        front_bonus += aux_cache[f"front_repeat_{key}_bonus"][row_index][repeat_count]

    pair_scores = np.maximum(entity_cache["pair_raw"][row_index], 0.0)
    pair_log_scores = np.full(len(PAIR_ARRAY), -np.inf, dtype=np.float32)
    positive = pair_scores > 0.0
    pair_log_scores[positive] = np.log(pair_scores[positive]).astype(np.float32)

    pair_bonus = np.zeros(len(PAIR_ARRAY), dtype=np.float32)
    for key in variant["repeat_back"]:
        mask = aux_cache[f"back_{key}_mask"][row_index]
        repeat_count = np.bitwise_count(pair_masks & mask).astype(np.int8)
        pair_bonus += aux_cache[f"back_repeat_{key}_bonus"][row_index][repeat_count]

    singleton_bonus = aux_cache["back_singleton_bonus"][row_index]
    if "mean" in variant["back_singleton"]:
        pair_bonus += (
            singleton_bonus[PAIR_ARRAY[:, 0] - 1] + singleton_bonus[PAIR_ARRAY[:, 1] - 1]
        ).astype(np.float32) * 0.5
    if "min" in variant["back_singleton"]:
        pair_bonus += np.minimum(
            singleton_bonus[PAIR_ARRAY[:, 0] - 1],
            singleton_bonus[PAIR_ARRAY[:, 1] - 1],
        ).astype(np.float32)
    if "max" in variant["back_singleton"]:
        pair_bonus += np.maximum(
            singleton_bonus[PAIR_ARRAY[:, 0] - 1],
            singleton_bonus[PAIR_ARRAY[:, 1] - 1],
        ).astype(np.float32)

    combined_bonus = np.zeros((fronts.shape[0], len(PAIR_ARRAY)), dtype=np.float32)
    if bool(variant["tail"]):
        if tail_flags["combined_tail_group_count"]:
            combined_bonus += entity_cache["base_tail_combined_group_bonus"][row_index][
                entity_selector["tail_combined_group_table"]
            ]
        if tail_flags["cross_zone_bridge"]:
            combined_bonus += entity_cache["base_tail_bridge_bonus"][row_index][entity_selector["tail_bridge_table"]]
    if bool(variant["entity"]):
        if entity_flags["combined_entity_run_len"]:
            combined_bonus += entity_cache["combined_entity_len_bonus"][row_index][
                entity_selector["combined_entity_len_table"]
            ]
        if entity_flags["combined_entity_group_count"]:
            combined_bonus += entity_cache["combined_entity_group_bonus"][row_index][
                entity_selector["combined_entity_group_count_table"]
            ]
        if entity_flags["cross_zone_entity_bridge"]:
            combined_bonus += entity_cache["entity_bridge_bonus"][row_index][
                entity_selector["combined_entity_bridge_table"]
            ]

    total_scores = (
        front_log_scores[:, None]
        + front_bonus[:, None]
        + combined_bonus
        + pair_bonus[None, :]
        + float(back_weight) * pair_log_scores[None, :]
    ).astype(np.float32)
    if bool(variant["entity"]) and entity_flags["gate_combined_entity_run"]:
        total_scores = np.where(entity_selector["combined_entity_has_run_table"], total_scores, -np.inf)

    flat_index = int(np.argmax(total_scores))
    pair_count = len(PAIR_ARRAY)
    front_index = int(flat_index // pair_count)
    pair_index = int(flat_index % pair_count)
    chosen_front = tuple(int(value) for value in fronts[front_index].tolist())
    chosen_back = tuple(int(value) for value in PAIR_ARRAY[pair_index].tolist())
    return {
        "ticket_front": chosen_front,
        "ticket_back": chosen_back,
        "front_index": front_index,
        "pair_index": pair_index,
        "selection_score_log": round(float(total_scores[front_index, pair_index]), 6),
    }


def build_candidate_diagnostics(
    *,
    row_index: int,
    front_index: int,
    pair_index: int,
    entity_selector: dict[str, np.ndarray],
    aux_cache: dict[str, np.ndarray],
    front_masks: np.ndarray,
    pair_masks: np.ndarray,
) -> dict[str, Any]:
    front_mask = np.uint64(front_masks[front_index])
    pair_mask = np.uint64(pair_masks[pair_index])
    chosen_back = [int(value) for value in PAIR_ARRAY[pair_index].tolist()]
    singleton_values = [float(aux_cache["back_singleton_bonus"][row_index][number - 1]) for number in chosen_back]

    front_repeat_prev2_count = int(np.bitwise_count(front_mask & aux_cache["front_prev2_mask"][row_index]))
    front_repeat_prev4_count = int(np.bitwise_count(front_mask & aux_cache["front_prev4_mask"][row_index]))
    front_clean_prev1_count = int(5 - np.bitwise_count(front_mask & aux_cache["front_prev1_mask"][row_index]))
    front_clean_prev4_count = int(5 - np.bitwise_count(front_mask & aux_cache["front_prev4_mask"][row_index]))
    front_clean_prev10_count = int(5 - np.bitwise_count(front_mask & aux_cache["front_prev10_mask"][row_index]))
    back_repeat_prev2_count = int(np.bitwise_count(pair_mask & aux_cache["back_prev2_mask"][row_index]))

    tail_mask_value = int(entity_selector["tail_masks"][front_index])
    tail_state = {
        "front_tail_len": int(entity_selector["front_tail_len_by_front"][front_index]),
        "front_tail_mask": tail_mask_value,
        "front_tail_digits": mask_to_digits(tail_mask_value),
        "combined_tail_group_count": int(entity_selector["tail_combined_group_table"][front_index, pair_index]),
        "cross_zone_bridge": int(entity_selector["tail_bridge_table"][front_index, pair_index]),
    }

    pattern_id = int(entity_selector["front_entity_pattern_id"][front_index])
    entity_state = {
        "front_entity_run_len": int(entity_selector["front_entity_len"][front_index]),
        "front_entity_group_count": int(entity_selector["front_entity_group_count"][front_index]),
        "front_entity_pattern_id": pattern_id,
        "front_entity_pattern_code": int(entity_selector["front_entity_pattern_codes"][pattern_id]),
        "combined_entity_run_len": int(entity_selector["combined_entity_len_table"][front_index, pair_index]),
        "combined_entity_group_count": int(entity_selector["combined_entity_group_count_table"][front_index, pair_index]),
        "cross_zone_entity_bridge": int(entity_selector["combined_entity_bridge_table"][front_index, pair_index]),
        "gate_combined_entity_run_pass": bool(entity_selector["combined_entity_has_run_table"][front_index, pair_index]),
    }

    return {
        "front_repeat_count": front_repeat_prev2_count,
        "front_repeat_prev2_count": front_repeat_prev2_count,
        "front_repeat_prev4_count": front_repeat_prev4_count,
        "front_clean_release_count": front_clean_prev4_count,
        "front_clean_prev1_count": front_clean_prev1_count,
        "front_clean_prev4_count": front_clean_prev4_count,
        "front_clean_prev10_count": front_clean_prev10_count,
        "back_repeat_prev2_count": back_repeat_prev2_count,
        "back_singleton_score_summary": {
            "values": [round(value, 6) for value in singleton_values],
            "mean": round(float(np.mean(singleton_values)), 6),
            "min": round(float(np.min(singleton_values)), 6),
            "max": round(float(np.max(singleton_values)), 6),
        },
        "tail_structure_state": tail_state,
        "entity_structure_state": entity_state,
    }


def evaluate_ticket(
    *,
    phase: str,
    issue_id: str,
    draw_date: str,
    candidate: dict[str, Any],
    selection: dict[str, Any],
    diagnostics: dict[str, Any],
    truth_front: tuple[int, ...],
    truth_back: tuple[int, ...],
    prize_level_table: np.ndarray,
    payout_table: np.ndarray,
    chosen_strategy_id: str,
) -> dict[str, Any]:
    chosen_front = tuple(int(value) for value in selection["ticket_front"])
    chosen_back = tuple(int(value) for value in selection["ticket_back"])
    front_hits = int(len(set(chosen_front) & set(truth_front)))
    back_hits = int(len(set(chosen_back) & set(truth_back)))
    prize_level = int(prize_level_table[front_hits, back_hits])
    ticket_revenue = float(payout_table[front_hits, back_hits])
    ticket_profit = ticket_revenue - 2.0
    row = {
        "phase": str(phase),
        "issue_id": str(issue_id),
        "draw_date": str(draw_date),
        "candidate_id": str(candidate["candidate_id"]),
        "candidate_label": str(candidate["label"]),
        "is_chosen_strategy": str(candidate["candidate_id"]) == str(chosen_strategy_id),
        "ticket_front": list(chosen_front),
        "ticket_back": list(chosen_back),
        "truth_front": list(truth_front),
        "truth_back": list(truth_back),
        "front_hits": front_hits,
        "back_hits": back_hits,
        "prize_level": prize_level,
        "ticket_revenue": round(ticket_revenue, 6),
        "ticket_profit": round(ticket_profit, 6),
        "priority_score": priority_score(front_hits, back_hits, prize_level, ticket_revenue),
        "selection_score_log": round(float(selection["selection_score_log"]), 6),
        "is_high_grade": is_high_grade(front_hits, back_hits),
        "is_close": is_close(front_hits, back_hits),
        "component_flags": {
            "tail": bool(candidate["tail"]),
            "entity": bool(candidate["entity"]),
            "repeat_front": list(candidate["repeat_front"]),
            "repeat_back": list(candidate["repeat_back"]),
            "clean_front": list(candidate["clean_front"]),
            "back_singleton": list(candidate["back_singleton"]),
        },
    }
    row.update(diagnostics)
    return row


def compare_rows(chosen_row: dict[str, Any], other_row: dict[str, Any]) -> dict[str, Any]:
    chosen_front = set(int(value) for value in chosen_row["ticket_front"])
    chosen_back = set(int(value) for value in chosen_row["ticket_back"])
    other_front = set(int(value) for value in other_row["ticket_front"])
    other_back = set(int(value) for value in other_row["ticket_back"])
    changed_actions: list[str] = []
    if str(other_row["candidate_id"]) == "baseline_window":
        changed_actions.append("baseline")
    if bool(other_row["component_flags"]["tail"]) != bool(chosen_row["component_flags"]["tail"]):
        changed_actions.append("tail_structure")
    if bool(other_row["component_flags"]["entity"]) != bool(chosen_row["component_flags"]["entity"]):
        changed_actions.append("entity_structure")
    if list(other_row["component_flags"]["repeat_front"]) != list(chosen_row["component_flags"]["repeat_front"]) or list(
        other_row["component_flags"]["repeat_back"]
    ) != list(chosen_row["component_flags"]["repeat_back"]):
        changed_actions.append("repeat_safe")
    if list(other_row["component_flags"]["clean_front"]) != list(chosen_row["component_flags"]["clean_front"]):
        changed_actions.append("clean_release")
    if list(other_row["component_flags"]["back_singleton"]) != list(chosen_row["component_flags"]["back_singleton"]):
        changed_actions.append("back_singleton")

    return {
        "candidate_id": str(other_row["candidate_id"]),
        "candidate_label": str(other_row["candidate_label"]),
        "front_added_vs_chosen": sorted(other_front - chosen_front),
        "front_removed_vs_chosen": sorted(chosen_front - other_front),
        "back_added_vs_chosen": sorted(other_back - chosen_back),
        "back_removed_vs_chosen": sorted(chosen_back - other_back),
        "front_repeat_count": int(other_row["front_repeat_count"]),
        "front_repeat_count_delta_vs_chosen": int(other_row["front_repeat_count"]) - int(chosen_row["front_repeat_count"]),
        "front_clean_release_count": int(other_row["front_clean_release_count"]),
        "front_clean_release_delta_vs_chosen": int(other_row["front_clean_release_count"]) - int(chosen_row["front_clean_release_count"]),
        "back_singleton_score_summary": dict(other_row["back_singleton_score_summary"]),
        "tail_structure_state": dict(other_row["tail_structure_state"]),
        "entity_structure_state": dict(other_row["entity_structure_state"]),
        "changed_action_families": changed_actions,
    }


def infer_issue_tags(rows: list[dict[str, Any]], chosen_row: dict[str, Any], failure_type: str) -> list[str]:
    row_by_id = {str(row["candidate_id"]): row for row in rows}
    tags: list[str] = []
    baseline = row_by_id["baseline_window"]
    tail = row_by_id["tail_structure_first"]
    clean = row_by_id["clean_release_adjusted"]
    repeat = row_by_id["repeat_safe"]
    back_singleton = row_by_id["back_singleton_adjusted"]

    if better_by_priority(baseline, chosen_row):
        tags.append("baseline_helped")
    if better_by_priority(tail, chosen_row):
        tags.append("tail_helped")
    if better_by_priority(clean, chosen_row):
        tags.append("clean_release_helped")
    elif better_by_priority(chosen_row, clean):
        tags.append("clean_release_hurt")
    if better_by_priority(repeat, chosen_row):
        tags.append("repeat_safe_helped")
    elif better_by_priority(chosen_row, repeat):
        tags.append("repeat_safe_hurt")
    if better_by_priority(back_singleton, chosen_row):
        tags.append("back_singleton_helped")
    elif better_by_priority(chosen_row, back_singleton):
        tags.append("back_singleton_hurt")
    if str(chosen_row["candidate_id"]) == "entity_structure_first" and any(
        tag in tags
        for tag in ("baseline_helped", "tail_helped", "clean_release_helped", "repeat_safe_helped", "back_singleton_helped")
    ):
        tags.append("entity_overfit")
    if failure_type == "prediction_layer_failure_priority_only":
        tags.append("priority_only_better")
    if failure_type == "prediction_layer_failure_profit_improving":
        tags.append("profit_better")
    if failure_type == "prediction_layer_failure_prize_improving":
        tags.append("prize_better")
    return sorted(set(tags))


def summarize_track(rows: list[dict[str, Any]], *, track_id: str, track_label: str) -> dict[str, Any]:
    profits = np.array([float(row["ticket_profit"]) for row in rows], dtype=np.float64)
    total_profit = float(profits.sum()) if profits.size else 0.0
    sorted_desc = np.sort(profits)[::-1] if profits.size else np.array([], dtype=np.float64)
    best = float(sorted_desc[0]) if sorted_desc.size else 0.0
    top3 = float(sorted_desc[:3].sum()) if sorted_desc.size else 0.0
    return {
        "track_id": str(track_id),
        "track_label": str(track_label),
        "issue_count": len(rows),
        "total_profit": round(total_profit, 6),
        "winning_ticket_count": int(sum(1 for row in rows if int(row["prize_level"]) > 0)),
        "high_grade_hit_count": int(sum(1 for row in rows if bool(row["is_high_grade"]))),
        "close_count": int(sum(1 for row in rows if bool(row["is_close"]))),
        "total_front_hits": int(sum(int(row["front_hits"]) for row in rows)),
        "total_back_hits": int(sum(int(row["back_hits"]) for row in rows)),
        "avg_priority_score": round(float(np.mean([float(row["priority_score"]) for row in rows])) if rows else 0.0, 6),
        "best_issue": None if not rows else max(rows, key=profit_rank_tuple)["issue_id"],
        "right_tail_metrics": {
            "total_profit": round(total_profit, 6),
            "profit_without_best_issue": round(total_profit - best, 6),
            "profit_without_top3_issues": round(total_profit - top3, 6),
            "median_profit_per_issue": round(float(np.median(profits)) if profits.size else 0.0, 6),
            "best_issue_contribution_ratio": None if total_profit <= 0 else round(best / total_profit, 6),
        },
    }


def build_period_summary(
    *,
    issue_summaries: list[dict[str, Any]],
    chosen_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "issue_count": len(issue_summaries),
        "chosen_candidate_counts": dict(Counter(str(item["chosen_candidate_id"]) for item in issue_summaries)),
        "chosen_winning_count": int(sum(1 for item in issue_summaries if bool(item["chosen_is_winning"]))),
        "chosen_high_grade_count": int(sum(1 for item in issue_summaries if bool(item["chosen_is_high_grade"]))),
        "chosen_close_count": int(sum(1 for item in issue_summaries if bool(item["chosen_is_close"]))),
        "oracle_better_than_chosen_count": int(sum(1 for item in issue_summaries if bool(item["oracle_better_than_chosen"]))),
        "oracle_profit_better_count": int(sum(1 for item in issue_summaries if bool(item["oracle_profit_better"]))),
        "oracle_prize_better_count": int(sum(1 for item in issue_summaries if bool(item["oracle_prize_better"]))),
        "oracle_priority_only_better_count": int(sum(1 for item in issue_summaries if bool(item["oracle_priority_only_better"]))),
        "failure_counts": dict(Counter(str(item["failure_type"]) for item in issue_summaries)),
        "chosen_track": summarize_track(
            chosen_rows,
            track_id="chosen_strategy",
            track_label="当前固定策略",
        ),
    }


def build_policy_check(*, base_windows: list[str], rules_path: Path) -> dict[str, Any]:
    try:
        rules_text = rules_path.read_text(encoding="utf-8", errors="ignore")
    except FileNotFoundError:
        rules_text = ""
    mentions_30_100 = ("30" in rules_text and "100" in rules_text and "主线" in rules_text)
    active_is_7_window = base_windows == ["draw4", "draw52", "draw57", "draw53", "draw56", "draw54", "draw55"]
    window_policy_conflict = bool(mentions_30_100 and active_is_7_window)
    return {
        "report_status": "可研究，不可实战" if window_policy_conflict else "可研究",
        "active_base_windows": list(base_windows),
        "window_policy_conflict": window_policy_conflict,
        "window_policy_note": (
            "规则书仍保留正式主线只能看30/100窗口的旧口径，但当前实验基座是7窗组合。"
            if window_policy_conflict
            else "未检测到30/100与当前7窗基座的明确冲突。"
        ),
        "historical_first_prize_exclusion_policy": "本脚本是赛后审查回放，不做预测期历史一等奖排除；正式预测只允许排除前后区完全一致的历史一等奖。",
    }


def build_policy_check_v2(*, base_windows: list[str], rules_path: Path) -> dict[str, Any]:
    try:
        rules_text = rules_path.read_text(encoding="utf-8", errors="ignore")
    except FileNotFoundError:
        rules_text = ""
    mentions_30_100 = ("30" in rules_text and "100" in rules_text and "主线" in rules_text)
    active_is_7_window = base_windows == ["draw4", "draw52", "draw57", "draw53", "draw56", "draw54", "draw55"]
    window_policy_conflict = bool(mentions_30_100 and active_is_7_window)
    docs_sync_marker = ROOT_DIR / "data" / "reports" / "strategy_review" / "policy_ready.flag"
    docs_sync_complete = bool(docs_sync_marker.exists())
    research_only_reasons: list[str] = []
    if window_policy_conflict:
        research_only_reasons.append("window_policy_conflict")
    if not docs_sync_complete:
        research_only_reasons.append("docs_sync_incomplete")
    return {
        "report_status": "可研究，不可实战" if research_only_reasons else "可研究",
        "active_base_windows": list(base_windows),
        "window_policy_conflict": window_policy_conflict,
        "docs_sync_complete": docs_sync_complete,
        "docs_sync_marker": str(docs_sync_marker),
        "research_only_reasons": research_only_reasons,
        "window_policy_note": (
            "规则书仍残留正式主线 30/100 窗口旧口径，与当前七窗基座冲突。"
            if window_policy_conflict
            else "未检测到 30/100 与当前七窗基座的直接冲突。"
        ),
        "research_gate_note": (
            "相关口径文档尚未全部同步，当前报告继续保持“可研究，不可实战”。"
            if not docs_sync_complete
            else "相关口径文档同步标记已完成。"
        ),
        "historical_first_prize_exclusion_policy": (
            "本脚本是赛后审查回放，不做预测期历史一等奖排除；正式预测只允许排除前后区完全一致的历史一等奖。"
        ),
    }


def clean_release_conflict_review_signal(
    *,
    selected_candidate_id: str,
    rows_by_candidate: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    if str(selected_candidate_id) != "baseline_window":
        return {"triggered": False, "reason": None, "details": {}}
    if "baseline_window" not in rows_by_candidate or "clean_release_adjusted" not in rows_by_candidate:
        return {"triggered": False, "reason": None, "details": {}}
    baseline_row = rows_by_candidate["baseline_window"]
    clean_row = rows_by_candidate["clean_release_adjusted"]
    front_swap = ticket_swap_count(clean_row["ticket_front"], baseline_row["ticket_front"])
    back_swap = ticket_swap_count(clean_row["ticket_back"], baseline_row["ticket_back"])
    clean_count_delta = int(clean_row["front_clean_release_count"]) - int(baseline_row["front_clean_release_count"])
    repeat_count_delta = int(clean_row["front_repeat_count"]) - int(baseline_row["front_repeat_count"])
    score_delta = round(float(clean_row["selection_score_log"]) - float(baseline_row["selection_score_log"]), 6)
    triggered = bool(
        front_swap >= 4
        and clean_count_delta >= 2
        and int(clean_row["front_clean_release_count"]) >= 3
        and score_delta >= 0.0
    )
    return {
        "triggered": triggered,
        "reason": "clean_release_vs_baseline_conflict" if triggered else None,
        "details": {
            "baseline_candidate_id": "baseline_window",
            "clean_candidate_id": "clean_release_adjusted",
            "front_swap": int(front_swap),
            "back_swap": int(back_swap),
            "clean_release_count_delta": int(clean_count_delta),
            "baseline_clean_release_count": int(baseline_row["front_clean_release_count"]),
            "clean_release_count": int(clean_row["front_clean_release_count"]),
            "front_repeat_count_delta": int(repeat_count_delta),
            "baseline_front_repeat_count": int(baseline_row["front_repeat_count"]),
            "clean_front_repeat_count": int(clean_row["front_repeat_count"]),
            "selection_score_delta_clean_minus_baseline": score_delta,
            "baseline_selection_score_log": round(float(baseline_row["selection_score_log"]), 6),
            "clean_selection_score_log": round(float(clean_row["selection_score_log"]), 6),
            "baseline_entity_groups": int(baseline_row["entity_structure_state"]["combined_entity_group_count"]),
            "clean_entity_groups": int(clean_row["entity_structure_state"]["combined_entity_group_count"]),
            "baseline_tail_groups": int(baseline_row["tail_structure_state"]["combined_tail_group_count"]),
            "clean_tail_groups": int(clean_row["tail_structure_state"]["combined_tail_group_count"]),
        },
    }


def augment_selector_trace_with_review_risk(
    *,
    selector_trace: dict[str, Any],
    selected_candidate_id: str,
    rows_by_candidate: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    trace = dict(selector_trace)
    soft_reasons = list(trace.get("soft_review_reasons", trace.get("needs_review_reasons", [])))
    hard_reasons = list(trace.get("review_reasons", []))
    conflict_signal = clean_release_conflict_review_signal(
        selected_candidate_id=selected_candidate_id,
        rows_by_candidate=rows_by_candidate,
    )
    if bool(conflict_signal["triggered"]) and str(conflict_signal["reason"]) not in hard_reasons:
        hard_reasons.append(str(conflict_signal["reason"]))
    trace["soft_review_reasons"] = sorted(set(str(reason) for reason in soft_reasons))
    trace["review_reasons"] = sorted(set(str(reason) for reason in hard_reasons))
    trace["needs_review_reasons"] = list(trace["review_reasons"])
    trace["needs_review"] = bool(trace["review_reasons"])
    trace["clean_release_vs_baseline_conflict"] = conflict_signal
    return trace


def build_issue_summaries(
    *,
    candidate_rows: list[dict[str, Any]],
    chosen_candidate_by_issue: dict[str, str],
    selector_traces_by_issue: dict[str, dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    by_issue = build_rows_by_issue(candidate_rows)
    selector_traces_by_issue = selector_traces_by_issue or {}

    issue_summaries: list[dict[str, Any]] = []
    synthetic_tracks: dict[str, list[dict[str, Any]]] = {
        "oracle_priority_best": [],
        "oracle_profit_best": [],
        "oracle_prize_best": [],
        "chosen_track": [],
    }

    for issue_key, rows in sorted(by_issue.items(), key=lambda item: item[0]):
        chosen_candidate_id = str(chosen_candidate_by_issue.get(issue_key, DEFAULT_SELECTOR_REFERENCE_CANDIDATE_ID))
        chosen_row = next(row for row in rows if str(row["candidate_id"]) == chosen_candidate_id)
        rows_by_candidate = {str(row["candidate_id"]): row for row in rows}
        for row in rows:
            row["vs_chosen"] = compare_rows(chosen_row, row)
            row["better_than_chosen_by_priority"] = better_by_priority(row, chosen_row)
            row["better_than_chosen_by_profit"] = strictly_better_profit(row, chosen_row)
            row["better_than_chosen_by_prize"] = strictly_better_prize(row, chosen_row)

        oracle_priority = max(rows, key=priority_rank_tuple)
        oracle_profit = max(rows, key=profit_rank_tuple)
        oracle_prize = max(rows, key=prize_rank_tuple)

        oracle_profit_better = strictly_better_profit(oracle_profit, chosen_row)
        oracle_prize_better = strictly_better_prize(oracle_prize, chosen_row)
        oracle_priority_better = better_by_priority(oracle_priority, chosen_row)
        oracle_priority_only_better = bool(oracle_priority_better and not oracle_profit_better and not oracle_prize_better)

        if oracle_profit_better:
            failure_type = "prediction_layer_failure_profit_improving"
        elif oracle_prize_better:
            failure_type = "prediction_layer_failure_prize_improving"
        elif oracle_priority_better:
            failure_type = "prediction_layer_failure_priority_only"
        else:
            failure_type = "signal_layer_failure"

        synthetic_tracks["oracle_priority_best"].append(dict(oracle_priority))
        synthetic_tracks["oracle_profit_best"].append(dict(oracle_profit))
        synthetic_tracks["oracle_prize_best"].append(dict(oracle_prize))
        synthetic_tracks["chosen_track"].append(dict(chosen_row))

        better_candidates = [
            str(row["candidate_id"])
            for row in rows
            if str(row["candidate_id"]) != chosen_candidate_id and better_by_priority(row, chosen_row)
        ]
        issue_summary = {
            "phase": str(chosen_row["phase"]),
            "issue_id": str(chosen_row["issue_id"]),
            "draw_date": str(chosen_row["draw_date"]),
            "chosen_candidate_id": str(chosen_row["candidate_id"]),
            "chosen_candidate_label": str(chosen_row["candidate_label"]),
            "chosen_front": list(chosen_row["ticket_front"]),
            "chosen_back": list(chosen_row["ticket_back"]),
            "chosen_front_hits": int(chosen_row["front_hits"]),
            "chosen_back_hits": int(chosen_row["back_hits"]),
            "chosen_prize_level": int(chosen_row["prize_level"]),
            "chosen_ticket_revenue": round(float(chosen_row["ticket_revenue"]), 6),
            "chosen_ticket_profit": round(float(chosen_row["ticket_profit"]), 6),
            "chosen_priority_score": round(float(chosen_row["priority_score"]), 6),
            "chosen_is_winning": bool(int(chosen_row["prize_level"]) > 0),
            "chosen_is_high_grade": bool(chosen_row["is_high_grade"]),
            "chosen_is_close": bool(chosen_row["is_close"]),
            "oracle_priority_best": {
                "candidate_id": str(oracle_priority["candidate_id"]),
                "candidate_label": str(oracle_priority["candidate_label"]),
                "ticket_front": list(oracle_priority["ticket_front"]),
                "ticket_back": list(oracle_priority["ticket_back"]),
                "front_hits": int(oracle_priority["front_hits"]),
                "back_hits": int(oracle_priority["back_hits"]),
                "prize_level": int(oracle_priority["prize_level"]),
                "ticket_revenue": round(float(oracle_priority["ticket_revenue"]), 6),
                "ticket_profit": round(float(oracle_priority["ticket_profit"]), 6),
                "priority_score": round(float(oracle_priority["priority_score"]), 6),
            },
            "oracle_profit_best": {
                "candidate_id": str(oracle_profit["candidate_id"]),
                "candidate_label": str(oracle_profit["candidate_label"]),
                "ticket_front": list(oracle_profit["ticket_front"]),
                "ticket_back": list(oracle_profit["ticket_back"]),
                "front_hits": int(oracle_profit["front_hits"]),
                "back_hits": int(oracle_profit["back_hits"]),
                "prize_level": int(oracle_profit["prize_level"]),
                "ticket_revenue": round(float(oracle_profit["ticket_revenue"]), 6),
                "ticket_profit": round(float(oracle_profit["ticket_profit"]), 6),
                "priority_score": round(float(oracle_profit["priority_score"]), 6),
            },
            "oracle_prize_best": {
                "candidate_id": str(oracle_prize["candidate_id"]),
                "candidate_label": str(oracle_prize["candidate_label"]),
                "ticket_front": list(oracle_prize["ticket_front"]),
                "ticket_back": list(oracle_prize["ticket_back"]),
                "front_hits": int(oracle_prize["front_hits"]),
                "back_hits": int(oracle_prize["back_hits"]),
                "prize_level": int(oracle_prize["prize_level"]),
                "ticket_revenue": round(float(oracle_prize["ticket_revenue"]), 6),
                "ticket_profit": round(float(oracle_prize["ticket_profit"]), 6),
                "priority_score": round(float(oracle_prize["priority_score"]), 6),
            },
            "oracle_priority_gap": round(float(oracle_priority["priority_score"]) - float(chosen_row["priority_score"]), 6),
            "oracle_profit_gap": round(float(oracle_profit["ticket_profit"]) - float(chosen_row["ticket_profit"]), 6),
            "oracle_prize_gap": int(prize_quality(int(oracle_prize["prize_level"])) - prize_quality(int(chosen_row["prize_level"]))),
            "oracle_better_than_chosen": bool(oracle_priority_better),
            "oracle_profit_better": bool(oracle_profit_better),
            "oracle_prize_better": bool(oracle_prize_better),
            "oracle_priority_only_better": bool(oracle_priority_only_better),
            "better_candidates": better_candidates,
            "failure_type": failure_type,
            "oracle_priority_comparison": compare_rows(chosen_row, oracle_priority),
            "oracle_profit_comparison": compare_rows(chosen_row, oracle_profit),
            "oracle_prize_comparison": compare_rows(chosen_row, oracle_prize),
            "selector_trace": augment_selector_trace_with_review_risk(
                selector_trace=dict(selector_traces_by_issue.get(issue_key, {})),
                selected_candidate_id=chosen_candidate_id,
                rows_by_candidate=rows_by_candidate,
            ),
        }
        issue_summary["issue_tags"] = infer_issue_tags(rows, chosen_row, failure_type)
        issue_summaries.append(issue_summary)

    return issue_summaries, synthetic_tracks


def selection_recommendations(candidate_summary: dict[str, dict[str, Any]]) -> dict[str, Any]:
    rows = list(candidate_summary.values())
    best_profit = max(
        rows,
        key=lambda item: (
            float(item["total_profit"]),
            float(item["right_tail_metrics"]["profit_without_top3_issues"]),
            float(item["high_grade_hit_count"]),
            float(item["avg_priority_score"]),
        ),
    )
    best_high_grade = max(
        rows,
        key=lambda item: (
            float(item["high_grade_hit_count"]),
            float(item["close_count"]),
            float(item["avg_priority_score"]),
            float(item["right_tail_metrics"]["profit_without_top3_issues"]),
            float(item["total_profit"]),
        ),
    )
    best_right_tail = max(
        rows,
        key=lambda item: (
            float(item["high_grade_hit_count"]),
            float(item["close_count"]),
            float(item["avg_priority_score"]),
            float(item["right_tail_metrics"]["profit_without_top3_issues"]),
            float(item["right_tail_metrics"]["profit_without_best_issue"]),
            float(item["total_profit"]),
        ),
    )
    best_priority = max(rows, key=lambda item: (float(item["avg_priority_score"]), float(item["total_profit"])))
    return {
        "best_profit_candidate_id": str(best_profit["track_id"]),
        "best_high_grade_candidate_id": str(best_high_grade["track_id"]),
        "best_right_tail_candidate_id": str(best_right_tail["track_id"]),
        "best_priority_candidate_id": str(best_priority["track_id"]),
    }


def build_selector_rule_pool(
    *,
    selection_candidate_rows: list[dict[str, Any]],
    selection_issue_summaries: list[dict[str, Any]],
    min_support: int = 4,
) -> list[dict[str, Any]]:
    rows_by_issue = {
        issue_key: {str(row["candidate_id"]): row for row in rows}
        for issue_key, rows in build_rows_by_issue(selection_candidate_rows).items()
    }
    issue_lookup = {
        make_issue_key(str(item["phase"]), str(item["issue_id"])): item
        for item in selection_issue_summaries
    }
    atom_ids = tuple(SELECTOR_ATOM_LABELS.keys())
    rule_pool: list[dict[str, Any]] = []
    for candidate_id in SELECTOR_NON_DEFAULT_CANDIDATES:
        for atom_count in (1, 2):
            for atom_combo in itertools.combinations(atom_ids, atom_count):
                matched_issue_keys: list[str] = []
                total_profit_delta = 0.0
                positive_profit_delta_count = 0
                oracle_profit_best_count = 0
                profit_improving_count = 0
                priority_only_count = 0
                prize_improving_count = 0
                for issue_key, row_map in rows_by_issue.items():
                    candidate_row = row_map[candidate_id]
                    entity_row = row_map[DEFAULT_SELECTOR_REFERENCE_CANDIDATE_ID]
                    atom_values = selector_atom_values(candidate_row, entity_row)
                    if not all(atom_values[atom_id] for atom_id in atom_combo):
                        continue
                    matched_issue_keys.append(issue_key)
                    profit_delta = float(candidate_row["ticket_profit"]) - float(entity_row["ticket_profit"])
                    total_profit_delta += profit_delta
                    if profit_delta > 0.0:
                        positive_profit_delta_count += 1
                    issue_summary = issue_lookup[issue_key]
                    if str(issue_summary["oracle_profit_best"]["candidate_id"]) == candidate_id:
                        oracle_profit_best_count += 1
                    if bool(issue_summary["oracle_profit_better"]) and str(issue_summary["oracle_profit_best"]["candidate_id"]) == candidate_id:
                        profit_improving_count += 1
                    if bool(issue_summary["oracle_priority_only_better"]) and str(issue_summary["oracle_priority_best"]["candidate_id"]) == candidate_id:
                        priority_only_count += 1
                    if bool(issue_summary["oracle_prize_better"]) and str(issue_summary["oracle_prize_best"]["candidate_id"]) == candidate_id:
                        prize_improving_count += 1
                support = len(matched_issue_keys)
                if support < int(min_support):
                    continue
                avg_profit_delta = total_profit_delta / float(support)
                if total_profit_delta <= 0.0 and profit_improving_count <= 0:
                    continue
                rule_pool.append(
                    {
                        "rule_id": f"{candidate_id}__{'__'.join(atom_combo)}",
                        "candidate_id": candidate_id,
                        "candidate_label": STRATEGY_LABEL_BY_ID[candidate_id],
                        "atom_ids": tuple(atom_combo),
                        "description": selector_rule_description(tuple(atom_combo)),
                        "support": support,
                        "matched_issue_keys": tuple(sorted(matched_issue_keys)),
                        "oracle_profit_best_count": int(oracle_profit_best_count),
                        "profit_improving_count": int(profit_improving_count),
                        "priority_only_count": int(priority_only_count),
                        "prize_improving_count": int(prize_improving_count),
                        "total_profit_delta": round(float(total_profit_delta), 6),
                        "avg_profit_delta": round(float(avg_profit_delta), 6),
                        "positive_profit_delta_count": int(positive_profit_delta_count),
                        "oracle_profit_precision": round(float(oracle_profit_best_count) / float(support), 6),
                        "profit_improving_precision": round(float(profit_improving_count) / float(support), 6),
                    }
                )
    return sorted(rule_pool, key=lambda item: (str(item["candidate_id"]), tuple(item["atom_ids"]), str(item["rule_id"])))


def sanitize_selector_rule(rule: dict[str, Any]) -> dict[str, Any]:
    return {
        "rule_id": str(rule["rule_id"]),
        "candidate_id": str(rule["candidate_id"]),
        "candidate_label": str(rule["candidate_label"]),
        "atom_ids": list(rule["atom_ids"]),
        "description": str(rule["description"]),
        "support": int(rule["support"]),
        "oracle_profit_best_count": int(rule["oracle_profit_best_count"]),
        "profit_improving_count": int(rule["profit_improving_count"]),
        "priority_only_count": int(rule["priority_only_count"]),
        "prize_improving_count": int(rule["prize_improving_count"]),
        "total_profit_delta": round(float(rule["total_profit_delta"]), 6),
        "avg_profit_delta": round(float(rule["avg_profit_delta"]), 6),
        "positive_profit_delta_count": int(rule["positive_profit_delta_count"]),
        "oracle_profit_precision": round(float(rule["oracle_profit_precision"]), 6),
        "profit_improving_precision": round(float(rule["profit_improving_precision"]), 6),
    }


def apply_trained_meta_selector_v1(
    *,
    candidate_rows: list[dict[str, Any]],
    selected_rules: list[dict[str, Any]],
    selector_mode: str = "trained_meta_selector_v1",
) -> tuple[dict[str, str], dict[str, dict[str, Any]], dict[str, Any]]:
    rows_by_issue = {
        issue_key: {str(row["candidate_id"]): row for row in rows}
        for issue_key, rows in build_rows_by_issue(candidate_rows).items()
    }
    chosen_candidate_by_issue: dict[str, str] = {}
    selector_traces_by_issue: dict[str, dict[str, Any]] = {}
    chosen_rows: list[dict[str, Any]] = []
    for issue_key in sorted(rows_by_issue):
        row_map = rows_by_issue[issue_key]
        entity_row = row_map[DEFAULT_SELECTOR_REFERENCE_CANDIDATE_ID]
        triggered_rules: list[dict[str, Any]] = []
        selected_rule: dict[str, Any] | None = None
        selected_candidate_id = DEFAULT_SELECTOR_REFERENCE_CANDIDATE_ID
        for rule in selected_rules:
            candidate_row = row_map[str(rule["candidate_id"])]
            atom_values = selector_atom_values(candidate_row, entity_row)
            if not all(bool(atom_values[atom_id]) for atom_id in rule["atom_ids"]):
                continue
            triggered_rules.append(
                {
                    "rule_id": str(rule["rule_id"]),
                    "candidate_id": str(rule["candidate_id"]),
                    "description": str(rule["description"]),
                    "avg_profit_delta": round(float(rule["avg_profit_delta"]), 6),
                    "support": int(rule["support"]),
                    "profit_improving_count": int(rule["profit_improving_count"]),
                }
            )
            if selected_rule is None:
                selected_rule = rule
                selected_candidate_id = str(rule["candidate_id"])
        chosen_candidate_by_issue[issue_key] = selected_candidate_id
        selected_row = row_map[selected_candidate_id]
        chosen_rows.append(selected_row)
        selector_traces_by_issue[issue_key] = {
            "selector_mode": str(selector_mode),
            "default_candidate_id": DEFAULT_SELECTOR_REFERENCE_CANDIDATE_ID,
            "selected_candidate_id": selected_candidate_id,
            "selected_candidate_label": str(selected_row["candidate_label"]),
            "selected_rule_id": None if selected_rule is None else str(selected_rule["rule_id"]),
            "selected_rule_description": None if selected_rule is None else str(selected_rule["description"]),
            "selector_rules_triggered": [item["rule_id"] for item in triggered_rules],
            "triggered_rule_details": triggered_rules,
            "selection_reason": (
                "no_override_rule_triggered_keep_entity"
                if selected_rule is None
                else f"first_triggered_rule::{selected_rule['rule_id']}"
            ),
            "entity_guard_reason": (
                "entity_kept"
                if selected_rule is None
                else f"entity_replaced_by::{selected_candidate_id}"
            ),
        }
    track_summary = summarize_track(
        chosen_rows,
        track_id=str(selector_mode),
        track_label=str(selector_mode),
    )
    return chosen_candidate_by_issue, selector_traces_by_issue, track_summary


def train_meta_selector_v1(
    *,
    selection_candidate_rows: list[dict[str, Any]],
    selection_issue_summaries: list[dict[str, Any]],
    max_rules: int = 6,
    min_support: int = 4,
) -> dict[str, Any]:
    rule_pool = build_selector_rule_pool(
        selection_candidate_rows=selection_candidate_rows,
        selection_issue_summaries=selection_issue_summaries,
        min_support=int(min_support),
    )
    rows_by_issue = {
        issue_key: {str(row["candidate_id"]): row for row in rows}
        for issue_key, rows in build_rows_by_issue(selection_candidate_rows).items()
    }
    issue_keys = sorted(rows_by_issue)

    def simulate_rules(rules: list[dict[str, Any]]) -> dict[str, Any]:
        chosen_rows: list[dict[str, Any]] = []
        for issue_key in issue_keys:
            row_map = rows_by_issue[issue_key]
            entity_row = row_map[DEFAULT_SELECTOR_REFERENCE_CANDIDATE_ID]
            chosen_candidate_id = DEFAULT_SELECTOR_REFERENCE_CANDIDATE_ID
            for rule in rules:
                candidate_row = row_map[str(rule["candidate_id"])]
                atom_values = selector_atom_values(candidate_row, entity_row)
                if all(bool(atom_values[atom_id]) for atom_id in rule["atom_ids"]):
                    chosen_candidate_id = str(rule["candidate_id"])
                    break
            chosen_rows.append(row_map[chosen_candidate_id])
        return summarize_track(chosen_rows, track_id="selector_training", track_label="selector_training")

    selected_rules: list[dict[str, Any]] = []
    current_track = simulate_rules(selected_rules)
    current_metric = selector_track_metric_tuple(current_track)
    used_rule_ids: set[str] = set()

    while len(selected_rules) < int(max_rules):
        best_primary_metric: tuple[float, ...] | None = None
        best_tie_key: tuple[float, ...] | None = None
        best_rule: dict[str, Any] | None = None
        best_track: dict[str, Any] | None = None
        for rule in rule_pool:
            if str(rule["rule_id"]) in used_rule_ids:
                continue
            trial_rules = selected_rules + [rule]
            trial_track = simulate_rules(trial_rules)
            trial_metric = selector_track_metric_tuple(trial_track)
            if trial_metric[:4] <= current_metric[:4]:
                continue
            tie_key = (
                float(trial_metric[4]),
                float(rule["avg_profit_delta"]),
                float(rule["profit_improving_precision"]),
                int(rule["profit_improving_count"]),
                int(rule["support"]),
            )
            if (
                best_primary_metric is None
                or trial_metric[:4] > best_primary_metric
                or (trial_metric[:4] == best_primary_metric and tie_key > (best_tie_key or tuple()))
            ):
                best_primary_metric = trial_metric[:4]
                best_tie_key = tie_key
                best_rule = rule
                best_track = trial_track
        if best_rule is None or best_track is None:
            break
        used_rule_ids.add(str(best_rule["rule_id"]))
        selected_rules.append(best_rule)
        current_track = best_track
        current_metric = selector_track_metric_tuple(current_track)

    public_selected_rules = [sanitize_selector_rule(rule) for rule in selected_rules]
    selection_choice_map, selection_traces, selection_selector_track = apply_trained_meta_selector_v1(
        candidate_rows=selection_candidate_rows,
        selected_rules=public_selected_rules,
        selector_mode="trained_meta_selector_v1",
    )
    choice_counts = Counter(selection_choice_map.values())
    return {
        "selector_mode": "trained_meta_selector_v1",
        "default_candidate_id": DEFAULT_SELECTOR_REFERENCE_CANDIDATE_ID,
        "rule_pool_size": len(rule_pool),
        "selected_rules": public_selected_rules,
        "selection_track": selection_selector_track,
        "selection_choice_counts": dict(choice_counts),
        "selection_choice_map": selection_choice_map,
        "selection_traces": selection_traces,
        "rule_pool_by_candidate": {
            candidate_id: [sanitize_selector_rule(rule) for rule in rule_pool if str(rule["candidate_id"]) == candidate_id]
            for candidate_id in SELECTOR_NON_DEFAULT_CANDIDATES
        },
    }


def selector_candidate_rank_percentile(
    rows_by_candidate: dict[str, dict[str, Any]],
    candidate_id: str,
    key_func,
) -> float:
    ordered = sorted(rows_by_candidate.values(), key=key_func, reverse=True)
    if len(ordered) <= 1:
        return 1.0
    position = next(index for index, row in enumerate(ordered) if str(row["candidate_id"]) == str(candidate_id))
    return 1.0 - float(position) / float(len(ordered) - 1)


def fixed_share_issue_reward(rows_by_candidate: dict[str, dict[str, Any]], candidate_id: str) -> dict[str, float]:
    row = rows_by_candidate[str(candidate_id)]
    right_tail_rank = selector_candidate_rank_percentile(
        rows_by_candidate,
        candidate_id,
        lambda item: (
            int(bool(item["is_high_grade"])),
            int(bool(item["is_close"])),
            float(item["priority_score"]),
            prize_quality(int(item["prize_level"])),
            float(item["ticket_profit"]),
        ),
    )
    profit_rank = selector_candidate_rank_percentile(
        rows_by_candidate,
        candidate_id,
        lambda item: (
            float(item["ticket_profit"]),
            float(item["ticket_revenue"]),
            prize_quality(int(item["prize_level"])),
            float(item["priority_score"]),
        ),
    )
    prize_rank = selector_candidate_rank_percentile(
        rows_by_candidate,
        candidate_id,
        lambda item: (
            prize_quality(int(item["prize_level"])),
            float(item["ticket_profit"]),
            float(item["priority_score"]),
        ),
    )
    priority_rank = selector_candidate_rank_percentile(
        rows_by_candidate,
        candidate_id,
        lambda item: (
            float(item["priority_score"]),
            float(item["ticket_profit"]),
            float(item["ticket_revenue"]),
        ),
    )
    total_reward = (
        0.50 * right_tail_rank
        + 0.20 * prize_rank
        + 0.20 * priority_rank
        + 0.10 * profit_rank
    )
    return {
        "total": round(float(total_reward), 6),
        "right_tail_rank": round(float(right_tail_rank), 6),
        "profit_rank": round(float(profit_rank), 6),
        "prize_rank": round(float(prize_rank), 6),
        "priority_rank": round(float(priority_rank), 6),
        "is_high_grade": float(bool(row["is_high_grade"])),
        "is_close": float(bool(row["is_close"])),
    }


def normalize_weight_map(weight_map: dict[str, float]) -> dict[str, float]:
    total = float(sum(float(value) for value in weight_map.values()))
    if total <= 0.0:
        uniform = 1.0 / float(len(weight_map) or 1)
        return {str(candidate_id): round(float(uniform), 6) for candidate_id in STRATEGY_CANDIDATE_IDS}
    return {
        str(candidate_id): round(float(weight_map.get(candidate_id, 0.0)) / total, 6)
        for candidate_id in STRATEGY_CANDIDATE_IDS
    }


def build_selector_behavior_metrics(issue_summaries: list[dict[str, Any]]) -> dict[str, Any]:
    ordered = sorted(issue_summaries, key=lambda item: (str(item["phase"]), str(item["issue_id"])))
    if not ordered:
        return {
            "switch_count": 0,
            "avg_hold_length": 0.0,
            "max_hold_length": 0,
            "choice_distribution": {},
            "transition_counts": {},
            "avg_hold_by_candidate": {},
            "switch_profit_after_1": None,
            "switch_profit_after_3": None,
            "switch_profit_after_5": None,
        }

    chosen_ids = [str(item["chosen_candidate_id"]) for item in ordered]
    profits = [float(item["chosen_ticket_profit"]) for item in ordered]
    transition_counts: Counter[str] = Counter()
    holds_by_candidate: defaultdict[str, list[int]] = defaultdict(list)
    switch_positions: list[int] = []
    hold_lengths: list[int] = []

    start_index = 0
    previous_candidate_id = chosen_ids[0]
    for index in range(1, len(chosen_ids)):
        candidate_id = chosen_ids[index]
        if candidate_id == previous_candidate_id:
            continue
        hold_length = index - start_index
        hold_lengths.append(hold_length)
        holds_by_candidate[previous_candidate_id].append(hold_length)
        transition_counts[f"{previous_candidate_id}->{candidate_id}"] += 1
        switch_positions.append(index)
        previous_candidate_id = candidate_id
        start_index = index

    final_hold = len(chosen_ids) - start_index
    hold_lengths.append(final_hold)
    holds_by_candidate[previous_candidate_id].append(final_hold)

    def horizon_profit(horizon: int) -> float | None:
        if not switch_positions:
            return None
        values = [
            float(sum(profits[position : min(len(profits), position + int(horizon))]))
            for position in switch_positions
        ]
        return round(float(np.mean(values)), 6) if values else None

    return {
        "switch_count": int(sum(transition_counts.values())),
        "avg_hold_length": round(float(np.mean(hold_lengths)) if hold_lengths else 0.0, 6),
        "max_hold_length": int(max(hold_lengths) if hold_lengths else 0),
        "choice_distribution": dict(Counter(chosen_ids)),
        "transition_counts": dict(transition_counts),
        "avg_hold_by_candidate": {
            candidate_id: round(float(np.mean(lengths)), 6)
            for candidate_id, lengths in sorted(holds_by_candidate.items())
        },
        "switch_profit_after_1": horizon_profit(1),
        "switch_profit_after_3": horizon_profit(3),
        "switch_profit_after_5": horizon_profit(5),
    }


def build_selector_baseline_v1_payload(
    *,
    trained_selector: dict[str, Any],
    selection_review: dict[str, Any],
    validation_review: dict[str, Any],
    selection_start: str,
    selection_end: str,
    validation_start: str,
    validation_end: str,
) -> dict[str, Any]:
    return {
        "selector_version": SELECTOR_BASELINE_VERSION,
        "frozen_from": "trained_meta_selector_v1",
        "frozen_at": datetime.now().isoformat(timespec="seconds"),
        "training_period": {"start": str(selection_start), "end": str(selection_end)},
        "validation_period": {"start": str(validation_start), "end": str(validation_end)},
        "default_candidate_id": str(trained_selector["default_candidate_id"]),
        "selected_rules": list(trained_selector["selected_rules"]),
        "selection_track": dict(selection_review["period_summary"]["chosen_track"]),
        "selection_choice_counts": dict(selection_review["period_summary"]["chosen_candidate_counts"]),
        "validation_track": dict(validation_review["period_summary"]["chosen_track"]),
        "validation_choice_counts": dict(validation_review["period_summary"]["chosen_candidate_counts"]),
        "validation_failure_counts": dict(validation_review["period_summary"]["failure_counts"]),
        "selection_behavior": build_selector_behavior_metrics(selection_review["issue_summaries"]),
        "validation_behavior": build_selector_behavior_metrics(validation_review["issue_summaries"]),
        "focus_issues": {
            issue_id: {
                "issue_id": issue_id,
                "selected_candidate_id": str(item["chosen_candidate_id"]),
                "oracle_profit_best_candidate_id": str(item["oracle_profit_best"]["candidate_id"]),
                "oracle_profit_gap": round(float(item["oracle_profit_gap"]), 6),
                "ticket_profit": round(float(item["chosen_ticket_profit"]), 6),
                "failure_type": str(item["failure_type"]),
            }
            for issue_id in FOCUS_VALIDATION_ISSUES
            for item in validation_review["issue_summaries"]
            if str(item["issue_id"]) == str(issue_id)
        },
    }


def build_selector_baseline_v1_markdown(payload: dict[str, Any]) -> str:
    lines = [
        "# selector_baseline_v1",
        "",
        f"- 冻结来源：{payload['frozen_from']}",
        f"- 冻结时间：{payload['frozen_at']}",
        f"- 训练区间：{payload['training_period']['start']} ~ {payload['training_period']['end']}",
        f"- 验证区间：{payload['validation_period']['start']} ~ {payload['validation_period']['end']}",
        f"- 规则数：{len(payload['selected_rules'])}",
        f"- 选择期总盈亏：{payload['selection_track']['total_profit']}",
        f"- 验证期总盈亏：{payload['validation_track']['total_profit']}",
        f"- 验证期中奖期数：{payload['validation_track']['winning_ticket_count']}",
        f"- 验证期高等级命中：{payload['validation_track']['high_grade_hit_count']}",
        f"- 验证期 profit_without_top3：{payload['validation_track']['right_tail_metrics']['profit_without_top3_issues']}",
        f"- 验证期选择分布：{payload['validation_choice_counts']}",
        f"- 验证期失败拆分：{payload['validation_failure_counts']}",
        "",
        "## 规则列表",
        "",
    ]
    for rule in payload["selected_rules"]:
        lines.append(
            f"- {rule['rule_id']} -> {rule['candidate_id']} | {rule['description']} | "
            f"support={rule['support']} | profit_improving={rule['profit_improving_count']} | "
            f"avg_profit_delta={rule['avg_profit_delta']}"
        )
    lines.extend(["", "## 焦点 miss", ""])
    for issue_id in FOCUS_VALIDATION_ISSUES:
        item = payload["focus_issues"].get(issue_id)
        if item is None:
            lines.append(f"- {issue_id}: not_available")
            continue
        lines.append(
            f"- {issue_id}: 选中 {item['selected_candidate_id']}，oracle_profit={item['oracle_profit_best_candidate_id']}，"
            f"profit_gap={item['oracle_profit_gap']}，failure_type={item['failure_type']}"
        )
    lines.append("")
    return "\n".join(lines)


def apply_fixed_share_selector_v1(
    *,
    candidate_rows: list[dict[str, Any]],
    baseline_choice_by_issue: dict[str, str],
    config: dict[str, Any],
    selector_mode: str = "fixed_share_selector_v1",
    initial_state: dict[str, Any] | None = None,
) -> dict[str, Any]:
    rows_by_issue = {
        issue_key: {str(row["candidate_id"]): row for row in rows}
        for issue_key, rows in build_rows_by_issue(candidate_rows).items()
    }
    if initial_state and initial_state.get("weights"):
        weights = {
            str(candidate_id): float(initial_state["weights"].get(candidate_id, 0.0))
            for candidate_id in STRATEGY_CANDIDATE_IDS
        }
        weights = {key: value for key, value in normalize_weight_map(weights).items()}
        weights = {key: float(value) for key, value in weights.items()}
    else:
        uniform = 1.0 / float(len(STRATEGY_CANDIDATE_IDS))
        weights = {str(candidate_id): float(uniform) for candidate_id in STRATEGY_CANDIDATE_IDS}
    previous_candidate_id = None if initial_state is None else initial_state.get("previous_candidate_id")

    chosen_candidate_by_issue: dict[str, str] = {}
    selector_traces_by_issue: dict[str, dict[str, Any]] = {}
    weight_trace_rows: list[dict[str, Any]] = []
    chosen_rows: list[dict[str, Any]] = []

    eta = float(config["eta"])
    share_alpha = float(config["share_alpha"])
    right_tail_prior_bonus = float(config["right_tail_prior_bonus"])
    gap_small = float(config["review_gap_small"])
    score_low = float(config["review_score_low"])
    disagree_gap = float(config["review_disagree_gap"])

    for issue_key, row_map in sorted(rows_by_issue.items(), key=lambda item: item[0]):
        phase, issue_id = issue_key.split("::", 1)
        baseline_candidate_id = str(
            baseline_choice_by_issue.get(issue_key, DEFAULT_SELECTOR_REFERENCE_CANDIDATE_ID)
        )
        pre_weights = {candidate_id: round(float(weights[candidate_id]), 6) for candidate_id in STRATEGY_CANDIDATE_IDS}
        pre_scores: dict[str, float] = {}
        for candidate_id in STRATEGY_CANDIDATE_IDS:
            score = float(weights[candidate_id])
            if str(candidate_id) == baseline_candidate_id:
                score += right_tail_prior_bonus
            pre_scores[str(candidate_id)] = float(score)

        ranked_candidates = sorted(
            STRATEGY_CANDIDATE_IDS,
            key=lambda candidate_id: (
                float(pre_scores[candidate_id]),
                float(weights[candidate_id]),
                str(candidate_id),
            ),
            reverse=True,
        )
        selected_candidate_id = str(ranked_candidates[0])
        selected_row = row_map[selected_candidate_id]
        chosen_candidate_by_issue[issue_key] = selected_candidate_id
        chosen_rows.append(selected_row)

        top_score = float(pre_scores[ranked_candidates[0]])
        second_score = float(pre_scores[ranked_candidates[1]]) if len(ranked_candidates) > 1 else 0.0
        score_gap = round(top_score - second_score, 6)
        soft_review_reasons: list[str] = []
        if score_gap < gap_small:
            soft_review_reasons.append("top_weight_gap_small")
        if top_score < score_low:
            soft_review_reasons.append("top_weight_low_confidence")
        if selected_candidate_id != baseline_candidate_id and score_gap < disagree_gap:
            soft_review_reasons.append("right_tail_challenger_disagrees_under_small_gap")
        conflict_signal = clean_release_conflict_review_signal(
            selected_candidate_id=selected_candidate_id,
            rows_by_candidate=row_map,
        )
        review_reasons: list[str] = []
        if bool(conflict_signal["triggered"]):
            review_reasons.append(str(conflict_signal["reason"]))

        reward_details = {
            candidate_id: fixed_share_issue_reward(row_map, candidate_id)
            for candidate_id in STRATEGY_CANDIDATE_IDS
        }
        mean_reward = float(np.mean([float(item["total"]) for item in reward_details.values()]))
        raw_updated = {
            candidate_id: float(weights[candidate_id]) * math.exp(
                eta * (float(reward_details[candidate_id]["total"]) - mean_reward)
            )
            for candidate_id in STRATEGY_CANDIDATE_IDS
        }
        normalized_updated = {
            candidate_id: float(value)
            for candidate_id, value in normalize_weight_map(raw_updated).items()
        }
        smoothed_weights = {
            candidate_id: (1.0 - share_alpha) * float(normalized_updated[candidate_id])
            + share_alpha / float(len(STRATEGY_CANDIDATE_IDS))
            for candidate_id in STRATEGY_CANDIDATE_IDS
        }
        post_weights = {
            candidate_id: float(value)
            for candidate_id, value in normalize_weight_map(smoothed_weights).items()
        }

        selector_trace = {
            "selector_mode": str(selector_mode),
            "selected_candidate_id": selected_candidate_id,
            "selected_candidate_label": str(selected_row["candidate_label"]),
            "baseline_candidate_id": baseline_candidate_id,
            "previous_candidate_id": None if previous_candidate_id is None else str(previous_candidate_id),
            "selection_reason": f"top_pre_score::{selected_candidate_id}",
            "selector_rules_triggered": [],
            "top_candidates": [
                {
                    "candidate_id": str(candidate_id),
                    "pre_score": round(float(pre_scores[candidate_id]), 6),
                    "pre_weight": round(float(pre_weights[candidate_id]), 6),
                }
                for candidate_id in ranked_candidates[:3]
            ],
            "pre_weights": pre_weights,
            "pre_scores": {candidate_id: round(float(score), 6) for candidate_id, score in pre_scores.items()},
            "post_weights": {candidate_id: round(float(value), 6) for candidate_id, value in post_weights.items()},
            "selected_reward": dict(reward_details[selected_candidate_id]),
            "baseline_reward": dict(reward_details[baseline_candidate_id]),
            "score_gap_top2": round(float(score_gap), 6),
            "needs_review": bool(review_reasons),
            "needs_review_reasons": list(review_reasons),
            "review_reasons": list(review_reasons),
            "soft_review_reasons": list(soft_review_reasons),
            "clean_release_vs_baseline_conflict": conflict_signal,
            "fixed_share_config": {
                "eta": eta,
                "share_alpha": share_alpha,
                "right_tail_prior_bonus": right_tail_prior_bonus,
            },
        }
        selector_traces_by_issue[issue_key] = selector_trace
        weight_trace_rows.append(
            {
                "phase": str(phase),
                "issue_id": str(issue_id),
                "selected_candidate_id": selected_candidate_id,
                "baseline_candidate_id": baseline_candidate_id,
                "previous_candidate_id": None if previous_candidate_id is None else str(previous_candidate_id),
                "needs_review": bool(review_reasons),
                "needs_review_reasons": list(review_reasons),
                "review_reasons": list(review_reasons),
                "soft_review_reasons": list(soft_review_reasons),
                "clean_release_vs_baseline_conflict": conflict_signal,
                "pre_weights": dict(selector_trace["pre_weights"]),
                "pre_scores": dict(selector_trace["pre_scores"]),
                "post_weights": dict(selector_trace["post_weights"]),
                "selected_reward": dict(selector_trace["selected_reward"]),
                "baseline_reward": dict(selector_trace["baseline_reward"]),
                "chosen_ticket_profit": round(float(selected_row["ticket_profit"]), 6),
                "chosen_priority_score": round(float(selected_row["priority_score"]), 6),
            }
        )

        weights = dict(post_weights)
        previous_candidate_id = selected_candidate_id

    track_summary = summarize_track(
        chosen_rows,
        track_id=str(selector_mode),
        track_label=str(selector_mode),
    )
    return {
        "selector_mode": str(selector_mode),
        "chosen_candidate_by_issue": chosen_candidate_by_issue,
        "selector_traces_by_issue": selector_traces_by_issue,
        "track_summary": track_summary,
        "weight_trace_rows": weight_trace_rows,
        "final_state": {
            "weights": {candidate_id: round(float(value), 6) for candidate_id, value in weights.items()},
            "previous_candidate_id": previous_candidate_id,
        },
        "choice_counts": dict(Counter(chosen_candidate_by_issue.values())),
    }


def train_fixed_share_selector_v1(
    *,
    selection_candidate_rows: list[dict[str, Any]],
    baseline_choice_by_issue: dict[str, str],
) -> dict[str, Any]:
    issue_count = len(build_rows_by_issue(selection_candidate_rows))
    search_space: list[dict[str, Any]] = []
    for eta, share_alpha, right_tail_prior_bonus in itertools.product(
        (0.1, 0.2, 0.4),
        (0.02, 0.05),
        (0.04, 0.08, 0.12, 0.16, 0.20),
    ):
        search_space.append(
            {
                "eta": float(eta),
                "share_alpha": float(share_alpha),
                "right_tail_prior_bonus": float(right_tail_prior_bonus),
                "review_gap_small": 0.05,
                "review_score_low": 0.32,
                "review_disagree_gap": 0.10,
            }
        )

    leaderboard: list[dict[str, Any]] = []
    best_qualified: dict[str, Any] | None = None
    best_fallback: dict[str, Any] | None = None

    for config in search_space:
        simulation = apply_fixed_share_selector_v1(
            candidate_rows=selection_candidate_rows,
            baseline_choice_by_issue=baseline_choice_by_issue,
            config=config,
            selector_mode="fixed_share_selector_v1_training",
        )
        selection_review = build_period_review_from_candidate_rows(
            phase="selection",
            start_date="selection",
            end_date="selection",
            candidate_rows=selection_candidate_rows,
            chosen_candidate_by_issue=dict(simulation["chosen_candidate_by_issue"]),
            strategy_mode="fixed_share_selector_v1_training",
            strategy_label="fixed_share_selector_v1_training",
            selector_traces_by_issue=dict(simulation["selector_traces_by_issue"]),
            selection_recommendation_source=False,
        )
        behavior = build_selector_behavior_metrics(selection_review["issue_summaries"])
        choice_distribution = dict(selection_review["period_summary"]["chosen_candidate_counts"])
        max_choice_share = max(
            (float(count) / float(issue_count) for count in choice_distribution.values()),
            default=0.0,
        )
        active_candidate_count = int(sum(1 for count in choice_distribution.values() if int(count) > 0))
        objective = (
            float(selection_review["period_summary"]["chosen_track"]["high_grade_hit_count"]),
            float(selection_review["period_summary"]["chosen_track"]["close_count"]),
            float(selection_review["period_summary"]["chosen_track"]["avg_priority_score"]),
            float(selection_review["period_summary"]["chosen_track"]["right_tail_metrics"]["profit_without_top3_issues"]),
            float(selection_review["period_summary"]["chosen_track"]["total_profit"]),
            float(selection_review["period_summary"]["chosen_track"]["winning_ticket_count"]),
        )
        qualifies = bool(active_candidate_count >= 2 and max_choice_share <= 0.85)
        record = {
            "config": dict(config),
            "selection_track": dict(selection_review["period_summary"]["chosen_track"]),
            "selection_behavior": behavior,
            "active_candidate_count": active_candidate_count,
            "max_choice_share": round(float(max_choice_share), 6),
            "qualifies": qualifies,
            "objective": list(objective),
            "choice_counts": choice_distribution,
            "final_state": dict(simulation["final_state"]),
            "selection_choice_map": dict(simulation["chosen_candidate_by_issue"]),
            "selection_traces": dict(simulation["selector_traces_by_issue"]),
            "weight_trace_rows": list(simulation["weight_trace_rows"]),
        }
        leaderboard.append(record)
        if best_fallback is None or tuple(record["objective"]) > tuple(best_fallback["objective"]):
            best_fallback = record
        if qualifies and (best_qualified is None or tuple(record["objective"]) > tuple(best_qualified["objective"])):
            best_qualified = record

    selected = best_qualified if best_qualified is not None else best_fallback
    assert selected is not None
    sorted_leaderboard = sorted(
        leaderboard,
        key=lambda item: (
            int(item["qualifies"]),
            tuple(item["objective"]),
        ),
        reverse=True,
    )
    return {
        "selector_mode": "fixed_share_selector_v1",
        "training_objective": (
            "high_grade_hit_count -> close_count -> avg_priority_score -> "
            "profit_without_top3 -> total_profit -> winning_ticket_count"
        ),
        "right_tail_guardrail": {
            "min_active_candidate_count": 2,
            "max_choice_share": 0.85,
            "note": "不再用切换次数和持有长度做稳定门槛，只保留基本分布约束避免单候选塌缩。",
        },
        "selected_config": dict(selected["config"]),
        "selection_track": dict(selected["selection_track"]),
        "selection_behavior": dict(selected["selection_behavior"]),
        "selection_choice_counts": dict(selected["choice_counts"]),
        "selection_choice_map": dict(selected["selection_choice_map"]),
        "selection_traces": dict(selected["selection_traces"]),
        "selection_weight_trace_rows": list(selected["weight_trace_rows"]),
        "selection_final_state": dict(selected["final_state"]),
        "selection_active_candidate_count": int(selected["active_candidate_count"]),
        "selection_max_choice_share": round(float(selected["max_choice_share"]), 6),
        "selection_qualified": bool(selected["qualifies"]),
        "leaderboard_top10": [
            {
                "config": dict(item["config"]),
                "selection_track": dict(item["selection_track"]),
                "selection_behavior": dict(item["selection_behavior"]),
                "active_candidate_count": int(item["active_candidate_count"]),
                "max_choice_share": round(float(item["max_choice_share"]), 6),
                "qualifies": bool(item["qualifies"]),
            }
            for item in sorted_leaderboard[:10]
        ],
    }


def build_selector_training_table(
    *,
    reference_issue_summaries: list[dict[str, Any]],
    candidate_rows: list[dict[str, Any]],
    trained_selector_by_issue: dict[str, dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    rows_by_issue = build_rows_by_issue(candidate_rows)
    trained_selector_by_issue = trained_selector_by_issue or {}
    table_rows: list[dict[str, Any]] = []
    for issue_summary in sorted(reference_issue_summaries, key=lambda item: (str(item["phase"]), str(item["issue_id"]))):
        issue_key = make_issue_key(str(issue_summary["phase"]), str(issue_summary["issue_id"]))
        rows = rows_by_issue[issue_key]
        chosen_row = next(row for row in rows if str(row["candidate_id"]) == str(issue_summary["chosen_candidate_id"]))
        row_map = {str(row["candidate_id"]): row for row in rows}
        entity_row = row_map[DEFAULT_SELECTOR_REFERENCE_CANDIDATE_ID]
        candidates_payload: dict[str, Any] = {}
        for candidate_id in STRATEGY_CANDIDATE_IDS:
            row = row_map[candidate_id]
            atom_values = selector_atom_values(row, entity_row) if candidate_id != DEFAULT_SELECTOR_REFERENCE_CANDIDATE_ID else {}
            candidates_payload[candidate_id] = {
                "candidate_id": candidate_id,
                "candidate_label": str(row["candidate_label"]),
                "better_than_chosen_by_profit": bool(strictly_better_profit(row, chosen_row)),
                "better_than_chosen_by_priority": bool(better_by_priority(row, chosen_row)),
                "better_than_chosen_by_prize": bool(strictly_better_prize(row, chosen_row)),
                "front_repeat_count": int(row["front_repeat_count"]),
                "front_clean_release_count": int(row["front_clean_release_count"]),
                "back_singleton_score_summary": dict(row["back_singleton_score_summary"]),
                "tail_structure_state": dict(row["tail_structure_state"]),
                "entity_structure_state": dict(row["entity_structure_state"]),
                "selection_score_log": round(float(row["selection_score_log"]), 6),
                "front_swap_vs_entity": ticket_swap_count(row["ticket_front"], entity_row["ticket_front"]),
                "back_swap_vs_entity": ticket_swap_count(row["ticket_back"], entity_row["ticket_back"]),
                "action_tags": candidate_action_tags(row, chosen_row),
                "selector_atoms_true": sorted([atom_id for atom_id, enabled in atom_values.items() if enabled]),
            }
        table_rows.append(
            {
                "phase": str(issue_summary["phase"]),
                "issue_id": str(issue_summary["issue_id"]),
                "draw_date": str(issue_summary["draw_date"]),
                "chosen_candidate_id": str(issue_summary["chosen_candidate_id"]),
                "oracle_profit_best_candidate_id": str(issue_summary["oracle_profit_best"]["candidate_id"]),
                "oracle_priority_best_candidate_id": str(issue_summary["oracle_priority_best"]["candidate_id"]),
                "oracle_prize_best_candidate_id": str(issue_summary["oracle_prize_best"]["candidate_id"]),
                "failure_type": str(issue_summary["failure_type"]),
                "issue_tags": list(issue_summary["issue_tags"]),
                "trained_selector_trace": dict(trained_selector_by_issue.get(issue_key, {})),
                "candidates": candidates_payload,
            }
        )
    return table_rows


def build_selector_summary_payload(
    *,
    selection_issue_summaries: list[dict[str, Any]],
    trained_selector: dict[str, Any],
) -> dict[str, Any]:
    candidate_stats: dict[str, Any] = {}
    tag_cooccurrence: dict[str, dict[str, int]] = {}
    for candidate_id in STRATEGY_CANDIDATE_IDS:
        profit_best_count = sum(
            1 for item in selection_issue_summaries if str(item["oracle_profit_best"]["candidate_id"]) == candidate_id
        )
        profit_improving_count = sum(
            1
            for item in selection_issue_summaries
            if bool(item["oracle_profit_better"]) and str(item["oracle_profit_best"]["candidate_id"]) == candidate_id
        )
        priority_only_count = sum(
            1
            for item in selection_issue_summaries
            if bool(item["oracle_priority_only_better"]) and str(item["oracle_priority_best"]["candidate_id"]) == candidate_id
        )
        prize_improving_count = sum(
            1
            for item in selection_issue_summaries
            if bool(item["oracle_prize_better"]) and str(item["oracle_prize_best"]["candidate_id"]) == candidate_id
        )
        top_patterns = sorted(
            trained_selector["rule_pool_by_candidate"].get(candidate_id, []),
            key=lambda item: (
                float(item["profit_improving_precision"]),
                int(item["profit_improving_count"]),
                float(item["avg_profit_delta"]),
                int(item["support"]),
            ),
            reverse=True,
        )[:5]
        candidate_stats[candidate_id] = {
            "candidate_label": STRATEGY_LABEL_BY_ID[candidate_id],
            "profit_best_count": int(profit_best_count),
            "profit_improving_count": int(profit_improving_count),
            "priority_only_count": int(priority_only_count),
            "prize_improving_count": int(prize_improving_count),
            "top_condition_patterns": top_patterns,
        }
        tag_counter = Counter()
        for item in selection_issue_summaries:
            if str(item["oracle_profit_best"]["candidate_id"]) == candidate_id:
                tag_counter.update(str(tag) for tag in item["issue_tags"])
        tag_cooccurrence[candidate_id] = dict(tag_counter)

    entity_misselection_issues = [
        item
        for item in selection_issue_summaries
        if bool(item["oracle_profit_better"]) and str(item["chosen_candidate_id"]) == DEFAULT_SELECTOR_REFERENCE_CANDIDATE_ID
    ]
    entity_misselection_oracle_counts = Counter(str(item["oracle_profit_best"]["candidate_id"]) for item in entity_misselection_issues)
    entity_misselection_tag_counts = Counter(tag for item in entity_misselection_issues for tag in item["issue_tags"])
    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "training_reference_candidate_id": DEFAULT_SELECTOR_REFERENCE_CANDIDATE_ID,
        "selection_issue_count": len(selection_issue_summaries),
        "candidate_training_stats": candidate_stats,
        "tag_cooccurrence_with_oracle_profit_best": tag_cooccurrence,
        "entity_structure_first_misselection": {
            "profit_improving_issue_count": len(entity_misselection_issues),
            "oracle_profit_candidate_counts": dict(entity_misselection_oracle_counts),
            "top_issue_tags": dict(entity_misselection_tag_counts.most_common(12)),
        },
        "trained_meta_selector_v1": {
            "selector_mode": trained_selector["selector_mode"],
            "default_candidate_id": trained_selector["default_candidate_id"],
            "rule_pool_size": int(trained_selector["rule_pool_size"]),
            "selected_rule_count": len(trained_selector["selected_rules"]),
            "selected_rules": list(trained_selector["selected_rules"]),
            "selection_track": dict(trained_selector["selection_track"]),
            "selection_choice_counts": dict(trained_selector["selection_choice_counts"]),
        },
    }


def build_selector_summary_markdown(summary_payload: dict[str, Any]) -> str:
    lines = [
        "# Selector 训练汇总",
        "",
        f"- 训练参考策略：{summary_payload['training_reference_candidate_id']}",
        f"- 选择期样本数：{summary_payload['selection_issue_count']}",
        f"- trained_meta_selector_v1 规则数：{summary_payload['trained_meta_selector_v1']['selected_rule_count']}",
        f"- trained_meta_selector_v1 选择期总盈亏：{summary_payload['trained_meta_selector_v1']['selection_track']['total_profit']}",
        "",
        "| 候选 | profit_best_count | profit_improving_count | priority_only_count | prize_improving_count |",
        "|---|---:|---:|---:|---:|",
    ]
    for candidate_id in STRATEGY_CANDIDATE_IDS:
        item = summary_payload["candidate_training_stats"][candidate_id]
        lines.append(
            f"| {candidate_id} | {item['profit_best_count']} | {item['profit_improving_count']} | "
            f"{item['priority_only_count']} | {item['prize_improving_count']} |"
        )

    for candidate_id in ("baseline_window", "tail_structure_first", "clean_release_adjusted"):
        item = summary_payload["candidate_training_stats"][candidate_id]
        lines.extend(
            [
                "",
                f"## {candidate_id}",
                "",
            ]
        )
        if not item["top_condition_patterns"]:
            lines.append("- 暂无满足支持度要求的高价值条件。")
            continue
        for rule in item["top_condition_patterns"]:
            lines.append(
                f"- {rule['rule_id']}：{rule['description']}；support={rule['support']}；"
                f"profit_improving={rule['profit_improving_count']}；avg_profit_delta={rule['avg_profit_delta']}"
            )

    misselection = summary_payload["entity_structure_first_misselection"]
    lines.extend(
        [
            "",
            "## entity_structure_first 误选摘要",
            "",
            f"- 真钱改善误选期数：{misselection['profit_improving_issue_count']}",
            f"- oracle_profit 候选分布：{misselection['oracle_profit_candidate_counts']}",
            f"- 高共现标签：{misselection['top_issue_tags']}",
            "",
            "## trained_meta_selector_v1 规则",
            "",
        ]
    )
    for rule in summary_payload["trained_meta_selector_v1"]["selected_rules"]:
        lines.append(
            f"- {rule['rule_id']} -> {rule['candidate_id']}：{rule['description']}；"
            f"support={rule['support']}；profit_improving={rule['profit_improving_count']}；avg_profit_delta={rule['avg_profit_delta']}"
        )
    lines.append("")
    return "\n".join(lines)


def build_fixed_share_weight_summary_markdown(summary_payload: dict[str, Any]) -> str:
    selection = summary_payload["selection"]
    validation = summary_payload["validation"]
    lines = [
        "# fixed_share_selector_v1",
        "",
        f"- 定位：{summary_payload['positioning']}",
        f"- reward：{summary_payload['reward_description']}",
        f"- 训练目标：{summary_payload['training_objective']}",
        f"- right_tail_guardrail：{summary_payload['right_tail_guardrail']}",
        f"- selected_config：{summary_payload['selected_config']}",
        "",
        "## 选择期",
        "",
        f"- 高等级命中：{selection['chosen_track']['high_grade_hit_count']}",
        f"- close_count：{selection['chosen_track']['close_count']}",
        f"- 平均优先分：{selection['chosen_track']['avg_priority_score']}",
        f"- profit_without_top3：{selection['chosen_track']['right_tail_metrics']['profit_without_top3_issues']}",
        f"- 总盈亏：{selection['chosen_track']['total_profit']}",
        f"- 选择分布：{selection['choice_counts']}",
        f"- needs_review 次数：{selection['needs_review_count']}",
        "",
        "## 验证期",
        "",
        f"- 高等级命中：{validation['chosen_track']['high_grade_hit_count']}",
        f"- close_count：{validation['chosen_track']['close_count']}",
        f"- 平均优先分：{validation['chosen_track']['avg_priority_score']}",
        f"- profit_without_top3：{validation['chosen_track']['right_tail_metrics']['profit_without_top3_issues']}",
        f"- 总盈亏：{validation['chosen_track']['total_profit']}",
        f"- 中奖期数：{validation['chosen_track']['winning_ticket_count']}",
        f"- 选择分布：{validation['choice_counts']}",
        f"- needs_review 次数：{validation['needs_review_count']}",
        f"- needs_review 原因：{validation['needs_review_reason_counts']}",
        "",
        "## 训练期前十配置",
        "",
    ]
    for item in summary_payload["leaderboard_top10"]:
        lines.append(
            f"- {item['config']} | high_grade={item['selection_track']['high_grade_hit_count']} | "
            f"close={item['selection_track']['close_count']} | "
            f"avg_priority={item['selection_track']['avg_priority_score']} | "
            f"profit_without_top3={item['selection_track']['right_tail_metrics']['profit_without_top3_issues']} | "
            f"total={item['selection_track']['total_profit']} | qualifies={item['qualifies']}"
        )
    lines.append("")
    return "\n".join(lines)


def build_selector_validation_compare_payload(
    *,
    fixed_entity_validation: dict[str, Any],
    selector_baseline_validation: dict[str, Any],
    fixed_share_validation: dict[str, Any],
    fixed_share_training: dict[str, Any],
) -> dict[str, Any]:
    def reason_counts(issue_summaries: list[dict[str, Any]]) -> dict[str, int]:
        counter: Counter[str] = Counter()
        for item in issue_summaries:
            trace = dict(item.get("selector_trace", {}))
            for reason in trace.get("needs_review_reasons", []):
                counter.update([str(reason)])
        return dict(counter)

    def pack(period_payload: dict[str, Any], *, label: str) -> dict[str, Any]:
        period_summary = dict(period_payload["period_summary"])
        chosen_track = dict(period_summary["chosen_track"])
        behavior = build_selector_behavior_metrics(period_payload["issue_summaries"])
        return {
            "label": label,
            "strategy_mode": str(period_payload["strategy_mode"]),
            "chosen_track": chosen_track,
            "failure_counts": dict(period_summary["failure_counts"]),
            "choice_counts": dict(period_summary["chosen_candidate_counts"]),
            "behavior": behavior,
            "needs_review_count": int(
                sum(1 for item in period_payload["issue_summaries"] if bool(item.get("selector_trace", {}).get("needs_review")))
            ),
            "needs_review_reason_counts": reason_counts(period_payload["issue_summaries"]),
        }

    tracks = {
        "fixed_entity_structure_first": pack(fixed_entity_validation, label="fixed entity_structure_first"),
        "selector_baseline_v1": pack(selector_baseline_validation, label="selector_baseline_v1"),
        "fixed_share_selector_v1": pack(fixed_share_validation, label="fixed_share_selector_v1"),
    }

    baseline_profit = float(tracks["selector_baseline_v1"]["chosen_track"]["total_profit"])
    fixed_entity_profit = float(tracks["fixed_entity_structure_first"]["chosen_track"]["total_profit"])
    fixed_share_profit = float(tracks["fixed_share_selector_v1"]["chosen_track"]["total_profit"])

    focus_issues: dict[str, Any] = {}
    period_map = {
        "fixed_entity_structure_first": fixed_entity_validation,
        "selector_baseline_v1": selector_baseline_validation,
        "fixed_share_selector_v1": fixed_share_validation,
    }
    for issue_id in FOCUS_VALIDATION_ISSUES:
        focus_payload: dict[str, Any] = {}
        for key, period_payload in period_map.items():
            issue_summary = next(
                (item for item in period_payload["issue_summaries"] if str(item["issue_id"]) == str(issue_id)),
                None,
            )
            if issue_summary is None:
                continue
            trace = dict(issue_summary.get("selector_trace", {}))
            caught = bool(
                str(issue_summary["chosen_candidate_id"]) == str(issue_summary["oracle_profit_best"]["candidate_id"])
                and bool(issue_summary["oracle_profit_better"])
            )
            miss_reason = (
                "caught"
                if caught
                else "priority_error"
                if bool(issue_summary["oracle_profit_better"])
                else "coverage_gap"
            )
            focus_payload[key] = {
                "selected_candidate_id": str(issue_summary["chosen_candidate_id"]),
                "ticket_profit": round(float(issue_summary["chosen_ticket_profit"]), 6),
                "oracle_profit_best_candidate_id": str(issue_summary["oracle_profit_best"]["candidate_id"]),
                "oracle_profit_gap": round(float(issue_summary["oracle_profit_gap"]), 6),
                "failure_type": str(issue_summary["failure_type"]),
                "needs_review": bool(trace.get("needs_review")),
                "needs_review_reasons": list(trace.get("needs_review_reasons", [])),
                "baseline_candidate_id": trace.get("baseline_candidate_id"),
                "caught": caught,
                "miss_reason": miss_reason,
            }
        focus_issues[str(issue_id)] = focus_payload

    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "positioning": "默认自动执行层 / 右尾保护 challenger；不是最终人工审查替代层。",
        "training_mode": "selection_only_then_validation_freeze",
        "fixed_share_selected_config": dict(fixed_share_training["selected_config"]),
        "tracks": tracks,
        "delta_vs_fixed_entity": {
            "total_profit": round(fixed_share_profit - fixed_entity_profit, 6),
            "winning_ticket_count": int(
                tracks["fixed_share_selector_v1"]["chosen_track"]["winning_ticket_count"]
                - tracks["fixed_entity_structure_first"]["chosen_track"]["winning_ticket_count"]
            ),
            "profit_without_top3": round(
                float(tracks["fixed_share_selector_v1"]["chosen_track"]["right_tail_metrics"]["profit_without_top3_issues"])
                - float(tracks["fixed_entity_structure_first"]["chosen_track"]["right_tail_metrics"]["profit_without_top3_issues"]),
                6,
            ),
        },
        "delta_vs_selector_baseline_v1": {
            "total_profit": round(fixed_share_profit - baseline_profit, 6),
            "winning_ticket_count": int(
                tracks["fixed_share_selector_v1"]["chosen_track"]["winning_ticket_count"]
                - tracks["selector_baseline_v1"]["chosen_track"]["winning_ticket_count"]
            ),
            "profit_without_top3": round(
                float(tracks["fixed_share_selector_v1"]["chosen_track"]["right_tail_metrics"]["profit_without_top3_issues"])
                - float(tracks["selector_baseline_v1"]["chosen_track"]["right_tail_metrics"]["profit_without_top3_issues"]),
                6,
            ),
        },
        "focus_issues": focus_issues,
    }


def build_selector_validation_compare_markdown(compare_payload: dict[str, Any]) -> str:
    lines = [
        "# Selector Validation Compare",
        "",
        f"- 定位：{compare_payload['positioning']}",
        f"- 训练/验证口径：{compare_payload['training_mode']}",
        f"- fixed_share selected_config：{compare_payload['fixed_share_selected_config']}",
        "",
        "| track | high_grade | close | avg_priority | profit_without_top3 | total_profit | needs_review |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for key in ("fixed_entity_structure_first", "selector_baseline_v1", "fixed_share_selector_v1"):
        item = compare_payload["tracks"][key]
        lines.append(
            f"| {key} | {item['chosen_track']['high_grade_hit_count']} | "
            f"{item['chosen_track']['close_count']} | {item['chosen_track']['avg_priority_score']} | "
            f"{item['chosen_track']['right_tail_metrics']['profit_without_top3_issues']} | "
            f"{item['chosen_track']['total_profit']} | {item['needs_review_count']} |"
        )
    lines.extend(
        [
            "",
            f"- fixed_share vs fixed entity：{compare_payload['delta_vs_fixed_entity']}",
            f"- fixed_share vs selector_baseline_v1：{compare_payload['delta_vs_selector_baseline_v1']}",
            "",
            "## Focus Issues",
            "",
        ]
    )
    for issue_id in FOCUS_VALIDATION_ISSUES:
        issue_payload = compare_payload["focus_issues"].get(issue_id, {})
        lines.extend([f"### {issue_id}", ""])
        for key in ("fixed_entity_structure_first", "selector_baseline_v1", "fixed_share_selector_v1"):
            item = issue_payload.get(key)
            if item is None:
                lines.append(f"- {key}: not_available")
                continue
            lines.append(
                f"- {key}: 选中 {item['selected_candidate_id']} | oracle_profit={item['oracle_profit_best_candidate_id']} | "
                f"profit_gap={item['oracle_profit_gap']} | caught={item['caught']} | miss_reason={item['miss_reason']} | "
                f"needs_review={item['needs_review']} {item['needs_review_reasons']}"
            )
        lines.append("")
    return "\n".join(lines)


def build_selector_review_risk_payload(*, validation_review: dict[str, Any]) -> dict[str, Any]:
    risk_rows: list[dict[str, Any]] = []
    reason_counter: Counter[str] = Counter()
    focus_coverage: dict[str, Any] = {}
    for issue in sorted(validation_review["issue_summaries"], key=lambda item: str(item["issue_id"])):
        trace = dict(issue.get("selector_trace", {}))
        reasons = list(trace.get("review_reasons", trace.get("needs_review_reasons", [])))
        if reasons:
            reason_counter.update(str(reason) for reason in reasons)
            is_profit_miss = str(issue["failure_type"]) == "prediction_layer_failure_profit_improving"
            is_priority_only = str(issue["failure_type"]) == "prediction_layer_failure_priority_only"
            risk_rows.append(
                {
                    "phase": str(issue["phase"]),
                    "issue_id": str(issue["issue_id"]),
                    "draw_date": str(issue["draw_date"]),
                    "selected_candidate_id": str(issue["chosen_candidate_id"]),
                    "oracle_profit_best_candidate_id": str(issue["oracle_profit_best"]["candidate_id"]),
                    "failure_type": str(issue["failure_type"]),
                    "oracle_profit_gap": round(float(issue["oracle_profit_gap"]), 6),
                    "review_reasons": reasons,
                    "soft_review_reasons": list(trace.get("soft_review_reasons", [])),
                    "is_profit_miss": bool(is_profit_miss),
                    "is_priority_only": bool(is_priority_only),
                    "is_false_positive": bool(not is_profit_miss),
                    "clean_release_vs_baseline_conflict": dict(trace.get("clean_release_vs_baseline_conflict", {})),
                }
            )
    risk_issue_ids = {str(item["issue_id"]) for item in risk_rows}
    for focus_issue_id in FOCUS_VALIDATION_ISSUES:
        issue = next(
            (item for item in validation_review["issue_summaries"] if str(item["issue_id"]) == str(focus_issue_id)),
            None,
        )
        if issue is None:
            focus_coverage[str(focus_issue_id)] = {"available": False}
            continue
        focus_coverage[str(focus_issue_id)] = {
            "available": True,
            "triggered": str(focus_issue_id) in risk_issue_ids,
            "selected_candidate_id": str(issue["chosen_candidate_id"]),
            "oracle_profit_best_candidate_id": str(issue["oracle_profit_best"]["candidate_id"]),
            "failure_type": str(issue["failure_type"]),
            "oracle_profit_gap": round(float(issue["oracle_profit_gap"]), 6),
            "review_reasons": list(issue.get("selector_trace", {}).get("review_reasons", [])),
        }

    profit_miss_count = sum(1 for item in risk_rows if bool(item["is_profit_miss"]))
    false_positive_count = sum(1 for item in risk_rows if bool(item["is_false_positive"]))
    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "selector_mode": str(validation_review["strategy_mode"]),
        "period": {
            "phase": str(validation_review["phase"]),
            "start": str(validation_review["period_start"]),
            "end": str(validation_review["period_end"]),
        },
        "rule_scope": "review flag only; chosen candidate is unchanged",
        "needs_review_count": len(risk_rows),
        "needs_review_profit_miss_caught": int(profit_miss_count),
        "needs_review_false_positive_count": int(false_positive_count),
        "needs_review_priority_only_count": int(sum(1 for item in risk_rows if bool(item["is_priority_only"]))),
        "reason_counts": dict(reason_counter),
        "focus_coverage": focus_coverage,
        "risk_rows": risk_rows,
    }


def build_selector_review_risk_markdown(payload: dict[str, Any]) -> str:
    lines = [
        "# Selector Review Risk",
        "",
        f"- selector_mode：{payload['selector_mode']}",
        f"- 区间：{payload['period']['start']} ~ {payload['period']['end']}",
        f"- 规则范围：{payload['rule_scope']}",
        f"- needs_review_count：{payload['needs_review_count']}",
        f"- needs_review_profit_miss_caught：{payload['needs_review_profit_miss_caught']}",
        f"- needs_review_false_positive_count：{payload['needs_review_false_positive_count']}",
        f"- needs_review_priority_only_count：{payload['needs_review_priority_only_count']}",
        f"- reason_counts：{payload['reason_counts']}",
        "",
        "## Focus Coverage",
        "",
    ]
    for issue_id in FOCUS_VALIDATION_ISSUES:
        item = payload["focus_coverage"].get(issue_id, {})
        lines.append(
            f"- {issue_id}: triggered={item.get('triggered')} | selected={item.get('selected_candidate_id')} | "
            f"oracle_profit={item.get('oracle_profit_best_candidate_id')} | failure={item.get('failure_type')} | "
            f"reasons={item.get('review_reasons', [])}"
        )
    lines.extend(
        [
            "",
            "## Triggered Issues",
            "",
            "| issue | selected | oracle_profit | failure_type | profit_gap | reasons | false_positive |",
            "|---|---|---|---|---:|---|---|",
        ]
    )
    for item in payload["risk_rows"]:
        lines.append(
            f"| {item['issue_id']} | {item['selected_candidate_id']} | {item['oracle_profit_best_candidate_id']} | "
            f"{item['failure_type']} | {item['oracle_profit_gap']} | {','.join(item['review_reasons'])} | "
            f"{item['is_false_positive']} |"
        )
    lines.append("")
    return "\n".join(lines)


def infer_selector_lesson(
    sample: dict[str, Any],
    active_issue_summary: dict[str, Any] | None,
) -> str:
    if str(sample["failure_type"]) == "prediction_layer_failure_profit_improving":
        oracle_candidate_id = str(sample["oracle_profit_best"]["candidate_id"])
        base_text = (
            f"这期应从 {sample['chosen_candidate_id']} 切到 {oracle_candidate_id}，"
            f"因为真钱回款改善 {sample['oracle_profit_gap']}。"
        )
    elif str(sample["failure_type"]) == "prediction_layer_failure_prize_improving":
        oracle_candidate_id = str(sample["oracle_prize_best"]["candidate_id"])
        base_text = f"这期奖级更优方向是 {oracle_candidate_id}，应优先复核该切换。"
    elif str(sample["failure_type"]) == "prediction_layer_failure_priority_only":
        oracle_candidate_id = str(sample["oracle_priority_best"]["candidate_id"])
        base_text = (
            f"这期 {oracle_candidate_id} 只是优先分更高，但真钱没有改善，"
            "不能直接当成真钱策略升级。"
        )
    else:
        base_text = "这期候选池里没有真钱更优方向，主要是信号层问题，不是 selector 漏选。"
    if active_issue_summary is None:
        return base_text
    trace = dict(active_issue_summary.get("selector_trace", {}))
    selected_candidate_id = str(active_issue_summary["chosen_candidate_id"])
    if str(trace.get("selected_rule_id") or ""):
        return (
            f"{base_text} 当前 trained_meta_selector_v1 选择了 {selected_candidate_id}，"
            f"触发规则 {trace['selected_rule_id']}。"
        )
    return f"{base_text} 当前 trained_meta_selector_v1 保留 {selected_candidate_id}。"


def pick_review_samples(
    issue_summaries: list[dict[str, Any]],
    *,
    seed: int,
    max_samples: int,
) -> list[dict[str, Any]]:
    selected: dict[str, dict[str, Any]] = {}

    def add_items(category: str, items: list[dict[str, Any]], limit: int) -> None:
        for item in items[:limit]:
            key = str(item["issue_id"])
            if key not in selected:
                copied = dict(item)
                copied["sample_category"] = category
                selected[key] = copied

    profit_improving = [
        item for item in issue_summaries if str(item["failure_type"]) == "prediction_layer_failure_profit_improving"
    ]
    prize_improving = [
        item for item in issue_summaries if str(item["failure_type"]) == "prediction_layer_failure_prize_improving"
    ]
    priority_only = [
        item for item in issue_summaries if str(item["failure_type"]) == "prediction_layer_failure_priority_only"
    ]
    signal_failures = [item for item in issue_summaries if str(item["failure_type"]) == "signal_layer_failure"]
    successes = [item for item in issue_summaries if bool(item["chosen_is_winning"]) or bool(item["chosen_is_close"])]

    add_items("真钱改善样本", sorted(profit_improving, key=lambda x: float(x["oracle_profit_gap"]), reverse=True), 5)
    add_items("奖级改善样本", sorted(prize_improving, key=lambda x: float(x["oracle_prize_gap"]), reverse=True), 5)
    add_items(
        "优先分改善但回款不变样本",
        sorted(priority_only, key=lambda x: float(x["oracle_priority_gap"]), reverse=True),
        8,
    )
    add_items("当前策略成功或接近样本", sorted(successes, key=lambda x: float(x["chosen_priority_score"]), reverse=True), 4)
    add_items("信号层无更优候选样本", signal_failures, 4)

    remaining = [item for item in issue_summaries if str(item["issue_id"]) not in selected]
    rng = random.Random(int(seed))
    rng.shuffle(remaining)
    add_items("随机校准样本", remaining, 4)
    return list(selected.values())[: max(1, int(max_samples))]


def markdown_ticket(front: list[int], back: list[int]) -> str:
    return f"{' '.join(f'{int(n):02d}' for n in front)} + {' '.join(f'{int(n):02d}' for n in back)}"


def build_phase_markdown_lines(phase_payload: dict[str, Any], *, title: str) -> list[str]:
    chosen = phase_payload["period_summary"]["chosen_track"]
    lines = [
        f"## {title}",
        "",
        f"- 区间：{phase_payload['period_start']} 至 {phase_payload['period_end']}",
        f"- 当前策略模式：{phase_payload['strategy_mode']}",
        f"- 当前策略标识：{phase_payload['chosen_strategy_id']}",
        f"- 当前策略总盈亏：{chosen['total_profit']}",
        f"- 当前策略中奖期数：{chosen['winning_ticket_count']}",
        f"- 当前策略高等级命中：{chosen['high_grade_hit_count']}",
        f"- 当前策略 close_count：{chosen['close_count']}",
        f"- 当前策略候选分布：{phase_payload['period_summary']['chosen_candidate_counts']}",
        f"- oracle_profit_best 总盈亏：{phase_payload['synthetic_summary']['oracle_profit_best']['total_profit']}",
        f"- oracle_priority_best 总盈亏：{phase_payload['synthetic_summary']['oracle_priority_best']['total_profit']}",
        f"- profit_improving：{phase_payload['period_summary']['failure_counts'].get('prediction_layer_failure_profit_improving', 0)}",
        f"- prize_improving：{phase_payload['period_summary']['failure_counts'].get('prediction_layer_failure_prize_improving', 0)}",
        f"- priority_only：{phase_payload['period_summary']['failure_counts'].get('prediction_layer_failure_priority_only', 0)}",
        f"- signal_layer_failure：{phase_payload['period_summary']['failure_counts'].get('signal_layer_failure', 0)}",
        "",
        "| 候选 | 总盈亏 | profit_without_top3 | 中奖期数 | 高等级 | close | 平均优先分 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for candidate_id in [item["candidate_id"] for item in STRATEGY_VARIANTS]:
        row = phase_payload["candidate_summary"][candidate_id]
        lines.append(
            f"| {candidate_id} | {row['total_profit']} | {row['right_tail_metrics']['profit_without_top3_issues']} | "
            f"{row['winning_ticket_count']} | {row['high_grade_hit_count']} | {row['close_count']} | {row['avg_priority_score']} |"
        )

    lines.extend(
        [
            "",
            "| 合成轨道 | 总盈亏 | profit_without_top3 | 中奖期数 | 高等级 | close | 平均优先分 |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for track_id in ("oracle_profit_best", "oracle_priority_best", "oracle_prize_best"):
        row = phase_payload["synthetic_summary"][track_id]
        lines.append(
            f"| {track_id} | {row['total_profit']} | {row['right_tail_metrics']['profit_without_top3_issues']} | "
            f"{row['winning_ticket_count']} | {row['high_grade_hit_count']} | {row['close_count']} | {row['avg_priority_score']} |"
        )

    if phase_payload.get("selection_recommendations"):
        rec = phase_payload["selection_recommendations"]
        lines.extend(
            [
                "",
                "- 选择期建议：",
                f"  best_profit_candidate_id = {rec['best_profit_candidate_id']}",
                f"  best_high_grade_candidate_id = {rec['best_high_grade_candidate_id']}",
                f"  best_right_tail_candidate_id = {rec['best_right_tail_candidate_id']}",
                f"  best_priority_candidate_id = {rec['best_priority_candidate_id']}",
            ]
        )

    top_profit_samples = [
        item
        for item in phase_payload["issue_summaries"]
        if str(item["failure_type"]) == "prediction_layer_failure_profit_improving"
    ]
    if top_profit_samples:
        lines.extend(
            [
                "",
                "### 真钱改善重点样本",
                "",
                "| 期号 | 当前策略 | oracle_profit_best | 回款差 | 标签 |",
                "|---|---|---|---:|---|",
            ]
        )
        for item in sorted(top_profit_samples, key=lambda x: float(x["oracle_profit_gap"]), reverse=True)[:10]:
            lines.append(
                f"| {item['issue_id']} | {markdown_ticket(item['chosen_front'], item['chosen_back'])} | "
                f"{item['oracle_profit_best']['candidate_id']} {markdown_ticket(item['oracle_profit_best']['ticket_front'], item['oracle_profit_best']['ticket_back'])} | "
                f"{item['oracle_profit_gap']} | {','.join(item['issue_tags'])} |"
            )
    lines.append("")
    return lines


def build_strategy_report(
    *,
    payload: dict[str, Any],
    policy_check: dict[str, Any],
) -> str:
    lines = [
        "# 策略审查报告",
        "",
        f"- 生成时间：{payload['created_at']}",
        f"- 工作模式：{payload['workflow_mode']}",
        f"- selector_mode：{payload['meta_selector_interface']['selector_mode']}",
        f"- primary_objective：{payload['meta_selector_interface'].get('primary_objective', 'unknown')}",
        f"- 报告状态：{policy_check['report_status']}",
        f"- 基座窗口：{'+'.join(payload['base_window_keys'])}",
        f"- policy_check：{policy_check['window_policy_note']}",
        f"- research_gate：{policy_check.get('research_gate_note', '')}",
        f"- 历史一等奖排除：{policy_check['historical_first_prize_exclusion_policy']}",
        "",
    ]

    trained_selector = payload.get("trained_meta_selector_v1")
    if trained_selector:
        lines.extend(
            [
                f"- trained_meta_selector_v1 规则数：{len(trained_selector['selected_rules'])}",
                f"- trained_meta_selector_v1 选择期总盈亏：{trained_selector['selection_track']['total_profit']}",
                f"- trained_meta_selector_v1 选择期候选分布：{trained_selector['selection_choice_counts']}",
                "",
            ]
        )

    if payload["workflow_mode"] == "selection_validation":
        lines.extend(build_phase_markdown_lines(payload["selection"], title="选择期"))
        lines.extend(build_phase_markdown_lines(payload["validation"], title="验证期"))
        if payload.get("selector_validation_compare"):
            compare_payload = payload["selector_validation_compare"]
            lines.extend(
                [
                    "## Right-Tail Compare",
                    "",
                    f"- fixed_share vs fixed entity：{compare_payload['delta_vs_fixed_entity']}",
                    f"- fixed_share vs selector_baseline_v1：{compare_payload['delta_vs_selector_baseline_v1']}",
                    "",
                ]
            )
    else:
        lines.extend(build_phase_markdown_lines(payload["single"], title="单阶段回放"))
    return "\n".join(lines)


def build_review_pack_markdown(
    *,
    samples: list[dict[str, Any]],
    rows_by_phase_issue: dict[str, list[dict[str, Any]]],
) -> str:
    lines = ["# 策略审查样本包", ""]
    for sample in samples:
        issue_key = f"{sample['phase']}::{sample['issue_id']}"
        rows = sorted(rows_by_phase_issue[issue_key], key=lambda row: str(row["candidate_id"]))
        truth_front = rows[0]["truth_front"]
        truth_back = rows[0]["truth_back"]
        lines.extend(
            [
                f"## {sample['phase']} {sample['issue_id']} - {sample['sample_category']}",
                "",
                f"- 开奖日期：{sample['draw_date']}",
                f"- 真实结果：{markdown_ticket(truth_front, truth_back)}",
                f"- 当前策略：{markdown_ticket(sample['chosen_front'], sample['chosen_back'])}，命中 {sample['chosen_front_hits']}+{sample['chosen_back_hits']}，盈亏 {sample['chosen_ticket_profit']}",
                f"- oracle_profit_best：{sample['oracle_profit_best']['candidate_id']} {markdown_ticket(sample['oracle_profit_best']['ticket_front'], sample['oracle_profit_best']['ticket_back'])}，命中 {sample['oracle_profit_best']['front_hits']}+{sample['oracle_profit_best']['back_hits']}，盈亏 {sample['oracle_profit_best']['ticket_profit']}",
                f"- oracle_priority_best：{sample['oracle_priority_best']['candidate_id']} {markdown_ticket(sample['oracle_priority_best']['ticket_front'], sample['oracle_priority_best']['ticket_back'])}，命中 {sample['oracle_priority_best']['front_hits']}+{sample['oracle_priority_best']['back_hits']}，优先分 {sample['oracle_priority_best']['priority_score']}",
                f"- failure_type：{sample['failure_type']}",
                f"- 标签：{','.join(sample['issue_tags']) if sample['issue_tags'] else '无'}",
                f"- selector 结论：{sample.get('selector_lesson', '未生成')}",
                f"- oracle_profit 对当前策略的差异：前区 +{sample['oracle_profit_comparison']['front_added_vs_chosen']} -{sample['oracle_profit_comparison']['front_removed_vs_chosen']}；后区 +{sample['oracle_profit_comparison']['back_added_vs_chosen']} -{sample['oracle_profit_comparison']['back_removed_vs_chosen']}；动作 {','.join(sample['oracle_profit_comparison']['changed_action_families']) or '无'}",
                f"- oracle_priority 对当前策略的差异：前区 +{sample['oracle_priority_comparison']['front_added_vs_chosen']} -{sample['oracle_priority_comparison']['front_removed_vs_chosen']}；后区 +{sample['oracle_priority_comparison']['back_added_vs_chosen']} -{sample['oracle_priority_comparison']['back_removed_vs_chosen']}；动作 {','.join(sample['oracle_priority_comparison']['changed_action_families']) or '无'}",
                "",
                "| selector | 结果 |",
                "|---|---|",
            ]
        )
        trace_rows = [
            ("active_selector", dict(sample.get("active_selector_trace", {}))),
            ("selector_baseline_v1", dict(sample.get("selector_baseline_trace", {}))),
            ("trained_meta_selector_v1", dict(sample.get("trained_selector_trace", {}))),
            ("fixed_share_selector_v1", dict(sample.get("fixed_share_selector_trace", {}))),
        ]
        for trace_name, selector_trace in trace_rows:
            if not selector_trace:
                lines.append(f"| {trace_name} | 无 trace |")
                continue
            selected_candidate_id = selector_trace.get("selected_candidate_id") or "无"
            selected_rule_id = selector_trace.get("selected_rule_id") or "无"
            needs_review = selector_trace.get("needs_review")
            needs_review_text = ""
            if needs_review is not None:
                needs_review_text = (
                    f"；needs_review={needs_review} {selector_trace.get('needs_review_reasons', [])}"
                )
            lines.append(
                f"| {trace_name} | 选择 {selected_candidate_id}；规则 {selected_rule_id}{needs_review_text} |"
            )
        lines.append("")
        lines.extend(
            [
                "| 候选 | 票 | 命中 | 奖级 | 盈亏 | 优先分 | front_repeat | clean_release | back_singleton_mean |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for row in rows:
            lines.append(
                f"| {row['candidate_id']} | {markdown_ticket(row['ticket_front'], row['ticket_back'])} | "
                f"{row['front_hits']}+{row['back_hits']} | {row['prize_level']} | {row['ticket_profit']} | "
                f"{row['priority_score']} | {row['front_repeat_count']} | {row['front_clean_release_count']} | "
                f"{row['back_singleton_score_summary']['mean']} |"
            )
        lines.append("")
    return "\n".join(lines)


def build_period_candidate_rows(
    *,
    phase: str,
    start_date: str,
    end_date: str,
    base_windows: list[str],
    base_tail_feature_keys: list[str],
    base_entity_feature_keys: list[str],
    source_hash: str,
    draws,
    draw_dates,
    pair_cfg: dict[str, Any],
    front_cfg: dict[str, Any],
    back_weight: float,
    cache_root: Path,
) -> list[dict[str, Any]]:
    entity_selector_path = cache_root / "static_selector_entity_v1.npz"
    entity_selector = build_entity_selector(entity_selector_path)
    entity_cache_path = cache_root / (
        f"{phase}_entity_"
        + entity_cache_digest(
            source_hash,
            str(draws[-1].issue_id),
            str(start_date),
            str(end_date),
            base_windows,
            base_tail_feature_keys,
            pair_cfg,
            front_cfg,
        )
        + ".npz"
    )
    entity_cache = build_entity_cache(
        draws=draws,
        draw_dates=draw_dates,
        selector=entity_selector,
        base_windows=base_windows,
        pair_cfg=pair_cfg,
        front_cfg=front_cfg,
        period_start=iso_date(start_date),
        period_end=iso_date(end_date),
        cache_path=entity_cache_path,
    )

    aux_cache_path = cache_root / (
        f"{phase}_aux_"
        + aux_cache_digest(
            source_hash=source_hash,
            latest_issue=str(draws[-1].issue_id),
            period_start=str(start_date),
            period_end=str(end_date),
            base_windows=base_windows,
        )
        + ".npz"
    )
    aux_cache = build_review_aux_cache(
        draws=draws,
        draw_dates=draw_dates,
        base_windows=base_windows,
        period_start=iso_date(start_date),
        period_end=iso_date(end_date),
        cache_path=aux_cache_path,
    )

    front_masks = numbers_to_mask_batch(entity_selector["fronts"]).astype(np.uint64)
    pair_masks = numbers_to_mask_batch(PAIR_ARRAY).astype(np.uint64)
    tail_flags = base_tail_flags(base_tail_feature_keys)
    entity_flags = base_entity_flags(base_entity_feature_keys)

    candidate_rows: list[dict[str, Any]] = []
    issue_count = int(entity_cache["truth_fronts"].shape[0])
    for row_index in range(issue_count):
        truth_front = tuple(int(value) for value in entity_cache["truth_fronts"][row_index].tolist())
        truth_back = tuple(int(value) for value in entity_cache["truth_backs"][row_index].tolist())
        for candidate in STRATEGY_VARIANTS:
            selection = score_candidate(
                row_index=row_index,
                variant=candidate,
                entity_cache=entity_cache,
                entity_selector=entity_selector,
                aux_cache=aux_cache,
                front_masks=front_masks,
                pair_masks=pair_masks,
                tail_flags=tail_flags,
                entity_flags=entity_flags,
                back_weight=float(back_weight),
            )
            diagnostics = build_candidate_diagnostics(
                row_index=row_index,
                front_index=int(selection["front_index"]),
                pair_index=int(selection["pair_index"]),
                entity_selector=entity_selector,
                aux_cache=aux_cache,
                front_masks=front_masks,
                pair_masks=pair_masks,
            )
            candidate_rows.append(
                evaluate_ticket(
                    phase=phase,
                    issue_id=str(entity_cache["issue_ids"][row_index]),
                    draw_date=str(entity_cache["draw_date_strs"][row_index]),
                    candidate=candidate,
                    selection=selection,
                    diagnostics=diagnostics,
                    truth_front=truth_front,
                    truth_back=truth_back,
                    prize_level_table=entity_cache["prize_level_tables"][row_index],
                    payout_table=entity_cache["payout_tables"][row_index],
                    chosen_strategy_id=DEFAULT_SELECTOR_REFERENCE_CANDIDATE_ID,
                )
            )

    return candidate_rows


def build_period_review_from_candidate_rows(
    *,
    phase: str,
    start_date: str,
    end_date: str,
    candidate_rows: list[dict[str, Any]],
    chosen_candidate_by_issue: dict[str, str],
    strategy_mode: str,
    strategy_label: str,
    selector_traces_by_issue: dict[str, dict[str, Any]] | None = None,
    selection_recommendation_source: bool = False,
) -> dict[str, Any]:
    issue_summaries, synthetic_tracks = build_issue_summaries(
        candidate_rows=candidate_rows,
        chosen_candidate_by_issue=chosen_candidate_by_issue,
        selector_traces_by_issue=selector_traces_by_issue,
    )
    candidate_summary = {
        candidate_id: summarize_track(
            [row for row in candidate_rows if str(row["candidate_id"]) == candidate_id],
            track_id=candidate_id,
            track_label=next(item["label"] for item in STRATEGY_VARIANTS if str(item["candidate_id"]) == candidate_id),
        )
        for candidate_id in STRATEGY_CANDIDATE_IDS
    }
    synthetic_summary = {
        track_id: summarize_track(rows, track_id=track_id, track_label=track_id)
        for track_id, rows in synthetic_tracks.items()
        if track_id != "chosen_track"
    }
    chosen_rows = synthetic_tracks["chosen_track"]
    period_summary = build_period_summary(issue_summaries=issue_summaries, chosen_rows=chosen_rows)

    return {
        "phase": phase,
        "period_start": str(start_date),
        "period_end": str(end_date),
        "strategy_mode": str(strategy_mode),
        "chosen_strategy_id": str(strategy_label),
        "candidate_rows": candidate_rows,
        "candidate_summary": candidate_summary,
        "issue_summaries": issue_summaries,
        "synthetic_summary": synthetic_summary,
        "period_summary": period_summary,
        "selection_recommendations": selection_recommendations(candidate_summary)
        if phase == "selection" and selection_recommendation_source
        else None,
        "selector_choice_counts": dict(Counter(str(item["chosen_candidate_id"]) for item in issue_summaries)),
    }


def run_period_review(
    *,
    phase: str,
    start_date: str,
    end_date: str,
    base_windows: list[str],
    base_tail_feature_keys: list[str],
    base_entity_feature_keys: list[str],
    source_hash: str,
    draws,
    draw_dates,
    pair_cfg: dict[str, Any],
    front_cfg: dict[str, Any],
    chosen_strategy_id: str,
    back_weight: float,
    cache_root: Path,
) -> dict[str, Any]:
    candidate_rows = build_period_candidate_rows(
        phase=phase,
        start_date=start_date,
        end_date=end_date,
        base_windows=base_windows,
        base_tail_feature_keys=base_tail_feature_keys,
        base_entity_feature_keys=base_entity_feature_keys,
        source_hash=source_hash,
        draws=draws,
        draw_dates=draw_dates,
        pair_cfg=pair_cfg,
        front_cfg=front_cfg,
        back_weight=back_weight,
        cache_root=cache_root,
    )
    chosen_candidate_by_issue = {
        make_issue_key(str(row["phase"]), str(row["issue_id"])): str(chosen_strategy_id)
        for row in candidate_rows
    }
    return build_period_review_from_candidate_rows(
        phase=phase,
        start_date=start_date,
        end_date=end_date,
        candidate_rows=candidate_rows,
        chosen_candidate_by_issue=chosen_candidate_by_issue,
        strategy_mode="fixed_strategy",
        strategy_label=str(chosen_strategy_id),
        selection_recommendation_source=True,
    )


def build_review_payload(args: argparse.Namespace) -> dict[str, Any]:
    config = AppConfig(ROOT_DIR)
    paths = PathManager(config)
    paths.ensure_dirs()
    setup_logging(paths.logs_dir, level=str(config.get("app.log_level", "INFO")))

    base_selection = load_entity_base_selection(Path(args.base_report))
    base_windows = list(base_selection["window_keys"])
    base_tail_feature_keys = list(base_selection["base_tail_feature_keys"])
    base_entity_feature_keys = list(base_selection["base_entity_feature_keys"])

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
    policy_check = build_policy_check_v2(base_windows=base_windows, rules_path=ROOT_DIR / "规则书.txt")

    cache_root = paths.processed_dir / "strategy_review"
    cache_root.mkdir(parents=True, exist_ok=True)
    reports_dir = paths.reports_dir / "strategy_review"
    reports_dir.mkdir(parents=True, exist_ok=True)
    selector_baseline_path = reports_dir / SELECTOR_BASELINE_FILE
    selector_baseline_md_path = reports_dir / SELECTOR_BASELINE_MD_FILE

    payload: dict[str, Any] = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "workflow_mode": str(args.workflow),
        "source_file": str(source_file),
        "source_hash": source_hash,
        "source_issue_count": len(draws),
        "source_latest_issue": str(draws[-1].issue_id),
        "source_latest_draw_date": str(draws[-1].draw_date),
        "base_report": str(base_selection["report_path"]),
        "base_window_keys": base_windows,
        "base_tail_feature_keys": base_tail_feature_keys,
        "base_entity_combo_id": str(base_selection["base_entity_combo_id"]),
        "base_entity_feature_keys": base_entity_feature_keys,
        "candidate_ids": [str(item["candidate_id"]) for item in STRATEGY_VARIANTS],
        "ranking_rule": {
            "priority_best": "front_hits > back_hits > prize > revenue",
            "profit_best": "ticket_profit > ticket_revenue > prize > priority",
            "prize_best": "prize_level > ticket_profit > priority",
            "high_grade_threshold": "4+1",
            "close_threshold": "4+0 or 3+2 and above",
            "priority_order": list(HIGH),
        },
        "policy_check": policy_check,
        "meta_selector_interface": {
            "selector_mode": str(args.selector_mode),
            "implemented_modes": ["fixed_strategy", "trained_meta_selector_v1", "fixed_share_selector_v1"],
            "planned_modes": [],
            "primary_objective": "right_tail_capture",
            "execution_forms": ["1注", "5注", "10注", "小胆拖"],
            "stability_override_removed": True,
            "note": "selector 只允许在既有 7 个候选里选 1 个；fixed_share_selector_v1 是默认自动执行层 / 右尾保护 challenger，不替代人工审查层。",
            "needs_review_flag": "只在权重过近、低置信或右尾冲突未放行时置 true，供后续人工/Codex 审查层使用。",
        },
    }

    if str(args.workflow) == "single":
        if str(args.selector_mode) in {"trained_meta_selector_v1", "fixed_share_selector_v1"}:
            raise SystemExit(f"{args.selector_mode} requires --workflow selection_validation")
        single_candidate_rows = build_period_candidate_rows(
            phase="single",
            start_date=str(args.start),
            end_date=str(args.end),
            base_windows=base_windows,
            base_tail_feature_keys=base_tail_feature_keys,
            base_entity_feature_keys=base_entity_feature_keys,
            source_hash=source_hash,
            draws=draws,
            draw_dates=draw_dates,
            pair_cfg=pair_cfg,
            front_cfg=front_cfg,
            back_weight=float(args.back_weight),
            cache_root=cache_root,
        )
        single_chosen_map = {
            make_issue_key(str(row["phase"]), str(row["issue_id"])): str(args.chosen_strategy)
            for row in single_candidate_rows
        }
        single = build_period_review_from_candidate_rows(
            phase="single",
            start_date=str(args.start),
            end_date=str(args.end),
            candidate_rows=single_candidate_rows,
            chosen_candidate_by_issue=single_chosen_map,
            strategy_mode="fixed_strategy",
            strategy_label=str(args.chosen_strategy),
            selection_recommendation_source=False,
        )
        payload["single"] = single
        samples = pick_review_samples(
            single["issue_summaries"],
            seed=int(args.sample_seed),
            max_samples=int(args.max_samples),
        )
        combined_candidate_rows = list(single_candidate_rows)
        combined_issue_summaries = list(single["issue_summaries"])
        rows_by_phase_issue = {
            f"{row['phase']}::{row['issue_id']}": []
            for row in combined_candidate_rows
        }
        for row in combined_candidate_rows:
            rows_by_phase_issue[f"{row['phase']}::{row['issue_id']}"].append(row)
        selector_training_table: list[dict[str, Any]] = []
        selector_summary_payload = {
            "generated_at": payload["created_at"],
            "training_reference_candidate_id": DEFAULT_SELECTOR_REFERENCE_CANDIDATE_ID,
            "selection_issue_count": len(single["issue_summaries"]),
            "candidate_training_stats": {
                candidate_id: {
                    "candidate_label": STRATEGY_LABEL_BY_ID[candidate_id],
                    "profit_best_count": 0,
                    "profit_improving_count": 0,
                    "priority_only_count": 0,
                    "prize_improving_count": 0,
                    "top_condition_patterns": [],
                }
                for candidate_id in STRATEGY_CANDIDATE_IDS
            },
            "tag_cooccurrence_with_oracle_profit_best": {candidate_id: {} for candidate_id in STRATEGY_CANDIDATE_IDS},
            "entity_structure_first_misselection": {
                "profit_improving_issue_count": 0,
                "oracle_profit_candidate_counts": {},
                "top_issue_tags": {},
            },
            "trained_meta_selector_v1": {
                "selector_mode": "not_available_in_single_mode",
                "default_candidate_id": DEFAULT_SELECTOR_REFERENCE_CANDIDATE_ID,
                "rule_pool_size": 0,
                "selected_rule_count": 0,
                "selected_rules": [],
                "selection_track": {},
                "selection_choice_counts": {},
            },
        }
        selector_baseline_payload = {
            "selector_version": SELECTOR_BASELINE_VERSION,
            "not_available": True,
        }
        fixed_share_summary_payload = {
            "selector_mode": "not_available_in_single_mode",
            "positioning": "selection_validation only",
            "selection": {"chosen_track": {}, "behavior": {}, "choice_counts": {}, "needs_review_count": 0, "needs_review_reason_counts": {}},
            "validation": {"chosen_track": {}, "behavior": {}, "choice_counts": {}, "needs_review_count": 0, "needs_review_reason_counts": {}},
            "leaderboard_top10": [],
            "reward_description": "",
            "training_objective": "",
            "right_tail_guardrail": {},
            "selected_config": {},
        }
        fixed_share_compare_payload = {
            "not_available": True,
        }
        selector_review_risk_payload = {
            "not_available": True,
            "risk_rows": [],
        }
        fixed_share_weight_trace_rows: list[dict[str, Any]] = []
    else:
        selection_candidate_rows = build_period_candidate_rows(
            phase="selection",
            start_date=str(args.selection_start),
            end_date=str(args.selection_end),
            base_windows=base_windows,
            base_tail_feature_keys=base_tail_feature_keys,
            base_entity_feature_keys=base_entity_feature_keys,
            source_hash=source_hash,
            draws=draws,
            draw_dates=draw_dates,
            pair_cfg=pair_cfg,
            front_cfg=front_cfg,
            back_weight=float(args.back_weight),
            cache_root=cache_root,
        )
        validation_candidate_rows = build_period_candidate_rows(
            phase="validation",
            start_date=str(args.validation_start),
            end_date=str(args.validation_end),
            base_windows=base_windows,
            base_tail_feature_keys=base_tail_feature_keys,
            base_entity_feature_keys=base_entity_feature_keys,
            source_hash=source_hash,
            draws=draws,
            draw_dates=draw_dates,
            pair_cfg=pair_cfg,
            front_cfg=front_cfg,
            back_weight=float(args.back_weight),
            cache_root=cache_root,
        )
        selection_reference_map = {
            make_issue_key(str(row["phase"]), str(row["issue_id"])): DEFAULT_SELECTOR_REFERENCE_CANDIDATE_ID
            for row in selection_candidate_rows
        }
        validation_reference_map = {
            make_issue_key(str(row["phase"]), str(row["issue_id"])): DEFAULT_SELECTOR_REFERENCE_CANDIDATE_ID
            for row in validation_candidate_rows
        }
        selection_reference = build_period_review_from_candidate_rows(
            phase="selection",
            start_date=str(args.selection_start),
            end_date=str(args.selection_end),
            candidate_rows=selection_candidate_rows,
            chosen_candidate_by_issue=selection_reference_map,
            strategy_mode="selector_training_reference",
            strategy_label=DEFAULT_SELECTOR_REFERENCE_CANDIDATE_ID,
            selection_recommendation_source=True,
        )
        validation_reference = build_period_review_from_candidate_rows(
            phase="validation",
            start_date=str(args.validation_start),
            end_date=str(args.validation_end),
            candidate_rows=validation_candidate_rows,
            chosen_candidate_by_issue=validation_reference_map,
            strategy_mode="selector_training_reference",
            strategy_label=DEFAULT_SELECTOR_REFERENCE_CANDIDATE_ID,
            selection_recommendation_source=False,
        )
        trained_selector_current = train_meta_selector_v1(
            selection_candidate_rows=selection_candidate_rows,
            selection_issue_summaries=selection_reference["issue_summaries"],
        )
        existing_selector_baseline = (
            json.loads(selector_baseline_path.read_text(encoding="utf-8"))
            if selector_baseline_path.exists()
            else None
        )
        frozen_baseline_rules = (
            list(existing_selector_baseline["selected_rules"])
            if existing_selector_baseline and existing_selector_baseline.get("selected_rules")
            else list(trained_selector_current["selected_rules"])
        )
        trained_selector_baseline = dict(trained_selector_current)
        trained_selector_baseline["selected_rules"] = frozen_baseline_rules

        validation_selector_map, validation_selector_traces, _ = apply_trained_meta_selector_v1(
            candidate_rows=validation_candidate_rows,
            selected_rules=trained_selector_current["selected_rules"],
            selector_mode="trained_meta_selector_v1",
        )

        selection_baseline_map, selection_baseline_traces, _ = apply_trained_meta_selector_v1(
            candidate_rows=selection_candidate_rows,
            selected_rules=frozen_baseline_rules,
            selector_mode=SELECTOR_BASELINE_VERSION,
        )
        validation_baseline_map, validation_baseline_traces, _ = apply_trained_meta_selector_v1(
            candidate_rows=validation_candidate_rows,
            selected_rules=frozen_baseline_rules,
            selector_mode=SELECTOR_BASELINE_VERSION,
        )
        selector_baseline_selection = build_period_review_from_candidate_rows(
            phase="selection",
            start_date=str(args.selection_start),
            end_date=str(args.selection_end),
            candidate_rows=selection_candidate_rows,
            chosen_candidate_by_issue=selection_baseline_map,
            strategy_mode=SELECTOR_BASELINE_VERSION,
            strategy_label=SELECTOR_BASELINE_VERSION,
            selector_traces_by_issue=selection_baseline_traces,
            selection_recommendation_source=True,
        )
        selector_baseline_validation = build_period_review_from_candidate_rows(
            phase="validation",
            start_date=str(args.validation_start),
            end_date=str(args.validation_end),
            candidate_rows=validation_candidate_rows,
            chosen_candidate_by_issue=validation_baseline_map,
            strategy_mode=SELECTOR_BASELINE_VERSION,
            strategy_label=SELECTOR_BASELINE_VERSION,
            selector_traces_by_issue=validation_baseline_traces,
            selection_recommendation_source=False,
        )
        selector_baseline_payload = build_selector_baseline_v1_payload(
            trained_selector=trained_selector_baseline,
            selection_review=selector_baseline_selection,
            validation_review=selector_baseline_validation,
            selection_start=str(args.selection_start),
            selection_end=str(args.selection_end),
            validation_start=str(args.validation_start),
            validation_end=str(args.validation_end),
        )
        if existing_selector_baseline and existing_selector_baseline.get("frozen_at"):
            selector_baseline_payload["frozen_at"] = str(existing_selector_baseline["frozen_at"])

        fixed_share_training = train_fixed_share_selector_v1(
            selection_candidate_rows=selection_candidate_rows,
            baseline_choice_by_issue=selection_baseline_map,
        )
        fixed_share_selection = build_period_review_from_candidate_rows(
            phase="selection",
            start_date=str(args.selection_start),
            end_date=str(args.selection_end),
            candidate_rows=selection_candidate_rows,
            chosen_candidate_by_issue=dict(fixed_share_training["selection_choice_map"]),
            strategy_mode="fixed_share_selector_v1",
            strategy_label="fixed_share_selector_v1",
            selector_traces_by_issue=dict(fixed_share_training["selection_traces"]),
            selection_recommendation_source=True,
        )
        fixed_share_validation_sim = apply_fixed_share_selector_v1(
            candidate_rows=validation_candidate_rows,
            baseline_choice_by_issue=validation_baseline_map,
            config=fixed_share_training["selected_config"],
            selector_mode="fixed_share_selector_v1",
            initial_state=fixed_share_training["selection_final_state"],
        )
        fixed_share_validation = build_period_review_from_candidate_rows(
            phase="validation",
            start_date=str(args.validation_start),
            end_date=str(args.validation_end),
            candidate_rows=validation_candidate_rows,
            chosen_candidate_by_issue=dict(fixed_share_validation_sim["chosen_candidate_by_issue"]),
            strategy_mode="fixed_share_selector_v1",
            strategy_label="fixed_share_selector_v1",
            selector_traces_by_issue=dict(fixed_share_validation_sim["selector_traces_by_issue"]),
            selection_recommendation_source=False,
        )

        selection_fixed_map = {
            make_issue_key(str(row["phase"]), str(row["issue_id"])): str(args.chosen_strategy)
            for row in selection_candidate_rows
        }
        validation_fixed_map = {
            make_issue_key(str(row["phase"]), str(row["issue_id"])): str(args.chosen_strategy)
            for row in validation_candidate_rows
        }
        fixed_selection = build_period_review_from_candidate_rows(
            phase="selection",
            start_date=str(args.selection_start),
            end_date=str(args.selection_end),
            candidate_rows=selection_candidate_rows,
            chosen_candidate_by_issue=selection_fixed_map,
            strategy_mode="fixed_strategy",
            strategy_label=str(args.chosen_strategy),
            selection_recommendation_source=True,
        )
        fixed_validation = build_period_review_from_candidate_rows(
            phase="validation",
            start_date=str(args.validation_start),
            end_date=str(args.validation_end),
            candidate_rows=validation_candidate_rows,
            chosen_candidate_by_issue=validation_fixed_map,
            strategy_mode="fixed_strategy",
            strategy_label=str(args.chosen_strategy),
            selection_recommendation_source=False,
        )

        if str(args.selector_mode) == "trained_meta_selector_v1":
            selection = build_period_review_from_candidate_rows(
                phase="selection",
                start_date=str(args.selection_start),
                end_date=str(args.selection_end),
                candidate_rows=selection_candidate_rows,
                chosen_candidate_by_issue=dict(trained_selector_current["selection_choice_map"]),
                strategy_mode="trained_meta_selector_v1",
                strategy_label="trained_meta_selector_v1",
                selector_traces_by_issue=dict(trained_selector_current["selection_traces"]),
                selection_recommendation_source=True,
            )
            validation = build_period_review_from_candidate_rows(
                phase="validation",
                start_date=str(args.validation_start),
                end_date=str(args.validation_end),
                candidate_rows=validation_candidate_rows,
                chosen_candidate_by_issue=validation_selector_map,
                strategy_mode="trained_meta_selector_v1",
                strategy_label="trained_meta_selector_v1",
                selector_traces_by_issue=validation_selector_traces,
                selection_recommendation_source=False,
            )
        elif str(args.selector_mode) == "fixed_share_selector_v1":
            selection = fixed_share_selection
            validation = fixed_share_validation
        else:
            selection = fixed_selection
            validation = fixed_validation

        def collect_reason_counts(traces: dict[str, dict[str, Any]]) -> dict[str, int]:
            counter: Counter[str] = Counter()
            for trace in traces.values():
                for reason in trace.get("needs_review_reasons", []):
                    counter.update([str(reason)])
            return dict(counter)

        fixed_share_summary_payload = {
            "selector_mode": "fixed_share_selector_v1",
            "positioning": "默认自动执行层 / 右尾保护 challenger，不替代人工审查层。",
            "reward_description": (
                "0.50 right_tail_rank + 0.20 prize_rank + 0.20 priority_rank + 0.10 profit_rank；"
                "赛前得分 = 当前权重 + right_tail_prior_bonus。"
            ),
            "training_objective": fixed_share_training["training_objective"],
            "right_tail_guardrail": dict(fixed_share_training["right_tail_guardrail"]),
            "selected_config": dict(fixed_share_training["selected_config"]),
            "selection": {
                "chosen_track": dict(fixed_share_selection["period_summary"]["chosen_track"]),
                "behavior": build_selector_behavior_metrics(fixed_share_selection["issue_summaries"]),
                "choice_counts": dict(fixed_share_selection["period_summary"]["chosen_candidate_counts"]),
                "needs_review_count": int(
                    sum(1 for trace in fixed_share_training["selection_traces"].values() if bool(trace.get("needs_review")))
                ),
                "needs_review_reason_counts": collect_reason_counts(fixed_share_training["selection_traces"]),
            },
            "validation": {
                "chosen_track": dict(fixed_share_validation["period_summary"]["chosen_track"]),
                "behavior": build_selector_behavior_metrics(fixed_share_validation["issue_summaries"]),
                "choice_counts": dict(fixed_share_validation["period_summary"]["chosen_candidate_counts"]),
                "needs_review_count": int(
                    sum(
                        1
                        for trace in fixed_share_validation_sim["selector_traces_by_issue"].values()
                        if bool(trace.get("needs_review"))
                    )
                ),
                "needs_review_reason_counts": collect_reason_counts(
                    fixed_share_validation_sim["selector_traces_by_issue"]
                ),
            },
            "leaderboard_top10": list(fixed_share_training["leaderboard_top10"]),
        }
        fixed_share_compare_payload = build_selector_validation_compare_payload(
            fixed_entity_validation=validation_reference,
            selector_baseline_validation=selector_baseline_validation,
            fixed_share_validation=fixed_share_validation,
            fixed_share_training=fixed_share_training,
        )
        selector_review_risk_payload = build_selector_review_risk_payload(validation_review=fixed_share_validation)
        fixed_share_weight_trace_rows = (
            list(fixed_share_training["selection_weight_trace_rows"])
            + list(fixed_share_validation_sim["weight_trace_rows"])
        )

        payload["selection"] = selection
        payload["validation"] = validation
        payload["selector_training_reference"] = {
            "reference_candidate_id": DEFAULT_SELECTOR_REFERENCE_CANDIDATE_ID,
            "selection": {
                "period_summary": selection_reference["period_summary"],
                "selection_recommendations": selection_reference["selection_recommendations"],
            },
            "validation": {
                "period_summary": validation_reference["period_summary"],
            },
        }
        payload["trained_meta_selector_v1"] = {
            "selector_mode": trained_selector_current["selector_mode"],
            "default_candidate_id": trained_selector_current["default_candidate_id"],
            "rule_pool_size": trained_selector_current["rule_pool_size"],
            "selected_rules": trained_selector_current["selected_rules"],
            "selection_track": trained_selector_current["selection_track"],
            "selection_choice_counts": trained_selector_current["selection_choice_counts"],
        }
        payload["selector_baseline_v1"] = selector_baseline_payload
        payload["fixed_share_selector_v1"] = {
            "objective_profile": "right_tail_capture",
            "stability_override_removed": True,
            "selected_config": dict(fixed_share_training["selected_config"]),
            "right_tail_guardrail": dict(fixed_share_training["right_tail_guardrail"]),
            "selection_track": dict(fixed_share_selection["period_summary"]["chosen_track"]),
            "validation_track": dict(fixed_share_validation["period_summary"]["chosen_track"]),
            "selection_behavior": build_selector_behavior_metrics(fixed_share_selection["issue_summaries"]),
            "validation_behavior": build_selector_behavior_metrics(fixed_share_validation["issue_summaries"]),
        }
        payload["selector_validation_compare"] = fixed_share_compare_payload
        payload["selector_review_risk"] = selector_review_risk_payload

        trained_selector_by_issue = dict(trained_selector_current["selection_traces"])
        trained_selector_by_issue.update(validation_selector_traces)
        selector_training_table = build_selector_training_table(
            reference_issue_summaries=list(selection_reference["issue_summaries"]) + list(validation_reference["issue_summaries"]),
            candidate_rows=list(selection_candidate_rows) + list(validation_candidate_rows),
            trained_selector_by_issue=trained_selector_by_issue,
        )
        selector_summary_payload = build_selector_summary_payload(
            selection_issue_summaries=selection_reference["issue_summaries"],
            trained_selector=trained_selector_current,
        )
        samples = pick_review_samples(
            validation["issue_summaries"],
            seed=int(args.sample_seed),
            max_samples=int(args.max_samples),
        )
        active_issue_lookup = {
            make_issue_key(str(item["phase"]), str(item["issue_id"])): item
            for item in list(selection["issue_summaries"]) + list(validation["issue_summaries"])
        }
        baseline_issue_lookup = {
            make_issue_key(str(item["phase"]), str(item["issue_id"])): item
            for item in list(selector_baseline_selection["issue_summaries"]) + list(selector_baseline_validation["issue_summaries"])
        }
        fixed_share_issue_lookup = {
            make_issue_key(str(item["phase"]), str(item["issue_id"])): item
            for item in list(fixed_share_selection["issue_summaries"]) + list(fixed_share_validation["issue_summaries"])
        }
        for sample in samples:
            issue_key = make_issue_key(str(sample["phase"]), str(sample["issue_id"]))
            sample["trained_selector_trace"] = dict(trained_selector_by_issue.get(issue_key, {}))
            sample["selector_baseline_trace"] = dict(
                baseline_issue_lookup.get(issue_key, {}).get("selector_trace", {})
            )
            sample["fixed_share_selector_trace"] = dict(
                fixed_share_issue_lookup.get(issue_key, {}).get("selector_trace", {})
            )
            sample["active_selector_trace"] = dict(active_issue_lookup.get(issue_key, {}).get("selector_trace", {}))
            sample["selector_lesson"] = infer_selector_lesson(sample, active_issue_lookup.get(issue_key))
        combined_candidate_rows = list(selection_candidate_rows) + list(validation_candidate_rows)
        combined_issue_summaries = list(selection["issue_summaries"]) + list(validation["issue_summaries"])
        rows_by_phase_issue = {
            f"{row['phase']}::{row['issue_id']}": [] for row in combined_candidate_rows
        }
        for row in combined_candidate_rows:
            rows_by_phase_issue[f"{row['phase']}::{row['issue_id']}"].append(row)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = reports_dir / f"strategy_review_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)

    strategy_json_path = run_dir / "strategy_review.json"
    issue_scores_path = run_dir / "issue_scores.jsonl"
    candidate_rows_path = run_dir / "candidate_rows.jsonl"
    strategy_report_path = run_dir / "strategy_report.md"
    review_pack_path = run_dir / "review_pack.md"
    review_pack_json_path = run_dir / "review_pack.json"
    selector_training_table_path = run_dir / "selector_training_table.jsonl"
    selector_summary_md_path = run_dir / "selector_summary.md"
    selector_summary_json_path = run_dir / "selector_summary.json"
    selector_baseline_run_json_path = run_dir / SELECTOR_BASELINE_FILE
    selector_baseline_run_md_path = run_dir / SELECTOR_BASELINE_MD_FILE
    selector_weight_trace_path = run_dir / FIXED_SHARE_WEIGHT_TRACE_FILE
    selector_weight_summary_path = run_dir / FIXED_SHARE_WEIGHT_SUMMARY_FILE
    selector_validation_compare_json_path = run_dir / FIXED_SHARE_COMPARE_JSON_FILE
    selector_validation_compare_md_path = run_dir / FIXED_SHARE_COMPARE_MD_FILE
    selector_review_risk_json_path = run_dir / SELECTOR_REVIEW_RISK_JSON_FILE
    selector_review_risk_md_path = run_dir / SELECTOR_REVIEW_RISK_MD_FILE

    payload["run_dir"] = str(run_dir)
    payload["outputs"] = {
        "strategy_report": str(strategy_report_path),
        "review_pack": str(review_pack_path),
        "issue_scores": str(issue_scores_path),
        "candidate_rows": str(candidate_rows_path),
        "selector_training_table": str(selector_training_table_path),
        "selector_summary_md": str(selector_summary_md_path),
        "selector_summary_json": str(selector_summary_json_path),
        "selector_baseline_json": str(selector_baseline_path),
        "selector_baseline_md": str(selector_baseline_md_path),
        "selector_weight_trace": str(reports_dir / "selector_weight_trace_latest.jsonl"),
        "selector_weight_summary_md": str(reports_dir / "selector_weight_summary_latest.md"),
        "selector_validation_compare_json": str(reports_dir / "selector_validation_compare_latest.json"),
        "selector_validation_compare_md": str(reports_dir / "selector_validation_compare_latest.md"),
        "selector_review_risk_json": str(reports_dir / "selector_review_risk_latest.json"),
        "selector_review_risk_md": str(reports_dir / "selector_review_risk_latest.md"),
    }

    with issue_scores_path.open("w", encoding="utf-8") as handle:
        for item in combined_issue_summaries:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")

    with candidate_rows_path.open("w", encoding="utf-8") as handle:
        for item in combined_candidate_rows:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")

    with selector_training_table_path.open("w", encoding="utf-8") as handle:
        for item in selector_training_table:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")
    with selector_weight_trace_path.open("w", encoding="utf-8") as handle:
        for item in fixed_share_weight_trace_rows:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")

    review_pack_payload = {
        "created_at": payload["created_at"],
        "workflow_mode": payload["workflow_mode"],
        "sample_count": len(samples),
        "samples": samples,
    }
    review_pack_json_path.write_text(json.dumps(review_pack_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    selector_summary_json_path.write_text(json.dumps(selector_summary_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    if payload["workflow_mode"] == "selection_validation":
        selector_baseline_run_json_path.write_text(
            json.dumps(selector_baseline_payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        selector_baseline_path.write_text(
            selector_baseline_run_json_path.read_text(encoding="utf-8"),
            encoding="utf-8",
        )
        selector_validation_compare_json_path.write_text(
            json.dumps(fixed_share_compare_payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        selector_review_risk_json_path.write_text(
            json.dumps(selector_review_risk_payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    strategy_report = build_strategy_report(payload=payload, policy_check=policy_check)
    strategy_report_path.write_text(strategy_report, encoding="utf-8")

    review_pack_md = build_review_pack_markdown(samples=samples, rows_by_phase_issue=rows_by_phase_issue)
    review_pack_path.write_text(review_pack_md, encoding="utf-8")
    selector_summary_md = build_selector_summary_markdown(selector_summary_payload)
    selector_summary_md_path.write_text(selector_summary_md, encoding="utf-8")
    selector_weight_summary_md = ""
    selector_validation_compare_md = ""
    if payload["workflow_mode"] == "selection_validation":
        selector_baseline_md = build_selector_baseline_v1_markdown(selector_baseline_payload)
        selector_baseline_run_md_path.write_text(selector_baseline_md, encoding="utf-8")
        selector_baseline_md_path.write_text(selector_baseline_md, encoding="utf-8")
        selector_weight_summary_md = build_fixed_share_weight_summary_markdown(fixed_share_summary_payload)
        selector_weight_summary_path.write_text(selector_weight_summary_md, encoding="utf-8")
        selector_validation_compare_md = build_selector_validation_compare_markdown(fixed_share_compare_payload)
        selector_validation_compare_md_path.write_text(selector_validation_compare_md, encoding="utf-8")
        selector_review_risk_md = build_selector_review_risk_markdown(selector_review_risk_payload)
        selector_review_risk_md_path.write_text(selector_review_risk_md, encoding="utf-8")

    strategy_json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    (reports_dir / "strategy_review_latest.json").write_text(strategy_json_path.read_text(encoding="utf-8"), encoding="utf-8")
    (reports_dir / "issue_scores_latest.jsonl").write_text(issue_scores_path.read_text(encoding="utf-8"), encoding="utf-8")
    (reports_dir / "candidate_rows_latest.jsonl").write_text(candidate_rows_path.read_text(encoding="utf-8"), encoding="utf-8")
    (reports_dir / "strategy_report_latest.md").write_text(strategy_report, encoding="utf-8")
    (reports_dir / "review_pack_latest.md").write_text(review_pack_md, encoding="utf-8")
    (reports_dir / "review_pack_latest.json").write_text(review_pack_json_path.read_text(encoding="utf-8"), encoding="utf-8")
    (reports_dir / "selector_training_table_latest.jsonl").write_text(
        selector_training_table_path.read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    (reports_dir / "selector_summary_latest.md").write_text(selector_summary_md, encoding="utf-8")
    (reports_dir / "selector_summary_latest.json").write_text(
        selector_summary_json_path.read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    if payload["workflow_mode"] == "selection_validation":
        (reports_dir / "selector_weight_trace_latest.jsonl").write_text(
            selector_weight_trace_path.read_text(encoding="utf-8"),
            encoding="utf-8",
        )
        (reports_dir / "selector_weight_summary_latest.md").write_text(
            selector_weight_summary_md,
            encoding="utf-8",
        )
        (reports_dir / "selector_validation_compare_latest.json").write_text(
            selector_validation_compare_json_path.read_text(encoding="utf-8"),
            encoding="utf-8",
        )
        (reports_dir / "selector_validation_compare_latest.md").write_text(
            selector_validation_compare_md,
            encoding="utf-8",
        )
        (reports_dir / "selector_review_risk_latest.json").write_text(
            selector_review_risk_json_path.read_text(encoding="utf-8"),
            encoding="utf-8",
        )
        (reports_dir / "selector_review_risk_latest.md").write_text(
            selector_review_risk_md,
            encoding="utf-8",
        )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Build exact strategy review diagnostics without final prediction.")
    parser.add_argument("--source-file", default=None)
    parser.add_argument("--base-report", default=str(DEFAULT_BASE_REPORT))
    parser.add_argument("--workflow", choices=["single", "selection_validation"], default="selection_validation")
    parser.add_argument("--start", default="2026-01-01")
    parser.add_argument("--end", default="2026-12-31")
    parser.add_argument("--selection-start", default="2023-01-01")
    parser.add_argument("--selection-end", default="2025-12-31")
    parser.add_argument("--validation-start", default="2026-01-01")
    parser.add_argument("--validation-end", default="2026-12-31")
    parser.add_argument(
        "--selector-mode",
        choices=["fixed_strategy", "trained_meta_selector_v1", "fixed_share_selector_v1"],
        default="fixed_share_selector_v1",
    )
    parser.add_argument("--chosen-strategy", default="entity_structure_first")
    parser.add_argument("--back-weight", type=float, default=3.0)
    parser.add_argument("--sample-seed", type=int, default=911)
    parser.add_argument("--max-samples", type=int, default=26)
    args = parser.parse_args()

    valid_candidate_ids = set(STRATEGY_CANDIDATE_IDS)
    if str(args.chosen_strategy) not in valid_candidate_ids:
        raise SystemExit(f"--chosen-strategy must be one of {sorted(valid_candidate_ids)}")

    start = time.perf_counter()
    payload = build_review_payload(args)
    payload["runtime_sec"] = round(time.perf_counter() - start, 3)
    strategy_json_path = Path(payload["run_dir"]) / "strategy_review.json"
    strategy_json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    (ROOT_DIR / "data" / "reports" / "strategy_review" / "strategy_review_latest.json").write_text(
        strategy_json_path.read_text(encoding="utf-8"),
        encoding="utf-8",
    )

    if payload["workflow_mode"] == "selection_validation":
        validation = payload["validation"]
        summary = {
            "runtime_sec": payload["runtime_sec"],
            "workflow_mode": payload["workflow_mode"],
            "selector_mode": payload["meta_selector_interface"]["selector_mode"],
            "selection_recommendations": payload["selection"]["selection_recommendations"],
            "validation_chosen_track": validation["period_summary"]["chosen_track"],
            "validation_failure_counts": validation["period_summary"]["failure_counts"],
            "validation_oracle_profit_track": validation["synthetic_summary"]["oracle_profit_best"],
            "policy_check": payload["policy_check"],
            "outputs": payload["outputs"],
        }
    else:
        single = payload["single"]
        summary = {
            "runtime_sec": payload["runtime_sec"],
            "workflow_mode": payload["workflow_mode"],
            "selector_mode": payload["meta_selector_interface"]["selector_mode"],
            "chosen_track": single["period_summary"]["chosen_track"],
            "failure_counts": single["period_summary"]["failure_counts"],
            "oracle_profit_track": single["synthetic_summary"]["oracle_profit_best"],
            "policy_check": payload["policy_check"],
            "outputs": payload["outputs"],
        }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
