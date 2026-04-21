from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from copy import copy
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np


ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.run_front4_skeleton_recall_audit import build_front4_index, round_float, true_skeleton_ids  # noqa: E402
from scripts.run_right_tail_gap_diagnostics import OUTPUT_DIR, build_runtime, read_jsonl, write_jsonl  # noqa: E402
from scripts.run_strategy_review import DEFAULT_BASE_REPORT, STRATEGY_VARIANTS  # noqa: E402
from scripts.run_window_combo_feature_top3_exact import EPS  # noqa: E402


RIGHT_TAIL_2026 = {"26002", "26003", "26004", "26006", "26010", "26030", "26033"}


def parse_periods(value: str) -> list[dict[str, str]]:
    periods: list[dict[str, str]] = []
    for item in str(value).split(","):
        item = item.strip()
        if not item:
            continue
        parts = item.split(":")
        if len(parts) != 3:
            raise SystemExit(f"Bad period spec: {item}. Expected name:start:end")
        periods.append({"phase": parts[0], "start": parts[1], "end": parts[2]})
    if not periods:
        raise SystemExit("No periods provided.")
    return periods


def mask_for_skeletons(skeletons: np.ndarray) -> np.ndarray:
    masks = np.zeros(skeletons.shape[0], dtype=np.uint64)
    for col in range(skeletons.shape[1]):
        masks |= (np.uint64(1) << (skeletons[:, col].astype(np.uint64) - np.uint64(1))).astype(np.uint64)
    return masks


def rank_desc(scores: np.ndarray, item_id: int) -> int:
    value = float(scores[int(item_id)])
    return int(np.count_nonzero(scores > value)) + 1


def order_desc(scores: np.ndarray) -> np.ndarray:
    return np.argsort(scores, kind="stable")[::-1].astype(np.int64)


def direct_front4_scores(
    *,
    row_index: int,
    variant: dict[str, Any],
    runtime: dict[str, Any],
    front4_payload: dict[str, Any],
    skeleton_masks: np.ndarray,
    score_mode: str,
) -> np.ndarray:
    skeletons = front4_payload["skeletons"]
    number_scores = np.maximum(runtime["entity_cache"]["front_raw"][row_index], EPS)
    scores = (
        np.log(number_scores[skeletons[:, 0] - 1])
        + np.log(number_scores[skeletons[:, 1] - 1])
        + np.log(number_scores[skeletons[:, 2] - 1])
        + np.log(number_scores[skeletons[:, 3] - 1])
    ).astype(np.float32)
    if score_mode == "raw4_only":
        return scores

    entity_cache = runtime["entity_cache"]
    aux_cache = runtime["aux_cache"]
    if bool(variant["tail"]):
        scores += entity_cache["base_tail_front_len_bonus"][row_index][front4_payload["tail_run_len"]]
        scores += entity_cache["base_tail_front_mask_bonus"][row_index][front4_payload["tail_masks"]]
    if bool(variant["entity"]):
        scores += entity_cache["front_entity_len_bonus"][row_index][front4_payload["entity_run_len"]]
        scores += entity_cache["front_entity_group_bonus"][row_index][front4_payload["entity_group_count"]]
    for key in variant["clean_front"]:
        mask = aux_cache[f"front_{key}_mask"][row_index]
        clean_count = (4 - np.bitwise_count(skeleton_masks & mask).astype(np.int16)).astype(np.int8)
        scores += aux_cache[f"front_clean_{key}_bonus"][row_index][clean_count]
    for key in variant["repeat_front"]:
        mask = aux_cache[f"front_{key}_mask"][row_index]
        repeat_count = np.bitwise_count(skeleton_masks & mask).astype(np.int8)
        scores += aux_cache[f"front_repeat_{key}_bonus"][row_index][repeat_count]
    return scores.astype(np.float32)


def build_static_features(front4_payload: dict[str, Any], skeleton_masks: np.ndarray) -> dict[str, np.ndarray]:
    skeletons = front4_payload["skeletons"].astype(np.int16)
    gaps = np.diff(skeletons, axis=1)
    low = np.count_nonzero(skeletons <= 12, axis=1).astype(np.int8)
    mid = np.count_nonzero((skeletons >= 13) & (skeletons <= 24), axis=1).astype(np.int8)
    high = np.count_nonzero(skeletons >= 25, axis=1).astype(np.int8)
    odd = np.count_nonzero((skeletons % 2) == 1, axis=1).astype(np.int8)
    features = {
        "sum": np.sum(skeletons, axis=1).astype(np.int16),
        "span": (skeletons[:, 3] - skeletons[:, 0]).astype(np.int16),
        "min_num": skeletons[:, 0].astype(np.int16),
        "max_num": skeletons[:, 3].astype(np.int16),
        "odd_count": odd,
        "low_count": low,
        "mid_count": mid,
        "high_count": high,
        "min_gap": np.min(gaps, axis=1).astype(np.int16),
        "max_gap": np.max(gaps, axis=1).astype(np.int16),
        "adjacent_pairs": np.count_nonzero(gaps == 1, axis=1).astype(np.int8),
        "same_tail_extra": (4 - front4_payload["tail_digit_count"]).astype(np.int8),
        "tail_digit_count": front4_payload["tail_digit_count"].astype(np.int8),
        "tail_run_len": front4_payload["tail_run_len"].astype(np.int8),
        "tail_group_count": front4_payload["tail_group_count"].astype(np.int8),
        "entity_run_len": front4_payload["entity_run_len"].astype(np.int8),
        "entity_group_count": front4_payload["entity_group_count"].astype(np.int8),
        "skeleton_mask": skeleton_masks,
    }
    return features


def build_issue_features(
    *,
    row_index: int,
    runtime: dict[str, Any],
    static_features: dict[str, np.ndarray],
    skeletons: np.ndarray,
    skeleton_masks: np.ndarray,
) -> dict[str, np.ndarray]:
    features = {key: value for key, value in static_features.items() if key != "skeleton_mask"}
    aux_cache = runtime["aux_cache"]
    number_scores = np.asarray(runtime["entity_cache"]["front_raw"][row_index], dtype=np.float32)
    rank_order = np.argsort(number_scores)[::-1]
    number_rank = np.empty(number_scores.shape[0], dtype=np.int16)
    number_rank[rank_order] = np.arange(1, number_scores.shape[0] + 1, dtype=np.int16)
    ranks = number_rank[skeletons - 1]
    features.update(
        {
            "best_number_rank": np.min(ranks, axis=1).astype(np.int16),
            "worst_number_rank": np.max(ranks, axis=1).astype(np.int16),
            "avg_number_rank": np.mean(ranks, axis=1).astype(np.float32),
            "hot_top5_count": np.count_nonzero(ranks <= 5, axis=1).astype(np.int8),
            "hot_top10_count": np.count_nonzero(ranks <= 10, axis=1).astype(np.int8),
            "hot_top15_count": np.count_nonzero(ranks <= 15, axis=1).astype(np.int8),
            "cold_25plus_count": np.count_nonzero(ranks >= 25, axis=1).astype(np.int8),
            "cold_30plus_count": np.count_nonzero(ranks >= 30, axis=1).astype(np.int8),
        }
    )
    for key in ("prev1", "prev2", "prev4", "prev10"):
        mask_key = f"front_{key}_mask"
        if mask_key not in aux_cache:
            continue
        repeat = np.bitwise_count(skeleton_masks & aux_cache[mask_key][row_index]).astype(np.int8)
        features[f"repeat_{key}"] = repeat
        features[f"clean_{key}"] = (4 - repeat).astype(np.int8)
    return features


def predicate_masks(features: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    f = features
    masks: dict[str, np.ndarray] = {}
    masks["tail_digits_le2"] = f["tail_digit_count"] <= 2
    masks["tail_digits_eq3"] = f["tail_digit_count"] == 3
    masks["tail_digits_eq4"] = f["tail_digit_count"] == 4
    masks["tail_run_eq1"] = f["tail_run_len"] == 1
    masks["tail_run_eq2"] = f["tail_run_len"] == 2
    masks["tail_run_ge3"] = f["tail_run_len"] >= 3
    masks["tail_run_le1"] = f["tail_run_len"] <= 1
    masks["tail_groups_le1"] = f["tail_group_count"] <= 1
    masks["tail_groups_eq2"] = f["tail_group_count"] == 2
    masks["tail_groups_eq3"] = f["tail_group_count"] == 3
    masks["tail_groups_ge4"] = f["tail_group_count"] >= 4
    masks["entity_run_ge2"] = f["entity_run_len"] >= 2
    masks["entity_run_ge3"] = f["entity_run_len"] >= 3
    masks["entity_run_le1"] = f["entity_run_len"] <= 1
    masks["entity_groups_le1"] = f["entity_group_count"] <= 1
    masks["entity_groups_eq3"] = f["entity_group_count"] == 3
    masks["entity_groups_eq4"] = f["entity_group_count"] == 4
    masks["entity_groups_ge4"] = f["entity_group_count"] >= 4
    masks["sum_le35"] = f["sum"] <= 35
    masks["sum_le45"] = f["sum"] <= 45
    masks["sum_le55"] = f["sum"] <= 55
    masks["sum_le65"] = f["sum"] <= 65
    masks["sum_le75"] = f["sum"] <= 75
    masks["sum_le85"] = f["sum"] <= 85
    masks["sum_ge75"] = f["sum"] >= 75
    masks["sum_ge85"] = f["sum"] >= 85
    masks["sum_ge95"] = f["sum"] >= 95
    masks["sum_ge105"] = f["sum"] >= 105
    masks["span_le12"] = f["span"] <= 12
    masks["span_le8"] = f["span"] <= 8
    masks["span_le14"] = f["span"] <= 14
    masks["span_le16"] = f["span"] <= 16
    masks["span_le20"] = f["span"] <= 20
    masks["span_le24"] = f["span"] <= 24
    masks["span_ge24"] = f["span"] >= 24
    masks["span_ge27"] = f["span"] >= 27
    masks["span_ge30"] = f["span"] >= 30
    masks["odd_count_0_or_4"] = (f["odd_count"] == 0) | (f["odd_count"] == 4)
    masks["odd_count_le1"] = f["odd_count"] <= 1
    masks["odd_count_ge3"] = f["odd_count"] >= 3
    masks["low_count_ge3"] = f["low_count"] >= 3
    masks["mid_count_ge3"] = f["mid_count"] >= 3
    masks["high_count_eq0"] = f["high_count"] == 0
    masks["high_count_ge1"] = f["high_count"] >= 1
    masks["high_count_ge3"] = f["high_count"] >= 3
    masks["min_num_ge12"] = f["min_num"] >= 12
    masks["min_num_le3"] = f["min_num"] <= 3
    masks["min_num_le5"] = f["min_num"] <= 5
    masks["min_num_ge6"] = f["min_num"] >= 6
    masks["min_num_ge8"] = f["min_num"] >= 8
    masks["max_num_le16"] = f["max_num"] <= 16
    masks["max_num_le18"] = f["max_num"] <= 18
    masks["max_num_le24"] = f["max_num"] <= 24
    masks["max_num_le28"] = f["max_num"] <= 28
    masks["max_num_le31"] = f["max_num"] <= 31
    masks["max_num_ge30"] = f["max_num"] >= 30
    masks["max_num_ge33"] = f["max_num"] >= 33
    masks["min_gap_eq1"] = f["min_gap"] == 1
    masks["max_gap_ge18"] = f["max_gap"] >= 18
    masks["max_gap_ge22"] = f["max_gap"] >= 22
    masks["adjacent_pairs_ge2"] = f["adjacent_pairs"] >= 2
    masks["same_tail_extra_ge1"] = f["same_tail_extra"] >= 1
    masks["same_tail_extra_ge2"] = f["same_tail_extra"] >= 2
    masks["hot_top5_ge2"] = f["hot_top5_count"] >= 2
    masks["hot_top5_ge3"] = f["hot_top5_count"] >= 3
    masks["hot_top10_ge1"] = f["hot_top10_count"] >= 1
    masks["hot_top10_ge2"] = f["hot_top10_count"] >= 2
    masks["hot_top10_ge3"] = f["hot_top10_count"] >= 3
    masks["hot_top10_eq4"] = f["hot_top10_count"] == 4
    masks["hot_top15_ge1"] = f["hot_top15_count"] >= 1
    masks["hot_top15_eq1"] = f["hot_top15_count"] == 1
    masks["hot_top15_ge2"] = f["hot_top15_count"] >= 2
    masks["hot_top15_ge3"] = f["hot_top15_count"] >= 3
    masks["hot_top15_eq4"] = f["hot_top15_count"] == 4
    masks["cold_25plus_eq0"] = f["cold_25plus_count"] == 0
    masks["cold_25plus_ge1"] = f["cold_25plus_count"] >= 1
    masks["cold_25plus_ge2"] = f["cold_25plus_count"] >= 2
    masks["cold_30plus_eq0"] = f["cold_30plus_count"] == 0
    masks["cold_30plus_ge1"] = f["cold_30plus_count"] >= 1
    masks["cold_30plus_ge2"] = f["cold_30plus_count"] >= 2
    masks["best_rank_le5"] = f["best_number_rank"] <= 5
    masks["best_rank_le10"] = f["best_number_rank"] <= 10
    masks["best_rank_ge16"] = f["best_number_rank"] >= 16
    masks["worst_rank_le15"] = f["worst_number_rank"] <= 15
    masks["worst_rank_le20"] = f["worst_number_rank"] <= 20
    masks["worst_rank_le24"] = f["worst_number_rank"] <= 24
    masks["worst_rank_le28"] = f["worst_number_rank"] <= 28
    masks["worst_rank_ge25"] = f["worst_number_rank"] >= 25
    masks["worst_rank_ge30"] = f["worst_number_rank"] >= 30
    masks["worst_rank_ge33"] = f["worst_number_rank"] >= 33
    masks["avg_rank_le12"] = f["avg_number_rank"] <= 12
    masks["avg_rank_le16"] = f["avg_number_rank"] <= 16
    masks["avg_rank_ge20"] = f["avg_number_rank"] >= 20
    masks["avg_rank_ge24"] = f["avg_number_rank"] >= 24
    masks["hot15_ge3__cold25_eq0"] = masks["hot_top15_ge3"] & masks["cold_25plus_eq0"]
    masks["hot15_ge3__worst_le24"] = masks["hot_top15_ge3"] & masks["worst_rank_le24"]
    masks["hot10_ge2__cold25_eq0"] = masks["hot_top10_ge2"] & masks["cold_25plus_eq0"]
    masks["hot10_ge2__worst_le24"] = masks["hot_top10_ge2"] & masks["worst_rank_le24"]
    if "repeat_prev1" in f:
        masks["repeat_prev1_eq0"] = f["repeat_prev1"] == 0
        masks["repeat_prev1_ge1"] = f["repeat_prev1"] >= 1
        masks["repeat_prev1_ge2"] = f["repeat_prev1"] >= 2
    if "repeat_prev2" in f:
        masks["repeat_prev2_eq0"] = f["repeat_prev2"] == 0
        masks["repeat_prev2_le1"] = f["repeat_prev2"] <= 1
        masks["repeat_prev2_ge1"] = f["repeat_prev2"] >= 1
        masks["repeat_prev2_eq2"] = f["repeat_prev2"] == 2
        masks["repeat_prev2_ge2"] = f["repeat_prev2"] >= 2
        masks["repeat_prev2_eq3"] = f["repeat_prev2"] == 3
        masks["repeat_prev2_ge3"] = f["repeat_prev2"] >= 3
    if "repeat_prev4" in f:
        masks["repeat_prev4_eq0"] = f["repeat_prev4"] == 0
        masks["repeat_prev4_le1"] = f["repeat_prev4"] <= 1
        masks["repeat_prev4_eq2"] = f["repeat_prev4"] == 2
        masks["repeat_prev4_ge2"] = f["repeat_prev4"] >= 2
        masks["repeat_prev4_ge3"] = f["repeat_prev4"] >= 3
        masks["repeat_prev4_eq4"] = f["repeat_prev4"] == 4
        masks["hot15_ge3__rep4_le1"] = masks["hot_top15_ge3"] & masks["repeat_prev4_le1"]
        masks["hot10_ge2__rep4_le1"] = masks["hot_top10_ge2"] & masks["repeat_prev4_le1"]
        masks["hot15_ge3__cold25_eq0__rep4_le1"] = (
            masks["hot_top15_ge3"] & masks["cold_25plus_eq0"] & masks["repeat_prev4_le1"]
        )
        masks["hot10_ge2__cold25_eq0__rep4_le1"] = (
            masks["hot_top10_ge2"] & masks["cold_25plus_eq0"] & masks["repeat_prev4_le1"]
        )
        masks["hot15_ge3__worst_le24__rep4_le1"] = (
            masks["hot_top15_ge3"] & masks["worst_rank_le24"] & masks["repeat_prev4_le1"]
        )
        masks["hot10_ge2__worst_le24__rep4_le1"] = (
            masks["hot_top10_ge2"] & masks["worst_rank_le24"] & masks["repeat_prev4_le1"]
        )
    if "repeat_prev10" in f:
        masks["repeat_prev10_le1"] = f["repeat_prev10"] <= 1
        masks["repeat_prev10_le2"] = f["repeat_prev10"] <= 2
        masks["repeat_prev10_eq3"] = f["repeat_prev10"] == 3
        masks["repeat_prev10_ge3"] = f["repeat_prev10"] >= 3
        masks["repeat_prev10_ge4"] = f["repeat_prev10"] >= 4
        masks["clean_prev10_le1"] = f["clean_prev10"] <= 1
        masks["clean_prev10_eq4"] = f["clean_prev10"] == 4
    return masks


def rank_after_cut(scores: np.ndarray, true_ids: list[int], kill_mask: np.ndarray) -> dict[str, Any]:
    surviving = [int(item) for item in true_ids if not bool(kill_mask[int(item)])]
    if not surviving:
        return {"truth_survives": False, "rank": None, "best_true_id": None}
    ranks = [(int(np.count_nonzero((scores > scores[item]) & (~kill_mask))) + 1, int(item)) for item in surviving]
    rank, best_id = min(ranks, key=lambda item: item[0])
    return {"truth_survives": True, "rank": int(rank), "best_true_id": int(best_id)}


def summarize_ranks(values: list[int]) -> dict[str, Any]:
    if not values:
        return {
            "issue_count": 0,
            "top1": 0,
            "top10": 0,
            "top50": 0,
            "top100": 0,
            "top500": 0,
            "top1000": 0,
            "top2000": 0,
            "top5000": 0,
            "median_rank": None,
            "avg_rank": None,
            "best_rank": None,
            "worst_rank": None,
        }
    arr = np.asarray(values, dtype=np.int64)
    return {
        "issue_count": int(arr.size),
        "top1": int(np.count_nonzero(arr <= 1)),
        "top10": int(np.count_nonzero(arr <= 10)),
        "top50": int(np.count_nonzero(arr <= 50)),
        "top100": int(np.count_nonzero(arr <= 100)),
        "top500": int(np.count_nonzero(arr <= 500)),
        "top1000": int(np.count_nonzero(arr <= 1000)),
        "top2000": int(np.count_nonzero(arr <= 2000)),
        "top5000": int(np.count_nonzero(arr <= 5000)),
        "median_rank": round_float(float(np.median(arr)), 3),
        "avg_rank": round_float(float(np.mean(arr)), 3),
        "best_rank": int(np.min(arr)),
        "worst_rank": int(np.max(arr)),
    }


def summarize_issue_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return summarize_ranks([int(row["best_true_front4_rank"]) for row in rows])


def feature_snapshot(features: dict[str, np.ndarray], skeleton_id: int) -> dict[str, Any]:
    keys = [
        "sum",
        "span",
        "odd_count",
        "low_count",
        "mid_count",
        "high_count",
        "tail_digit_count",
        "tail_run_len",
        "tail_group_count",
        "entity_run_len",
        "entity_group_count",
        "repeat_prev1",
        "repeat_prev4",
        "repeat_prev10",
        "hot_top10_count",
        "hot_top15_count",
        "cold_25plus_count",
        "worst_number_rank",
    ]
    output: dict[str, Any] = {}
    for key in keys:
        if key not in features:
            continue
        value = features[key][int(skeleton_id)]
        if isinstance(value, np.generic):
            value = value.item()
        if isinstance(value, float):
            value = round_float(value)
        output[key] = value
    return output


def feature_contrast(rows: list[dict[str, Any]]) -> dict[str, Any]:
    true_values: defaultdict[str, list[float]] = defaultdict(list)
    blocker_values: defaultdict[str, list[float]] = defaultdict(list)
    for row in rows:
        for key, value in row["best_true_features"].items():
            if isinstance(value, (int, float)):
                true_values[key].append(float(value))
        for blocker in row["top_blocker_features"]:
            for key, value in blocker["features"].items():
                if isinstance(value, (int, float)):
                    blocker_values[key].append(float(value))
    output = {}
    for key in sorted(set(true_values) | set(blocker_values)):
        tv = np.asarray(true_values.get(key, []), dtype=np.float64)
        bv = np.asarray(blocker_values.get(key, []), dtype=np.float64)
        output[key] = {
            "true_mean": round_float(float(np.mean(tv)), 3) if tv.size else None,
            "blocker_mean": round_float(float(np.mean(bv)), 3) if bv.size else None,
            "true_median": round_float(float(np.median(tv)), 3) if tv.size else None,
            "blocker_median": round_float(float(np.median(bv)), 3) if bv.size else None,
        }
    return output


def evaluate_cut_rows(rows: list[dict[str, Any]], cut_names: list[str]) -> dict[str, Any]:
    after_ranks: list[int] = []
    before_ranks: list[int] = []
    killed = 0
    killed_issue_ids: list[str] = []
    best_true_before_killed = 0
    fake_top1_before_count = 0
    fake_top1_killed = 0
    gains: list[int] = []
    for row in rows:
        kill_mask = np.zeros(int(row["_score_count"]), dtype=bool)
        for name in cut_names:
            kill_mask |= row["_predicate_masks"][name]
        result = rank_after_cut(row["_scores"], row["_true_ids"], kill_mask)
        before = int(row["best_true_front4_rank"])
        before_ranks.append(before)
        top1_id = int(np.argmax(row["_scores"]))
        if top1_id not in set(int(item) for item in row["_true_ids"]):
            fake_top1_before_count += 1
            if bool(kill_mask[top1_id]):
                fake_top1_killed += 1
        if bool(kill_mask[int(row["best_true_front4_id"])]):
            best_true_before_killed += 1
        if not result["truth_survives"]:
            killed += 1
            killed_issue_ids.append(str(row["issue_id"]))
            continue
        after = int(result["rank"])
        after_ranks.append(after)
        gains.append(before - after)
    before_summary = summarize_ranks(before_ranks)
    after_summary = summarize_ranks(after_ranks)
    return {
        "cut_names": list(cut_names),
        "issue_count": len(rows),
        "all_true_skeletons_killed_count": killed,
        "truth_killed_count": killed,
        "truth_killed_issue_ids": killed_issue_ids[:20],
        "best_true_before_killed_count": best_true_before_killed,
        "fake_top1_before_count": fake_top1_before_count,
        "fake_top1_killed_count": fake_top1_killed,
        "fake_top1_kill_rate": round_float(float(fake_top1_killed) / float(fake_top1_before_count), 6)
        if fake_top1_before_count
        else None,
        "surviving_issue_count": len(after_ranks),
        "before": before_summary,
        "after": after_summary,
        "top1_gain": int(after_summary["top1"]) - int(before_summary["top1"]),
        "top10_gain": int(after_summary["top10"]) - int(before_summary["top10"]),
        "top100_gain": int(after_summary["top100"]) - int(before_summary["top100"]),
        "rank_gain_sum": int(sum(gains)) if gains else 0,
        "rank_gain_avg_survivors": round_float(float(np.mean(gains)), 3) if gains else None,
    }


def sanitize_issue_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    cleaned = []
    for row in rows:
        cleaned.append({key: value for key, value in row.items() if not key.startswith("_")})
    return cleaned


def build_period_rows(
    *,
    args: argparse.Namespace,
    period: dict[str, str],
    right_tail_ids: set[str],
) -> dict[str, Any]:
    period_args = copy(args)
    period_args.phase = period["phase"]
    period_args.start = period["start"]
    period_args.end = period["end"]
    runtime = build_runtime(period_args)
    variant_by_id = {str(item["candidate_id"]): item for item in STRATEGY_VARIANTS}
    if str(args.candidate_id) not in variant_by_id:
        raise SystemExit(f"Unknown candidate_id: {args.candidate_id}")
    variant = variant_by_id[str(args.candidate_id)]

    fronts = runtime["entity_selector"]["fronts"]
    front4_payload = build_front4_index(fronts)
    skeletons = front4_payload["skeletons"]
    skeleton_masks = mask_for_skeletons(skeletons)
    static_features = build_static_features(front4_payload, skeleton_masks)

    issue_ids = [str(value) for value in runtime["entity_cache"]["issue_ids"].tolist()]
    draw_dates = [str(value) for value in runtime["entity_cache"]["draw_date_strs"].tolist()]
    truth_fronts = runtime["entity_cache"]["truth_fronts"]
    rows: list[dict[str, Any]] = []
    for row_index, issue_id in enumerate(issue_ids):
        truth_front = [int(value) for value in truth_fronts[row_index].tolist()]
        true_ids = true_skeleton_ids(truth_front, front4_payload["skeleton_index"])
        scores = direct_front4_scores(
            row_index=row_index,
            variant=variant,
            runtime=runtime,
            front4_payload=front4_payload,
            skeleton_masks=skeleton_masks,
            score_mode=str(args.score_mode),
        )
        order = order_desc(scores)
        features = build_issue_features(
            row_index=row_index,
            runtime=runtime,
            static_features=static_features,
            skeletons=skeletons,
            skeleton_masks=skeleton_masks,
        )
        predicates = predicate_masks(features)
        true_rank_pairs = [(rank_desc(scores, skeleton_id), int(skeleton_id)) for skeleton_id in true_ids]
        best_rank, best_true_id = min(true_rank_pairs, key=lambda item: (item[0], -float(scores[item[1]])))
        blocker_ids = order[: max(0, int(best_rank) - 1)]
        blocker_ids = np.asarray([int(item) for item in blocker_ids if int(item) not in set(true_ids)], dtype=np.int64)
        top_blockers = blocker_ids[: int(args.blocker_sample_limit)].tolist()
        rows.append(
            {
                "phase": period["phase"],
                "period_start": period["start"],
                "period_end": period["end"],
                "issue_id": issue_id,
                "draw_date": draw_dates[row_index],
                "candidate_id": str(args.candidate_id),
                "score_mode": str(args.score_mode),
                "is_right_tail_sample": issue_id in right_tail_ids,
                "truth_front": truth_front,
                "true_front4_ids": [int(item) for item in true_ids],
                "true_front4_ranks": [int(rank) for rank, _ in sorted(true_rank_pairs)],
                "best_true_front4_rank": int(best_rank),
                "best_true_front4_id": int(best_true_id),
                "best_true_front4": [int(value) for value in skeletons[int(best_true_id)].tolist()],
                "best_true_score": round_float(scores[int(best_true_id)]),
                "blocker_count_before_best_true": int(blocker_ids.size),
                "best_true_features": feature_snapshot(features, int(best_true_id)),
                "top_blocker_features": [
                    {
                        "skeleton_id": int(skeleton_id),
                        "front4": [int(value) for value in skeletons[int(skeleton_id)].tolist()],
                        "score": round_float(scores[int(skeleton_id)]),
                        "features": feature_snapshot(features, int(skeleton_id)),
                    }
                    for skeleton_id in top_blockers
                ],
                "_scores": scores,
                "_score_count": int(scores.shape[0]),
                "_true_ids": [int(item) for item in true_ids],
                "_predicate_masks": predicates,
                "_skeletons": skeletons,
                "_features": features,
            }
        )
    return {
        "period": period,
        "front4_space_count": int(skeletons.shape[0]),
        "rows": rows,
        "rank_summary": summarize_issue_rows(rows),
    }


def load_right_tail_ids(path: str) -> set[str]:
    ids = set(RIGHT_TAIL_2026)
    p = Path(path)
    if p.exists():
        for row in read_jsonl(p):
            ids.add(str(row.get("issue_id")))
    return ids


def build_cut_summaries(
    rows: list[dict[str, Any]],
    train_rows: list[dict[str, Any]],
    validation_rows: list[dict[str, Any]],
    focus_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    predicate_names = sorted(rows[0]["_predicate_masks"]) if rows else []
    evaluations: list[dict[str, Any]] = []
    for name in predicate_names:
        all_eval = evaluate_cut_rows(rows, [name])
        train_eval = evaluate_cut_rows(train_rows, [name]) if train_rows else None
        validation_eval = evaluate_cut_rows(validation_rows, [name]) if validation_rows else None
        focus_eval = evaluate_cut_rows(focus_rows, [name]) if focus_rows else None
        evaluations.append(
            {
                "cut_name": name,
                "all": all_eval,
                "train": train_eval,
                "validation": validation_eval,
                "focus_right_tail": focus_eval,
            }
        )
    top_train_safe = sorted(
        [
            item
            for item in evaluations
            if item["train"] is not None
            and int(item["train"]["truth_killed_count"]) == 0
        ],
        key=lambda item: (
            -int(item["train"]["rank_gain_sum"]),
            -int(item["validation"]["rank_gain_sum"] if item["validation"] else 0),
            str(item["cut_name"]),
        ),
    )[:15]
    top_focus_safe = sorted(
        [
            item
            for item in evaluations
            if item["focus_right_tail"] is not None
            and int(item["focus_right_tail"]["truth_killed_count"]) == 0
            and int(item["all"]["truth_killed_count"]) <= max(1, int(len(rows) * 0.08))
        ],
        key=lambda item: (
            -int(item["focus_right_tail"]["rank_gain_sum"]),
            int(item["all"]["truth_killed_count"]),
            -int(item["all"]["rank_gain_sum"]),
            str(item["cut_name"]),
        ),
    )[:15]

    train_greedy: list[str] = []
    train_greedy_steps: list[dict[str, Any]] = []
    train_remaining = set(predicate_names)
    current_train = evaluate_cut_rows(train_rows, train_greedy) if train_rows else None
    current_train_gain = int(current_train["rank_gain_sum"]) if current_train else 0
    for _ in range(4):
        best: dict[str, Any] | None = None
        for name in sorted(train_remaining):
            names = [*train_greedy, name]
            train_eval = evaluate_cut_rows(train_rows, names) if train_rows else None
            if train_eval is None:
                continue
            if int(train_eval["truth_killed_count"]) > 0:
                continue
            gain = int(train_eval["rank_gain_sum"])
            if gain <= current_train_gain:
                continue
            validation_eval = evaluate_cut_rows(validation_rows, names) if validation_rows else None
            focus_eval = evaluate_cut_rows(focus_rows, names) if focus_rows else None
            all_eval = evaluate_cut_rows(rows, names)
            candidate = {
                "cut_names": names,
                "all": all_eval,
                "train": train_eval,
                "validation": validation_eval,
                "focus_right_tail": focus_eval,
            }
            if best is None or (
                gain,
                int(validation_eval["rank_gain_sum"] if validation_eval else 0),
                -int(validation_eval["truth_killed_count"] if validation_eval else 0),
                str(name),
            ) > (
                int(best["train"]["rank_gain_sum"]),
                int(best["validation"]["rank_gain_sum"] if best["validation"] else 0),
                -int(best["validation"]["truth_killed_count"] if best["validation"] else 0),
                str(best["cut_names"][-1]),
            ):
                best = candidate
        if best is None:
            break
        train_greedy = list(best["cut_names"])
        train_remaining -= {train_greedy[-1]}
        current_train_gain = int(best["train"]["rank_gain_sum"])
        train_greedy_steps.append(best)

    focus_greedy: list[str] = []
    focus_greedy_steps: list[dict[str, Any]] = []
    remaining = set(predicate_names)
    current_focus = evaluate_cut_rows(focus_rows, focus_greedy) if focus_rows else None
    current_gain = int(current_focus["rank_gain_sum"]) if current_focus else 0
    for _ in range(4):
        best: dict[str, Any] | None = None
        for name in sorted(remaining):
            names = [*focus_greedy, name]
            all_eval = evaluate_cut_rows(rows, names)
            train_eval = evaluate_cut_rows(train_rows, names) if train_rows else None
            validation_eval = evaluate_cut_rows(validation_rows, names) if validation_rows else None
            focus_eval = evaluate_cut_rows(focus_rows, names) if focus_rows else None
            if focus_eval is None:
                continue
            if int(focus_eval["truth_killed_count"]) > 0:
                continue
            if int(all_eval["truth_killed_count"]) > max(1, int(len(rows) * 0.12)):
                continue
            gain = int(focus_eval["rank_gain_sum"])
            if gain <= current_gain:
                continue
            candidate = {
                "cut_names": names,
                "all": all_eval,
                "train": train_eval,
                "validation": validation_eval,
                "focus_right_tail": focus_eval,
            }
            if best is None or (
                gain,
                -int(all_eval["truth_killed_count"]),
                int(all_eval["rank_gain_sum"]),
            ) > (
                int(best["focus_right_tail"]["rank_gain_sum"]),
                -int(best["all"]["truth_killed_count"]),
                int(best["all"]["rank_gain_sum"]),
            ):
                best = candidate
        if best is None:
            break
        focus_greedy = list(best["cut_names"])
        remaining -= {focus_greedy[-1]}
        current_gain = int(best["focus_right_tail"]["rank_gain_sum"])
        focus_greedy_steps.append(best)

    return {
        "single_cut_evaluations": evaluations,
        "top_train_safe_single_cuts": top_train_safe,
        "top_focus_safe_single_cuts": top_focus_safe,
        "greedy_train_safe_cut_steps": train_greedy_steps,
        "greedy_focus_oracle_cut_steps": focus_greedy_steps,
    }


def markdown_report(payload: dict[str, Any]) -> str:
    lines = [
        "# Front4 True-vs-Fake Cut Experiment",
        "",
        f"- created_at: {payload['created_at']}",
        f"- candidate_id: {payload['candidate_id']}",
        f"- score_mode: {payload['score_mode']}",
        f"- scope: pure front4 only; no fifth number, no back-zone pair.",
        f"- front4_space_count: {payload['front4_space_count']}",
        f"- train_phase: {payload['train_phase']}",
        f"- validation_phase: {payload['validation_phase']}",
        "",
        "## Rank Summary",
        "",
        f"- combined: {payload['combined_rank_summary']}",
        f"- train: {payload['train_rank_summary']}",
        f"- validation: {payload['validation_rank_summary']}",
        f"- focus_right_tail_2026: {payload['focus_rank_summary']}",
        "",
        "## Period Summary",
        "",
        "| period | issues | top1 | top10 | top100 | top500 | top1000 | top2000 | top5000 | median | avg | worst |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for period in payload["periods"]:
        summary = period["rank_summary"]
        lines.append(
            f"| {period['period']['phase']} | {summary['issue_count']} | {summary['top1']} | "
            f"{summary['top10']} | {summary['top100']} | {summary['top500']} | "
            f"{summary['top1000']} | {summary['top2000']} | {summary['top5000']} | "
            f"{summary['median_rank']} | {summary['avg_rank']} | {summary['worst_rank']} |"
        )
    lines.extend(
        [
            "",
            "## Focus Right-Tail Rows",
            "",
            "| issue | rank | truth_front | best_true_front4 | score | blocker_count | true_features | top_blockers |",
            "|---|---:|---|---|---:|---:|---|---|",
        ]
    )
    for row in payload["focus_rows"]:
        blockers = [
            {
                "front4": blocker["front4"],
                "features": {
                    key: blocker["features"].get(key)
                    for key in ("tail_run_len", "tail_group_count", "entity_run_len", "sum", "span", "hot_top10_count")
                },
            }
            for blocker in row["top_blocker_features"][:3]
        ]
        lines.append(
            f"| {row['issue_id']} | {row['best_true_front4_rank']} | {row['truth_front']} | "
            f"{row['best_true_front4']} | {row['best_true_score']} | {row['blocker_count_before_best_true']} | "
            f"{row['best_true_features']} | {blockers} |"
        )
    lines.extend(
        [
            "",
            "## Top Train-Safe Single Cuts",
            "",
            "| cut | train killed | train top1 | train top10 | train gain | validation killed | validation top1 | validation top10 | validation gain | focus top1 | focus top10 | focus gain |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for item in payload["cut_summary"]["top_train_safe_single_cuts"]:
        train = item["train"]
        validation = item["validation"]
        focus = item["focus_right_tail"]
        lines.append(
            f"| {item['cut_name']} | {train['truth_killed_count']} | {train['after']['top1']} | "
            f"{train['after']['top10']} | {train['rank_gain_sum']} | {validation['truth_killed_count']} | "
            f"{validation['after']['top1']} | {validation['after']['top10']} | {validation['rank_gain_sum']} | "
            f"{focus['after']['top1']} | {focus['after']['top10']} | {focus['rank_gain_sum']} |"
        )
    lines.extend(
        [
            "",
            "## Top Focus-Safe Single Cuts (Diagnostic Only)",
            "",
            "| cut | focus killed | focus top1 | focus top10 | focus gain | focus after median | focus after top1000 | all killed | all gain | all after median |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for item in payload["cut_summary"]["top_focus_safe_single_cuts"]:
        focus = item["focus_right_tail"]
        all_eval = item["all"]
        lines.append(
            f"| {item['cut_name']} | {focus['truth_killed_count']} | {focus['after']['top1']} | "
            f"{focus['after']['top10']} | {focus['rank_gain_sum']} | {focus['after']['median_rank']} | {focus['after']['top1000']} | "
            f"{all_eval['truth_killed_count']} | {all_eval['rank_gain_sum']} | {all_eval['after']['median_rank']} |"
        )
    lines.extend(
        [
            "",
            "## Greedy Train-Safe Cut Steps",
            "",
            "| step | cuts | train killed | train top1 | train top10 | validation killed | validation top1 | validation top10 | focus top1 | focus top10 | focus median |",
            "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for index, item in enumerate(payload["cut_summary"]["greedy_train_safe_cut_steps"], start=1):
        train = item["train"]
        validation = item["validation"]
        focus = item["focus_right_tail"]
        lines.append(
            f"| {index} | {item['cut_names']} | {train['truth_killed_count']} | {train['after']['top1']} | "
            f"{train['after']['top10']} | {validation['truth_killed_count']} | {validation['after']['top1']} | "
            f"{validation['after']['top10']} | {focus['after']['top1']} | {focus['after']['top10']} | "
            f"{focus['after']['median_rank']} |"
        )
    lines.extend(
        [
            "",
            "## Greedy Focus-Oracle Cut Steps (Diagnostic Only)",
            "",
            "| step | cuts | focus killed | focus top1 | focus top10 | focus gain | focus after median | focus after top1000 | all killed | all after median |",
            "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for index, item in enumerate(payload["cut_summary"]["greedy_focus_oracle_cut_steps"], start=1):
        focus = item["focus_right_tail"]
        all_eval = item["all"]
        lines.append(
            f"| {index} | {item['cut_names']} | {focus['truth_killed_count']} | {focus['after']['top1']} | "
            f"{focus['after']['top10']} | {focus['rank_gain_sum']} | {focus['after']['median_rank']} | {focus['after']['top1000']} | "
            f"{all_eval['truth_killed_count']} | {all_eval['after']['median_rank']} |"
        )
    lines.extend(
        [
            "",
            "## Feature Contrast: Focus Right-Tail True Best vs Top Blockers",
            "",
        ]
    )
    for key, value in payload["focus_feature_contrast"].items():
        lines.append(f"- {key}: {value}")
    lines.append("")
    return "\n".join(lines)


def build_payload(args: argparse.Namespace) -> dict[str, Any]:
    right_tail_ids = load_right_tail_ids(str(args.right_tail_cases))
    period_payloads = [build_period_rows(args=args, period=period, right_tail_ids=right_tail_ids) for period in parse_periods(args.periods)]
    rows = [row for period in period_payloads for row in period["rows"]]
    train_rows = [row for row in rows if str(row["phase"]) == str(args.train_phase)]
    validation_rows = [row for row in rows if str(row["phase"]) == str(args.validation_phase)]
    focus_rows = [row for row in rows if str(row["issue_id"]) in RIGHT_TAIL_2026]
    cut_summary = build_cut_summaries(rows, train_rows, validation_rows, focus_rows)
    payload = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "candidate_id": str(args.candidate_id),
        "score_mode": str(args.score_mode),
        "train_phase": str(args.train_phase),
        "validation_phase": str(args.validation_phase),
        "front4_space_count": period_payloads[0]["front4_space_count"] if period_payloads else None,
        "periods": [
            {"period": period["period"], "rank_summary": period["rank_summary"]}
            for period in period_payloads
        ],
        "combined_rank_summary": summarize_issue_rows(rows),
        "train_rank_summary": summarize_issue_rows(train_rows),
        "validation_rank_summary": summarize_issue_rows(validation_rows),
        "focus_rank_summary": summarize_issue_rows(focus_rows),
        "focus_feature_contrast": feature_contrast(focus_rows),
        "cut_summary": cut_summary,
        "issue_rows": sanitize_issue_rows(rows),
        "focus_rows": sanitize_issue_rows(focus_rows),
    }
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Pure front4 true-vs-fake blocker and cut experiment.")
    parser.add_argument("--source-file", default=None)
    parser.add_argument("--base-report", default=str(DEFAULT_BASE_REPORT))
    parser.add_argument("--periods", default="2025:2025-01-01:2025-12-31,2026:2026-01-01:2026-12-31")
    parser.add_argument("--train-phase", default="2025")
    parser.add_argument("--validation-phase", default="2026")
    parser.add_argument("--candidate-id", default="clean_release_adjusted")
    parser.add_argument("--score-mode", choices=("raw4_only", "direct_front4"), default="direct_front4")
    parser.add_argument("--right-tail-cases", default=str(OUTPUT_DIR / "right_tail_issue_cases_all_latest.jsonl"))
    parser.add_argument("--back-weight", type=float, default=3.0)
    parser.add_argument("--blocker-sample-limit", type=int, default=10)
    args = parser.parse_args()

    payload = build_payload(args)
    run_dir = OUTPUT_DIR / ("front4_true_vs_fake_cut_experiment_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
    run_dir.mkdir(parents=True, exist_ok=True)
    json_path = run_dir / "front4_true_vs_fake_cut_experiment.json"
    md_path = run_dir / "front4_true_vs_fake_cut_experiment.md"
    rows_path = run_dir / "front4_true_vs_fake_cut_experiment_rows.jsonl"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(markdown_report(payload), encoding="utf-8")
    write_jsonl(rows_path, payload["issue_rows"])

    latest_json = OUTPUT_DIR / "front4_true_vs_fake_cut_experiment_latest.json"
    latest_md = OUTPUT_DIR / "front4_true_vs_fake_cut_experiment_latest.md"
    latest_rows = OUTPUT_DIR / "front4_true_vs_fake_cut_experiment_rows_latest.jsonl"
    latest_json.write_text(json_path.read_text(encoding="utf-8"), encoding="utf-8")
    latest_md.write_text(md_path.read_text(encoding="utf-8"), encoding="utf-8")
    latest_rows.write_text(rows_path.read_text(encoding="utf-8"), encoding="utf-8")

    print(
        json.dumps(
            {
                "latest_json": str(latest_json),
                "latest_md": str(latest_md),
                "latest_rows": str(latest_rows),
                "combined_rank_summary": payload["combined_rank_summary"],
                "focus_rank_summary": payload["focus_rank_summary"],
                "top_focus_safe_single_cuts": [
                    {
                        "cut_name": item["cut_name"],
                        "focus": item["focus_right_tail"],
                        "all_truth_killed_count": item["all"]["truth_killed_count"],
                        "all_rank_gain_sum": item["all"]["rank_gain_sum"],
                    }
                    for item in payload["cut_summary"]["top_focus_safe_single_cuts"][:8]
                ],
                "top_train_safe_single_cuts": [
                    {
                        "cut_name": item["cut_name"],
                        "train": item["train"],
                        "validation": item["validation"],
                        "focus_right_tail": item["focus_right_tail"],
                    }
                    for item in payload["cut_summary"]["top_train_safe_single_cuts"][:8]
                ],
                "greedy_train_safe_cut_steps": payload["cut_summary"]["greedy_train_safe_cut_steps"],
                "greedy_focus_oracle_cut_steps": payload["cut_summary"]["greedy_focus_oracle_cut_steps"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
