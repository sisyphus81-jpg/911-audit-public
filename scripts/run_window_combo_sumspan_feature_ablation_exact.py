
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
from scripts.run_window_combo_entity_feature_ablation_exact import (
    WINDOW_VALUES,
    build_cache as build_entity_cache,
    build_static_selector as build_entity_selector,
    cache_digest as entity_cache_digest,
    summarize_result,
)

DEFAULT_BASE_REPORT = ROOT_DIR / "data" / "reports" / "window_combo_entity_feature_exact" / "window_combo_entity_feature_exact_latest.json"
SUMSPAN_FEATURES = (
    {"key": "front_sum", "label": "front_sum"},
    {"key": "front_span", "label": "front_span"},
    {"key": "front_sum_span_pattern", "label": "front_sum_span_pattern"},
    {"key": "combined_sum", "label": "combined_sum"},
    {"key": "combined_span", "label": "combined_span"},
    {"key": "combined_sum_span_pattern", "label": "combined_sum_span_pattern"},
    {"key": "front_back_sum_gap", "label": "front_back_sum_gap"},
)
SPAN_FACTOR = 64
GAP_OFFSET = 64
CTX: dict[str, object] = {}


def load_entity_base_selection(report_path: Path) -> dict[str, object]:
    payload = json.loads(report_path.read_text(encoding="utf-8"))
    best = dict(payload["selection"]["best"])
    return {
        "report_path": str(report_path),
        "window_keys": list(payload["base_window_keys"]),
        "window_combo_name": str(payload["base_window_combo_name"]),
        "base_tail_combo_id": str(payload["base_tail_combo_id"]),
        "base_tail_feature_keys": list(payload["base_tail_feature_keys"]),
        "base_entity_combo_id": str(best["combo_id"]),
        "base_entity_feature_keys": list(best["feature_keys"]),
        "base_entity_feature_labels": list(best["feature_labels"]),
    }


def build_sumspan_selector(*, entity_selector_path: Path, cache_path: Path) -> dict[str, np.ndarray]:
    if cache_path.exists():
        payload = np.load(cache_path, allow_pickle=False)
        return {key: payload[key] for key in payload.files}

    entity_selector = np.load(entity_selector_path, allow_pickle=False)
    fronts = entity_selector["fronts"].astype(np.int16)
    front_sum_by_front = fronts.sum(axis=1).astype(np.int16)
    front_min_by_front = fronts[:, 0].astype(np.int8)
    front_max_by_front = fronts[:, 4].astype(np.int8)
    front_span_by_front = (front_max_by_front - front_min_by_front).astype(np.int8)
    front_sum_span_code_by_front = (
        front_sum_by_front.astype(np.int32) * SPAN_FACTOR + front_span_by_front.astype(np.int32)
    ).astype(np.int32)

    pair_sum_by_pair = PAIR_ARRAY.sum(axis=1).astype(np.int16)
    pair_min_by_pair = PAIR_ARRAY[:, 0].astype(np.int8)
    pair_max_by_pair = PAIR_ARRAY[:, 1].astype(np.int8)

    combined_sum_table = (front_sum_by_front[:, None] + pair_sum_by_pair[None, :]).astype(np.int16)
    combined_span_table = (
        np.maximum(front_max_by_front[:, None], pair_max_by_pair[None, :])
        - np.minimum(front_min_by_front[:, None], pair_min_by_pair[None, :])
    ).astype(np.int8)
    combined_sum_span_code_table = (
        combined_sum_table.astype(np.int32) * SPAN_FACTOR + combined_span_table.astype(np.int32)
    ).astype(np.int32)
    front_back_sum_gap_table = (
        front_sum_by_front[:, None].astype(np.int32) - pair_sum_by_pair[None, :].astype(np.int32) + GAP_OFFSET
    ).astype(np.int16)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        front_sum_by_front=front_sum_by_front,
        front_min_by_front=front_min_by_front,
        front_max_by_front=front_max_by_front,
        front_span_by_front=front_span_by_front,
        front_sum_span_code_by_front=front_sum_span_code_by_front,
        pair_sum_by_pair=pair_sum_by_pair,
        pair_min_by_pair=pair_min_by_pair,
        pair_max_by_pair=pair_max_by_pair,
        combined_sum_table=combined_sum_table,
        combined_span_table=combined_span_table,
        combined_sum_span_code_table=combined_sum_span_code_table,
        front_back_sum_gap_table=front_back_sum_gap_table,
    )
    payload = np.load(cache_path, allow_pickle=False)
    return {key: payload[key] for key in payload.files}


def feature_flags(feature_mask: int) -> np.ndarray:
    return np.array([1 if feature_mask & (1 << idx) else 0 for idx in range(len(SUMSPAN_FEATURES))], dtype=np.int8)


def sumspan_cache_digest(
    source_hash: str,
    latest_issue: str,
    period_start: str,
    period_end: str,
    base_windows: list[str],
    base_tail_feature_keys: list[str],
    base_entity_feature_keys: list[str],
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
        "base_entity_feature_keys": base_entity_feature_keys,
        "sumspan_features": SUMSPAN_FEATURES,
        "pair": pair_cfg,
        "front": front_cfg,
    }
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()[:16]

def build_sumspan_cache(
    *,
    draws,
    draw_dates,
    selector: dict[str, np.ndarray],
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
    window_weights = np.full(len(base_windows), 1.0 / max(1, len(base_windows)), dtype=np.float32)

    front_sum_size = int(selector["front_sum_by_front"].max()) + 1
    front_span_size = int(selector["front_span_by_front"].max()) + 1
    front_pattern_size = int(selector["front_sum_span_code_by_front"].max()) + 1
    combined_sum_size = int(selector["combined_sum_table"].max()) + 1
    combined_span_size = int(selector["combined_span_table"].max()) + 1
    combined_pattern_size = int(selector["combined_sum_span_code_table"].max()) + 1
    gap_size = int(selector["front_back_sum_gap_table"].max()) + 1

    front_sum_bonus = np.zeros((issue_count, front_sum_size), dtype=np.float32)
    front_span_bonus = np.zeros((issue_count, front_span_size), dtype=np.float32)
    front_pattern_bonus = np.zeros((issue_count, front_pattern_size), dtype=np.float32)
    combined_sum_bonus = np.zeros((issue_count, combined_sum_size), dtype=np.float32)
    combined_span_bonus = np.zeros((issue_count, combined_span_size), dtype=np.float32)
    combined_pattern_bonus = np.zeros((issue_count, combined_pattern_size), dtype=np.float32)
    front_back_sum_gap_bonus = np.zeros((issue_count, gap_size), dtype=np.float32)

    for row_index, draw_index in enumerate(issue_indices):
        for scalar, window_key in zip(window_weights.tolist(), base_windows):
            hist_idx = hist_draws(draw_index, int(WINDOW_VALUES[window_key]))
            history_fronts = [draws[i].front_numbers for i in hist_idx if len(draws[i].front_numbers) == 5]
            history_pairs = [draws[i].back_numbers for i in hist_idx]
            front_matrix = np.array(history_fronts, dtype=np.int16) if history_fronts else np.zeros((0, 5), dtype=np.int16)
            pair_matrix = np.array(history_pairs, dtype=np.int16) if history_pairs else np.zeros((0, 2), dtype=np.int16)

            if len(front_matrix) > 0:
                front_sum_slice = front_matrix.sum(axis=1).astype(np.int32)
                front_span_slice = (front_matrix[:, 4] - front_matrix[:, 0]).astype(np.int32)
                front_pattern_slice = front_sum_slice * SPAN_FACTOR + front_span_slice
                pair_sum_slice = pair_matrix.sum(axis=1).astype(np.int32)
                combined_sum_slice = front_sum_slice + pair_sum_slice
                combined_span_slice = (
                    np.maximum(front_matrix[:, 4], pair_matrix[:, 1]) - np.minimum(front_matrix[:, 0], pair_matrix[:, 0])
                ).astype(np.int32)
                combined_pattern_slice = combined_sum_slice * SPAN_FACTOR + combined_span_slice
                gap_slice = front_sum_slice - pair_sum_slice + GAP_OFFSET
            else:
                front_sum_slice = np.zeros(0, dtype=np.int32)
                front_span_slice = np.zeros(0, dtype=np.int32)
                front_pattern_slice = np.zeros(0, dtype=np.int32)
                combined_sum_slice = np.zeros(0, dtype=np.int32)
                combined_span_slice = np.zeros(0, dtype=np.int32)
                combined_pattern_slice = np.zeros(0, dtype=np.int32)
                gap_slice = np.zeros(0, dtype=np.int32)

            scale = float(scalar)
            front_sum_bonus[row_index] += scale * centered_log_bonus(np.bincount(front_sum_slice, minlength=front_sum_size), alpha=1.0)
            front_span_bonus[row_index] += scale * centered_log_bonus(np.bincount(front_span_slice, minlength=front_span_size), alpha=1.0)
            front_pattern_bonus[row_index] += scale * centered_log_bonus(np.bincount(front_pattern_slice, minlength=front_pattern_size), alpha=0.1)
            combined_sum_bonus[row_index] += scale * centered_log_bonus(np.bincount(combined_sum_slice, minlength=combined_sum_size), alpha=1.0)
            combined_span_bonus[row_index] += scale * centered_log_bonus(np.bincount(combined_span_slice, minlength=combined_span_size), alpha=1.0)
            combined_pattern_bonus[row_index] += scale * centered_log_bonus(np.bincount(combined_pattern_slice, minlength=combined_pattern_size), alpha=0.1)
            front_back_sum_gap_bonus[row_index] += scale * centered_log_bonus(np.bincount(gap_slice, minlength=gap_size), alpha=1.0)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        front_sum_bonus=front_sum_bonus,
        front_span_bonus=front_span_bonus,
        front_pattern_bonus=front_pattern_bonus,
        combined_sum_bonus=combined_sum_bonus,
        combined_span_bonus=combined_span_bonus,
        combined_pattern_bonus=combined_pattern_bonus,
        front_back_sum_gap_bonus=front_back_sum_gap_bonus,
    )
    payload = np.load(cache_path, allow_pickle=False)
    return {key: payload[key] for key in payload.files}


def init_worker(
    entity_cache_path: str,
    entity_selector_path: str,
    sumspan_cache_path: str,
    sumspan_selector_path: str,
    back_weight: float,
    base_tail_feature_keys: list[str],
    base_entity_feature_keys: list[str],
) -> None:
    entity_payload = np.load(entity_cache_path, allow_pickle=False)
    entity_selector = np.load(entity_selector_path, allow_pickle=False)
    sumspan_payload = np.load(sumspan_cache_path, allow_pickle=False)
    sumspan_selector = np.load(sumspan_selector_path, allow_pickle=False)
    CTX.clear()
    CTX.update({key: entity_payload[key] for key in entity_payload.files})
    CTX["entity_selector"] = {key: entity_selector[key] for key in entity_selector.files}
    CTX["sumspan_payload"] = {key: sumspan_payload[key] for key in sumspan_payload.files}
    CTX["sumspan_selector"] = {key: sumspan_selector[key] for key in sumspan_selector.files}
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


def build_sumspan_cases() -> list[dict[str, object]]:
    cases = [{"combo_id": "sumspan_000", "combo_name": "baseline_plus_tail202_entity012", "feature_mask": 0, "feature_keys": [], "feature_labels": []}]
    for mask in range(1, 1 << len(SUMSPAN_FEATURES)):
        keys = [SUMSPAN_FEATURES[idx]["key"] for idx in range(len(SUMSPAN_FEATURES)) if mask & (1 << idx)]
        labels = [SUMSPAN_FEATURES[idx]["label"] for idx in range(len(SUMSPAN_FEATURES)) if mask & (1 << idx)]
        cases.append({"combo_id": f"sumspan_{mask:03d}", "combo_name": "+".join(keys), "feature_mask": int(mask), "feature_keys": keys, "feature_labels": labels})
    return cases

def evaluate_case(case: dict[str, object], include_rows: bool) -> tuple[dict[str, object], list[dict[str, object]] | None]:
    entity_selector = CTX["entity_selector"]
    sumspan_selector = CTX["sumspan_selector"]
    sumspan_payload = CTX["sumspan_payload"]
    base_tail_flags = dict(CTX["base_tail_flags"])
    base_entity_flags = dict(CTX["base_entity_flags"])
    back_weight = float(CTX["back_weight"])
    fronts = entity_selector["fronts"]
    tail_masks = entity_selector["tail_masks"]
    issue_count = int(CTX["truth_fronts"].shape[0])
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
    sumspan_flags = feature_flags(int(case["feature_mask"]))

    for issue_index in range(issue_count):
        number_scores = np.maximum(CTX["front_raw"][issue_index], EPS)
        front_log_scores = (
            np.log(number_scores[fronts[:, 0] - 1])
            + np.log(number_scores[fronts[:, 1] - 1])
            + np.log(number_scores[fronts[:, 2] - 1])
            + np.log(number_scores[fronts[:, 3] - 1])
            + np.log(number_scores[fronts[:, 4] - 1])
        ).astype(np.float32)

        front_bonus = np.zeros(fronts.shape[0], dtype=np.float32)
        if base_tail_flags["front_tail_len"]:
            front_bonus += CTX["base_tail_front_len_bonus"][issue_index][entity_selector["front_tail_len_by_front"]]
        if base_tail_flags["front_tail_mask"]:
            front_bonus += CTX["base_tail_front_mask_bonus"][issue_index][tail_masks]
        if base_entity_flags["front_entity_run_len"]:
            front_bonus += CTX["front_entity_len_bonus"][issue_index][entity_selector["front_entity_len"]]
        if base_entity_flags["front_entity_run_pattern"]:
            front_bonus += CTX["front_entity_pattern_bonus"][issue_index][entity_selector["front_entity_pattern_id"]]
        if base_entity_flags["front_entity_group_count"]:
            front_bonus += CTX["front_entity_group_bonus"][issue_index][entity_selector["front_entity_group_count"]]
        if sumspan_flags[0]:
            front_bonus += sumspan_payload["front_sum_bonus"][issue_index][sumspan_selector["front_sum_by_front"]]
        if sumspan_flags[1]:
            front_bonus += sumspan_payload["front_span_bonus"][issue_index][sumspan_selector["front_span_by_front"]]
        if sumspan_flags[2]:
            front_bonus += sumspan_payload["front_pattern_bonus"][issue_index][sumspan_selector["front_sum_span_code_by_front"]]

        pair_scores = np.maximum(CTX["pair_raw"][issue_index], 0.0)
        pair_log_scores = np.full(len(PAIR_ARRAY), -np.inf, dtype=np.float32)
        positive = pair_scores > 0.0
        pair_log_scores[positive] = np.log(pair_scores[positive]).astype(np.float32)

        combined_bonus = np.zeros((fronts.shape[0], len(PAIR_ARRAY)), dtype=np.float32)
        if base_tail_flags["combined_tail_group_count"]:
            combined_bonus += CTX["base_tail_combined_group_bonus"][issue_index][entity_selector["tail_combined_group_table"]]
        if base_tail_flags["cross_zone_bridge"]:
            combined_bonus += CTX["base_tail_bridge_bonus"][issue_index][entity_selector["tail_bridge_table"]]
        if base_entity_flags["combined_entity_run_len"]:
            combined_bonus += CTX["combined_entity_len_bonus"][issue_index][entity_selector["combined_entity_len_table"]]
        if base_entity_flags["combined_entity_group_count"]:
            combined_bonus += CTX["combined_entity_group_bonus"][issue_index][entity_selector["combined_entity_group_count_table"]]
        if base_entity_flags["cross_zone_entity_bridge"]:
            combined_bonus += CTX["entity_bridge_bonus"][issue_index][entity_selector["combined_entity_bridge_table"]]
        if sumspan_flags[3]:
            combined_bonus += sumspan_payload["combined_sum_bonus"][issue_index][sumspan_selector["combined_sum_table"]]
        if sumspan_flags[4]:
            combined_bonus += sumspan_payload["combined_span_bonus"][issue_index][sumspan_selector["combined_span_table"]]
        if sumspan_flags[5]:
            combined_bonus += sumspan_payload["combined_pattern_bonus"][issue_index][sumspan_selector["combined_sum_span_code_table"]]
        if sumspan_flags[6]:
            combined_bonus += sumspan_payload["front_back_sum_gap_bonus"][issue_index][sumspan_selector["front_back_sum_gap_table"]]

        total_scores = (front_log_scores[:, None] + front_bonus[:, None] + combined_bonus + float(back_weight) * pair_log_scores[None, :]).astype(np.float32)
        if base_entity_flags["gate_combined_entity_run"]:
            total_scores = np.where(entity_selector["combined_entity_has_run_table"], total_scores, -np.inf)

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
            rows.append({
                "issue_id": str(CTX["issue_ids"][issue_index]),
                "draw_date": str(CTX["draw_date_strs"][issue_index]),
                "ticket_front": list(chosen_front),
                "ticket_back": list(chosen_pair),
                "truth_front": list(truth_front),
                "truth_back": list(truth_back),
                "front_hits": front_hits,
                "back_hits": back_hits,
                "prize_level": prize_level,
                "ticket_revenue": round(ticket_revenue, 6),
                "ticket_profit": round(ticket_profit, 6),
            })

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
    return [evaluate_case(case, include_rows=False)[0] for case in task["cases"]]


def run_period(*, entity_cache_path: Path, entity_selector_path: Path, sumspan_cache_path: Path, sumspan_selector_path: Path, base_tail_feature_keys: list[str], base_entity_feature_keys: list[str], back_weight: float, workers: int, chunk_size: int) -> dict[str, object]:
    cases = build_sumspan_cases()
    case_lookup = {str(case["combo_id"]): case for case in cases}
    tasks = [{"cases": cases[start : start + max(1, int(chunk_size))]} for start in range(0, len(cases), max(1, int(chunk_size)))]
    ranked_results: list[dict[str, object]] = []
    with ProcessPoolExecutor(max_workers=max(1, int(workers)), initializer=init_worker, initargs=(str(entity_cache_path), str(entity_selector_path), str(sumspan_cache_path), str(sumspan_selector_path), float(back_weight), list(base_tail_feature_keys), list(base_entity_feature_keys))) as executor:
        future_map = {executor.submit(eval_chunk, task): task for task in tasks}
        for future in as_completed(future_map):
            ranked_results.extend(future.result())
    ranked_results = sorted(ranked_results, key=combo_rank_key, reverse=True)
    best_case = case_lookup[str(ranked_results[0]["combo_id"])]
    init_worker(str(entity_cache_path), str(entity_selector_path), str(sumspan_cache_path), str(sumspan_selector_path), float(back_weight), list(base_tail_feature_keys), list(base_entity_feature_keys))
    best_summary, best_rows = evaluate_case(best_case, include_rows=True)
    return {"result_count": len(ranked_results), "ranked_results": ranked_results, "best": best_summary, "best_rows": best_rows}

def build_prediction(*, draws, entity_selector: dict[str, np.ndarray], sumspan_selector: dict[str, np.ndarray], base_windows: list[str], base_tail_feature_keys: list[str], base_entity_feature_keys: list[str], case: dict[str, object], pair_cfg: dict[str, object], front_cfg: dict[str, object], back_weight: float) -> dict[str, object]:
    front_raw = np.zeros(35, dtype=np.float64)
    pair_raw = np.zeros(66, dtype=np.float64)
    base_tail_front_len_bonus = np.zeros(6, dtype=np.float64)
    base_tail_front_mask_bonus = np.zeros(1 << 10, dtype=np.float64)
    base_tail_combined_group_bonus = np.zeros(8, dtype=np.float64)
    base_tail_bridge_bonus = np.zeros(2, dtype=np.float64)
    front_entity_len_bonus = np.zeros(6, dtype=np.float64)
    combined_entity_len_bonus = np.zeros(8, dtype=np.float64)
    front_entity_pattern_bonus = np.zeros(len(entity_selector["front_entity_pattern_codes"]), dtype=np.float64)
    front_entity_group_bonus = np.zeros(6, dtype=np.float64)
    combined_entity_group_bonus = np.zeros(8, dtype=np.float64)
    entity_bridge_bonus = np.zeros(2, dtype=np.float64)
    front_sum_bonus = np.zeros(int(sumspan_selector["front_sum_by_front"].max()) + 1, dtype=np.float64)
    front_span_bonus = np.zeros(int(sumspan_selector["front_span_by_front"].max()) + 1, dtype=np.float64)
    front_pattern_bonus = np.zeros(int(sumspan_selector["front_sum_span_code_by_front"].max()) + 1, dtype=np.float64)
    combined_sum_bonus = np.zeros(int(sumspan_selector["combined_sum_table"].max()) + 1, dtype=np.float64)
    combined_span_bonus = np.zeros(int(sumspan_selector["combined_span_table"].max()) + 1, dtype=np.float64)
    combined_pattern_bonus = np.zeros(int(sumspan_selector["combined_sum_span_code_table"].max()) + 1, dtype=np.float64)
    front_back_sum_gap_bonus = np.zeros(int(sumspan_selector["front_back_sum_gap_table"].max()) + 1, dtype=np.float64)
    weight = 1.0 / max(1, len(base_windows))

    from scripts.run_window_combo_entity_feature_ablation_exact import batch_run_stats, numbers_to_mask_batch, pair_neighbor_mask

    for window_key in base_windows:
        idx = hist_draws(len(draws), int(WINDOW_VALUES[window_key]))
        history_fronts = [draws[i].front_numbers for i in idx if len(draws[i].front_numbers) == 5]
        history_pairs = [draws[i].back_numbers for i in idx]
        pair_prediction = predict_pair_dirichlet(history_pairs, window=max(1, len(history_pairs)), decay=float(pair_cfg.get("decay", 0.01)), gamma=float(pair_cfg.get("gamma", 1.0)), topk=66, recency_layers=None)
        front_prediction = predict_front_dirichlet(history_fronts, window=max(1, len(history_fronts)), decay=float(front_cfg.get("decay", 0.01)), alpha=float(front_cfg.get("alpha", 1.0)), gap_beta=0.0, number_pool_size=int(front_cfg.get("number_pool_size", 8)), topk=1, recency_layers=None, include_history_fronts=False)
        for number in range(1, 36):
            front_raw[number - 1] += weight * float(front_prediction.number_scores.get(number, 0.0))
        for pair_index, pair in enumerate(PAIR_ARRAY.tolist()):
            pair_raw[pair_index] += weight * float(pair_prediction.pair_scores.get(tuple(int(v) for v in pair), 0.0))

        front_tail_slice = np.array([tail_digit_mask(front) for front in history_fronts], dtype=np.uint16)
        combined_tail_slice = np.array([tail_digit_mask(tuple(draws[i].front_numbers) + tuple(draws[i].back_numbers)) for i in idx], dtype=np.uint16)
        tail_bridge_slice = np.array([int(has_cross_zone_bridge(tail_digit_mask(draws[i].front_numbers), tail_digit_mask(draws[i].back_numbers))) for i in idx], dtype=np.int8)
        base_tail_front_len_bonus += weight * centered_log_bonus(np.bincount(MASK_LONGEST_RUN[front_tail_slice], minlength=6), alpha=1.0)
        base_tail_front_mask_bonus += weight * centered_log_bonus(np.bincount(front_tail_slice, minlength=1 << 10), alpha=0.1)
        base_tail_combined_group_bonus += weight * centered_log_bonus(np.bincount(MASK_GROUP_COUNT[combined_tail_slice], minlength=8), alpha=1.0)
        base_tail_bridge_bonus += weight * centered_log_bonus(np.bincount(tail_bridge_slice, minlength=2), alpha=1.0)

        front_matrix = np.array(history_fronts, dtype=np.int16) if history_fronts else np.zeros((0, 5), dtype=np.int16)
        pair_matrix = np.array(history_pairs, dtype=np.int16) if history_pairs else np.zeros((0, 2), dtype=np.int16)
        if len(front_matrix) > 0:
            front_entity_masks = numbers_to_mask_batch(front_matrix)
            combined_entity_masks = np.bitwise_or(front_entity_masks, numbers_to_mask_batch(pair_matrix))
            entity_bridge_slice = np.zeros(len(idx), dtype=np.int8)
            for local_index, hist_draw_index in enumerate(idx):
                front_mask_value = int(numbers_to_mask_batch(np.array([draws[hist_draw_index].front_numbers], dtype=np.int16))[0])
                neighbor_mask = int(pair_neighbor_mask(tuple(draws[hist_draw_index].back_numbers)))
                entity_bridge_slice[local_index] = int((front_mask_value & neighbor_mask) > 0)
            front_len_slice, front_group_slice, front_pattern_code_slice, _ = batch_run_stats(front_entity_masks)
            combined_len_slice, combined_group_slice, _, _ = batch_run_stats(combined_entity_masks)
            front_pattern_ids = np.searchsorted(entity_selector["front_entity_pattern_codes"], front_pattern_code_slice)
            front_entity_len_bonus += weight * centered_log_bonus(np.bincount(front_len_slice, minlength=6), alpha=1.0)
            combined_entity_len_bonus += weight * centered_log_bonus(np.bincount(combined_len_slice, minlength=8), alpha=1.0)
            front_entity_pattern_bonus += weight * centered_log_bonus(np.bincount(front_pattern_ids, minlength=len(entity_selector["front_entity_pattern_codes"])), alpha=1.0)
            front_entity_group_bonus += weight * centered_log_bonus(np.bincount(front_group_slice, minlength=6), alpha=1.0)
            combined_entity_group_bonus += weight * centered_log_bonus(np.bincount(combined_group_slice, minlength=8), alpha=1.0)
            entity_bridge_bonus += weight * centered_log_bonus(np.bincount(entity_bridge_slice, minlength=2), alpha=1.0)
            front_sum_slice = front_matrix.sum(axis=1).astype(np.int32)
            front_span_slice = (front_matrix[:, 4] - front_matrix[:, 0]).astype(np.int32)
            front_pattern_slice = front_sum_slice * SPAN_FACTOR + front_span_slice
            pair_sum_slice = pair_matrix.sum(axis=1).astype(np.int32)
            combined_sum_slice = front_sum_slice + pair_sum_slice
            combined_span_slice = (np.maximum(front_matrix[:, 4], pair_matrix[:, 1]) - np.minimum(front_matrix[:, 0], pair_matrix[:, 0])).astype(np.int32)
            combined_pattern_slice = combined_sum_slice * SPAN_FACTOR + combined_span_slice
            gap_slice = front_sum_slice - pair_sum_slice + GAP_OFFSET
            front_sum_bonus += weight * centered_log_bonus(np.bincount(front_sum_slice, minlength=len(front_sum_bonus)), alpha=1.0)
            front_span_bonus += weight * centered_log_bonus(np.bincount(front_span_slice, minlength=len(front_span_bonus)), alpha=1.0)
            front_pattern_bonus += weight * centered_log_bonus(np.bincount(front_pattern_slice, minlength=len(front_pattern_bonus)), alpha=0.1)
            combined_sum_bonus += weight * centered_log_bonus(np.bincount(combined_sum_slice, minlength=len(combined_sum_bonus)), alpha=1.0)
            combined_span_bonus += weight * centered_log_bonus(np.bincount(combined_span_slice, minlength=len(combined_span_bonus)), alpha=1.0)
            combined_pattern_bonus += weight * centered_log_bonus(np.bincount(combined_pattern_slice, minlength=len(combined_pattern_bonus)), alpha=0.1)
            front_back_sum_gap_bonus += weight * centered_log_bonus(np.bincount(gap_slice, minlength=len(front_back_sum_gap_bonus)), alpha=1.0)

    base_tail_flags = {
        "front_tail_len": "front_tail_len" in base_tail_feature_keys,
        "front_tail_mask": "front_tail_mask" in base_tail_feature_keys,
        "combined_tail_group_count": "combined_tail_group_count" in base_tail_feature_keys,
        "cross_zone_bridge": "cross_zone_bridge" in base_tail_feature_keys,
    }
    base_entity_flags = {
        "gate_combined_entity_run": "gate_combined_entity_run" in base_entity_feature_keys,
        "front_entity_run_len": "front_entity_run_len" in base_entity_feature_keys,
        "combined_entity_run_len": "combined_entity_run_len" in base_entity_feature_keys,
        "front_entity_run_pattern": "front_entity_run_pattern" in base_entity_feature_keys,
        "front_entity_group_count": "front_entity_group_count" in base_entity_feature_keys,
        "combined_entity_group_count": "combined_entity_group_count" in base_entity_feature_keys,
        "cross_zone_entity_bridge": "cross_zone_entity_bridge" in base_entity_feature_keys,
    }
    sumspan_flags = feature_flags(int(case["feature_mask"]))
    excluded_pair = least_frequent_back_pair([tuple(draw.back_numbers) for draw in draws])
    excluded_pair_index = np.array([PAIR_INDEX[excluded_pair]]) if excluded_pair is not None else np.array([-1], dtype=np.int16)
    front_scores = norm_rows(front_raw[None, :])[0]
    pair_scores = norm_rows(pair_raw[None, :], excluded_pair_index)[0]
    number_scores = np.maximum(front_scores, EPS)
    fronts = entity_selector["fronts"]
    tail_masks = entity_selector["tail_masks"]
    front_log_scores = (np.log(number_scores[fronts[:, 0] - 1]) + np.log(number_scores[fronts[:, 1] - 1]) + np.log(number_scores[fronts[:, 2] - 1]) + np.log(number_scores[fronts[:, 3] - 1]) + np.log(number_scores[fronts[:, 4] - 1])).astype(np.float32)
    front_bonus = np.zeros(fronts.shape[0], dtype=np.float32)
    if base_tail_flags["front_tail_len"]:
        front_bonus += base_tail_front_len_bonus[entity_selector["front_tail_len_by_front"]]
    if base_tail_flags["front_tail_mask"]:
        front_bonus += base_tail_front_mask_bonus[tail_masks]
    if base_entity_flags["front_entity_run_len"]:
        front_bonus += front_entity_len_bonus[entity_selector["front_entity_len"]]
    if base_entity_flags["front_entity_run_pattern"]:
        front_bonus += front_entity_pattern_bonus[entity_selector["front_entity_pattern_id"]]
    if base_entity_flags["front_entity_group_count"]:
        front_bonus += front_entity_group_bonus[entity_selector["front_entity_group_count"]]
    if sumspan_flags[0]:
        front_bonus += front_sum_bonus[sumspan_selector["front_sum_by_front"]]
    if sumspan_flags[1]:
        front_bonus += front_span_bonus[sumspan_selector["front_span_by_front"]]
    if sumspan_flags[2]:
        front_bonus += front_pattern_bonus[sumspan_selector["front_sum_span_code_by_front"]]
    pair_positive = np.maximum(pair_scores, 0.0)
    pair_log_scores = np.full(len(pair_scores), -np.inf, dtype=np.float32)
    pair_log_scores[pair_positive > 0.0] = np.log(pair_positive[pair_positive > 0.0]).astype(np.float32)
    combined_bonus = np.zeros((fronts.shape[0], len(PAIR_ARRAY)), dtype=np.float32)
    if base_tail_flags["combined_tail_group_count"]:
        combined_bonus += base_tail_combined_group_bonus[entity_selector["tail_combined_group_table"]]
    if base_tail_flags["cross_zone_bridge"]:
        combined_bonus += base_tail_bridge_bonus[entity_selector["tail_bridge_table"]]
    if base_entity_flags["combined_entity_run_len"]:
        combined_bonus += combined_entity_len_bonus[entity_selector["combined_entity_len_table"]]
    if base_entity_flags["combined_entity_group_count"]:
        combined_bonus += combined_entity_group_bonus[entity_selector["combined_entity_group_count_table"]]
    if base_entity_flags["cross_zone_entity_bridge"]:
        combined_bonus += entity_bridge_bonus[entity_selector["combined_entity_bridge_table"]]
    if sumspan_flags[3]:
        combined_bonus += combined_sum_bonus[sumspan_selector["combined_sum_table"]]
    if sumspan_flags[4]:
        combined_bonus += combined_span_bonus[sumspan_selector["combined_span_table"]]
    if sumspan_flags[5]:
        combined_bonus += combined_pattern_bonus[sumspan_selector["combined_sum_span_code_table"]]
    if sumspan_flags[6]:
        combined_bonus += front_back_sum_gap_bonus[sumspan_selector["front_back_sum_gap_table"]]
    total_scores = (front_log_scores[:, None] + front_bonus[:, None] + combined_bonus + float(back_weight) * pair_log_scores[None, :]).astype(np.float32)
    if base_entity_flags["gate_combined_entity_run"]:
        total_scores = np.where(entity_selector["combined_entity_has_run_table"], total_scores, -np.inf)
    history_exact = {(tuple(draw.front_numbers), tuple(draw.back_numbers)) for draw in draws}
    front_lookup = {tuple(front.tolist()): idx for idx, front in enumerate(fronts)}
    for hist_front, hist_back in history_exact:
        front_idx = front_lookup.get(hist_front)
        pair_idx = PAIR_INDEX.get(tuple(int(value) for value in hist_back))
        if front_idx is not None and pair_idx is not None:
            total_scores[int(front_idx), int(pair_idx)] = -np.inf
    flat_index = int(np.argmax(total_scores))
    front_index = int(flat_index // len(PAIR_ARRAY))
    pair_index = int(flat_index % len(PAIR_ARRAY))
    return {
        "predicted_issue_id": str(max(int(draw.issue_id) for draw in draws if str(draw.issue_id).isdigit()) + 1),
        "source_latest_issue": str(draws[-1].issue_id),
        "source_latest_draw_date": str(draws[-1].draw_date),
        "source_history_count": len(draws),
        "selection_mode": "window_combo_sumspan_feature_ablation_exact",
        "base_window_keys": list(base_windows),
        "base_window_combo_name": "+".join(base_windows),
        "base_tail_feature_keys": list(base_tail_feature_keys),
        "base_entity_feature_keys": list(base_entity_feature_keys),
        "combo_id": str(case["combo_id"]),
        "combo_name": str(case["combo_name"]),
        "feature_mask": int(case["feature_mask"]),
        "feature_keys": list(case["feature_keys"]),
        "feature_labels": list(case["feature_labels"]),
        "ticket_front": fronts[front_index].astype(int).tolist(),
        "ticket_back": PAIR_ARRAY[pair_index].astype(int).tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Exact sum/span feature ablation on top of strongest window combo + feat_202 + entity_012")
    parser.add_argument("--source-file", default=None)
    parser.add_argument("--base-report", default=str(DEFAULT_BASE_REPORT))
    parser.add_argument("--selection-start", default="2023-01-01")
    parser.add_argument("--selection-end", default="2025-12-31")
    parser.add_argument("--validation-start", default="2026-01-01")
    parser.add_argument("--validation-end", default="2026-12-31")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--chunk-size", type=int, default=8)
    parser.add_argument("--back-weight", type=float, default=3.0)
    args = parser.parse_args()

    config = AppConfig(ROOT_DIR)
    paths = PathManager(config)
    paths.ensure_dirs()
    setup_logging(paths.logs_dir, level=str(config.get("app.log_level", "INFO")))
    base_selection = load_entity_base_selection(Path(args.base_report))
    base_windows = list(base_selection["window_keys"])
    base_tail_feature_keys = list(base_selection["base_tail_feature_keys"])
    base_entity_feature_keys = list(base_selection["base_entity_feature_keys"])

    source_file = resolve_source_file(ROOT_DIR, source_file=args.source_file, pattern=str(config.get("backtest.source_pattern", "data/raw/dlt_clean_*.json")))
    source_hash = file_sha256(source_file)
    rows = load_clean_rows(source_file)
    draws = attach_rule_versions(normalize_back_draw_rows(rows, source_file, source_hash), list(config.get("backtest.rule_versions", [])))
    draw_dates = [iso_date(draw.draw_date) for draw in draws]
    pair_cfg = dict(config.get("backtest.pair", {}))
    front_cfg = dict(config.get("backtest.front", {}))

    cache_root = paths.processed_dir / "window_combo_sumspan_feature_exact"
    cache_root.mkdir(parents=True, exist_ok=True)
    entity_selector_path = cache_root / "static_selector_entity_v1.npz"
    entity_selector = build_entity_selector(entity_selector_path)
    sumspan_selector_path = cache_root / "static_selector_sumspan_v1.npz"
    sumspan_selector = build_sumspan_selector(entity_selector_path=entity_selector_path, cache_path=sumspan_selector_path)

    selection_entity_cache = cache_root / ("selection_entity_" + entity_cache_digest(source_hash, str(draws[-1].issue_id), str(args.selection_start), str(args.selection_end), base_windows, base_tail_feature_keys, pair_cfg, front_cfg) + ".npz")
    build_entity_cache(draws=draws, draw_dates=draw_dates, selector=entity_selector, base_windows=base_windows, pair_cfg=pair_cfg, front_cfg=front_cfg, period_start=iso_date(args.selection_start), period_end=iso_date(args.selection_end), cache_path=selection_entity_cache)
    validation_entity_cache = cache_root / ("validation_entity_" + entity_cache_digest(source_hash, str(draws[-1].issue_id), str(args.validation_start), str(args.validation_end), base_windows, base_tail_feature_keys, pair_cfg, front_cfg) + ".npz")
    build_entity_cache(draws=draws, draw_dates=draw_dates, selector=entity_selector, base_windows=base_windows, pair_cfg=pair_cfg, front_cfg=front_cfg, period_start=iso_date(args.validation_start), period_end=iso_date(args.validation_end), cache_path=validation_entity_cache)

    selection_sumspan_cache = cache_root / ("selection_sumspan_" + sumspan_cache_digest(source_hash, str(draws[-1].issue_id), str(args.selection_start), str(args.selection_end), base_windows, base_tail_feature_keys, base_entity_feature_keys, pair_cfg, front_cfg) + ".npz")
    build_sumspan_cache(draws=draws, draw_dates=draw_dates, selector=sumspan_selector, base_windows=base_windows, period_start=iso_date(args.selection_start), period_end=iso_date(args.selection_end), cache_path=selection_sumspan_cache)
    validation_sumspan_cache = cache_root / ("validation_sumspan_" + sumspan_cache_digest(source_hash, str(draws[-1].issue_id), str(args.validation_start), str(args.validation_end), base_windows, base_tail_feature_keys, base_entity_feature_keys, pair_cfg, front_cfg) + ".npz")
    build_sumspan_cache(draws=draws, draw_dates=draw_dates, selector=sumspan_selector, base_windows=base_windows, period_start=iso_date(args.validation_start), period_end=iso_date(args.validation_end), cache_path=validation_sumspan_cache)

    start_selection = time.perf_counter()
    selection = run_period(entity_cache_path=selection_entity_cache, entity_selector_path=entity_selector_path, sumspan_cache_path=selection_sumspan_cache, sumspan_selector_path=sumspan_selector_path, base_tail_feature_keys=base_tail_feature_keys, base_entity_feature_keys=base_entity_feature_keys, back_weight=float(args.back_weight), workers=int(args.workers), chunk_size=int(args.chunk_size))
    selection_runtime = round(time.perf_counter() - start_selection, 3)
    selection["period_start"] = str(args.selection_start)
    selection["period_end"] = str(args.selection_end)
    start_validation = time.perf_counter()
    validation = run_period(entity_cache_path=validation_entity_cache, entity_selector_path=entity_selector_path, sumspan_cache_path=validation_sumspan_cache, sumspan_selector_path=sumspan_selector_path, base_tail_feature_keys=base_tail_feature_keys, base_entity_feature_keys=base_entity_feature_keys, back_weight=float(args.back_weight), workers=int(args.workers), chunk_size=int(args.chunk_size))
    validation_runtime = round(time.perf_counter() - start_validation, 3)
    validation["period_start"] = str(args.validation_start)
    validation["period_end"] = str(args.validation_end)
    selected_pair_validation = next(item for item in validation["ranked_results"] if str(item["combo_id"]) == str(selection["best"]["combo_id"]))

    prediction = build_prediction(draws=draws, entity_selector=entity_selector, sumspan_selector=sumspan_selector, base_windows=base_windows, base_tail_feature_keys=base_tail_feature_keys, base_entity_feature_keys=base_entity_feature_keys, case=selection["best"], pair_cfg=pair_cfg, front_cfg=front_cfg, back_weight=float(args.back_weight))

    payload = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "source_file": str(source_file),
        "source_hash": source_hash,
        "source_issue_count": len(draws),
        "source_latest_issue": str(draws[-1].issue_id),
        "source_latest_draw_date": str(draws[-1].draw_date),
        "base_report": str(base_selection["report_path"]),
        "base_window_keys": base_windows,
        "base_window_combo_name": str(base_selection["window_combo_name"]),
        "base_tail_combo_id": str(base_selection["base_tail_combo_id"]),
        "base_tail_feature_keys": base_tail_feature_keys,
        "base_entity_combo_id": str(base_selection["base_entity_combo_id"]),
        "base_entity_feature_keys": base_entity_feature_keys,
        "candidate_sumspan_feature_count": len(SUMSPAN_FEATURES),
        "candidate_sumspan_case_count": len(build_sumspan_cases()),
        "selection_runtime_sec": selection_runtime,
        "validation_runtime_sec": validation_runtime,
        "ranking_rule": {"high_grade_threshold": "4+1", "priority_order": list(HIGH)},
        "sumspan_features": [dict(item) for item in SUMSPAN_FEATURES],
        "selection": selection,
        "validation": validation,
        "selected_pair_validation": selected_pair_validation,
        "prediction": prediction,
    }
    reports_dir = paths.reports_dir / "window_combo_sumspan_feature_exact"
    reports_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = reports_dir / f"window_combo_sumspan_feature_exact_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    json_path = run_dir / "window_combo_sumspan_feature_exact.json"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    (reports_dir / "window_combo_sumspan_feature_exact_latest.json").write_text(json_path.read_text(encoding="utf-8"), encoding="utf-8")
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
    prediction_path = run_dir / f"predict_{prediction['predicted_issue_id']}_window_combo_sumspan_feature_exact.json"
    prediction_path.write_text(json.dumps(prediction, ensure_ascii=False, indent=2), encoding="utf-8")
    (prediction_dir / f"predict_{prediction['predicted_issue_id']}_window_combo_sumspan_feature_exact.json").write_text(prediction_path.read_text(encoding="utf-8"), encoding="utf-8")
    print(json.dumps({"selection_best": selection["best"], "selected_pair_validation": selected_pair_validation, "validation_best": validation["best"], "prediction": prediction}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

