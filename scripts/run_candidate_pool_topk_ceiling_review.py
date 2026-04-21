from __future__ import annotations

import argparse
import json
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

from scripts.run_strategy_review import (
    DEFAULT_BASE_REPORT,
    STRATEGY_VARIANTS,
    aux_cache_digest,
    base_entity_flags,
    base_tail_flags,
    build_review_aux_cache,
    is_close,
    is_high_grade,
    numbers_to_mask_batch,
    priority_score,
)
from scripts.run_window_combo_entity_feature_ablation_exact import (
    build_cache as build_entity_cache,
    build_static_selector as build_entity_selector,
    cache_digest as entity_cache_digest,
)
from scripts.run_window_combo_feature_top3_exact import EPS, PAIR_ARRAY, iso_date
from scripts.run_window_combo_repeat_feature_ablation_exact import load_entity_base_selection
from src.dlt_back.clean import attach_rule_versions, normalize_back_draw_rows
from src.dlt_back.io import file_sha256, load_clean_rows, resolve_source_file
from src.utils import AppConfig, PathManager, setup_logging


OUTPUT_DIR = ROOT_DIR / "data" / "reports" / "candidate_pool_topk_ceiling"


def parse_topk_levels(raw: str) -> list[int]:
    values: list[int] = []
    for item in str(raw).split(","):
        item = item.strip()
        if not item:
            continue
        value = int(item)
        if value < 1:
            raise ValueError("top-k levels must be >= 1")
        values.append(value)
    values = sorted(set(values))
    if not values:
        raise ValueError("at least one top-k level is required")
    return values


def variant_total_scores(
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
) -> np.ndarray:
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
    return total_scores


def top_flat_indices(scores: np.ndarray, limit: int) -> np.ndarray:
    flat = scores.ravel()
    limit = int(limit)
    if limit <= 0:
        return np.array([], dtype=np.int64)
    if limit >= flat.size:
        candidate_indices = np.flatnonzero(np.isfinite(flat))
    else:
        candidate_indices = np.argpartition(flat, -limit)[-limit:]
        candidate_indices = candidate_indices[np.isfinite(flat[candidate_indices])]
    if candidate_indices.size <= 0:
        return np.array([], dtype=np.int64)
    order = np.argsort(flat[candidate_indices])[::-1]
    return candidate_indices[order].astype(np.int64)


def evaluate_top_selection(
    *,
    phase: str,
    issue_id: str,
    draw_date: str,
    candidate_id: str,
    variant_rank: int,
    score: float,
    front_index: int,
    pair_index: int,
    fronts: np.ndarray,
    truth_front: tuple[int, ...],
    truth_back: tuple[int, ...],
    payout_table: np.ndarray,
    prize_level_table: np.ndarray,
) -> dict[str, Any]:
    ticket_front = tuple(int(value) for value in fronts[front_index].tolist())
    ticket_back = tuple(int(value) for value in PAIR_ARRAY[pair_index].tolist())
    front_hits = len(set(ticket_front) & set(truth_front))
    back_hits = len(set(ticket_back) & set(truth_back))
    prize_level = int(prize_level_table[front_hits, back_hits])
    revenue = float(payout_table[front_hits, back_hits])
    profit = revenue - 2.0
    return {
        "phase": phase,
        "issue_id": issue_id,
        "draw_date": draw_date,
        "candidate_id": candidate_id,
        "variant_rank": int(variant_rank),
        "ticket_front": list(ticket_front),
        "ticket_back": list(ticket_back),
        "ticket_key": f"{','.join(str(v) for v in ticket_front)}|{','.join(str(v) for v in ticket_back)}",
        "selection_score_log": round(float(score), 6),
        "front_index": int(front_index),
        "pair_index": int(pair_index),
        "truth_front": list(truth_front),
        "truth_back": list(truth_back),
        "front_hits": int(front_hits),
        "back_hits": int(back_hits),
        "prize_level": int(prize_level),
        "ticket_revenue": round(float(revenue), 6),
        "ticket_profit": round(float(profit), 6),
        "priority_score": priority_score(front_hits, back_hits, prize_level, revenue),
        "is_high_grade": is_high_grade(front_hits, back_hits),
        "is_close": is_close(front_hits, back_hits),
    }


def best_oracle_row(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return max(
        rows,
        key=lambda row: (
            float(row["ticket_profit"]),
            float(row["ticket_revenue"]),
            100 - int(row["prize_level"]) if int(row["prize_level"]) > 0 else 0,
            float(row["priority_score"]),
        ),
    )


def truth_rank_row(
    *,
    phase: str,
    issue_id: str,
    draw_date: str,
    candidate_id: str,
    scores: np.ndarray,
    front_index: int,
    pair_index: int,
) -> dict[str, Any]:
    pair_count = scores.shape[1]
    flat = scores.ravel()
    flat_index = int(front_index) * int(pair_count) + int(pair_index)
    finite_count = int(np.isfinite(flat).sum())
    truth_score = float(flat[flat_index])
    if finite_count <= 0 or not np.isfinite(truth_score):
        return {
            "phase": phase,
            "issue_id": issue_id,
            "draw_date": draw_date,
            "candidate_id": candidate_id,
            "finite_ticket_count": finite_count,
            "truth_score_log": None,
            "truth_rank": None,
            "truth_rank_percentile": None,
            "truth_in_top_half": False,
            "truth_in_top_10pct": False,
            "truth_in_top_1pct": False,
            "truth_in_top_500": False,
        }
    rank = int(np.count_nonzero(flat > truth_score)) + 1
    percentile = float(rank) / float(finite_count)
    return {
        "phase": phase,
        "issue_id": issue_id,
        "draw_date": draw_date,
        "candidate_id": candidate_id,
        "finite_ticket_count": finite_count,
        "truth_score_log": round(truth_score, 6),
        "truth_rank": rank,
        "truth_rank_percentile": round(percentile, 9),
        "truth_in_top_half": percentile <= 0.5,
        "truth_in_top_10pct": percentile <= 0.1,
        "truth_in_top_1pct": percentile <= 0.01,
        "truth_in_top_500": rank <= 500,
    }


def priority_oracle_row(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return max(
        rows,
        key=lambda row: (
            float(row["priority_score"]),
            float(row["ticket_profit"]),
            100 - int(row["prize_level"]) if int(row["prize_level"]) > 0 else 0,
            float(row["ticket_revenue"]),
        ),
    )


def summarize_level(issue_rows: list[dict[str, Any]], level: int) -> dict[str, Any]:
    issue_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in issue_rows:
        if int(row["variant_rank"]) <= int(level):
            issue_groups[str(row["issue_id"])].append(row)

    issue_summaries: list[dict[str, Any]] = []
    for issue_id, rows in sorted(issue_groups.items()):
        unique_by_ticket: dict[str, dict[str, Any]] = {}
        for row in rows:
            unique_by_ticket.setdefault(str(row["ticket_key"]), row)
        unique_rows = list(unique_by_ticket.values())
        best_profit = best_oracle_row(unique_rows)
        best_priority = priority_oracle_row(unique_rows)
        buy_all_revenue = sum(float(row["ticket_revenue"]) for row in unique_rows)
        buy_all_profit = buy_all_revenue - 2.0 * len(unique_rows)
        front_union = sorted({number for row in unique_rows for number in row["ticket_front"]})
        back_union = sorted({number for row in unique_rows for number in row["ticket_back"]})
        truth_front = set(int(value) for value in unique_rows[0]["truth_front"])
        truth_back = set(int(value) for value in unique_rows[0]["truth_back"])
        issue_summaries.append(
            {
                "issue_id": issue_id,
                "draw_date": str(unique_rows[0]["draw_date"]),
                "level": int(level),
                "raw_row_count": len(rows),
                "unique_ticket_count": len(unique_rows),
                "buy_all_revenue": round(float(buy_all_revenue), 6),
                "buy_all_profit": round(float(buy_all_profit), 6),
                "front_union_count": len(front_union),
                "back_union_count": len(back_union),
                "front_truth_covered_count": len(set(front_union) & truth_front),
                "back_truth_covered_count": len(set(back_union) & truth_back),
                "best_profit": best_profit,
                "best_priority": best_priority,
                "cash_opportunity": float(best_profit["ticket_profit"]) > -2.0,
                "front3_opportunity": int(best_profit["front_hits"]) >= 3
                or int(best_priority["front_hits"]) >= 3
                or any(int(row["front_hits"]) >= 3 for row in unique_rows),
                "front4_opportunity": any(int(row["front_hits"]) >= 4 for row in unique_rows),
                "back_full_opportunity": any(int(row["back_hits"]) >= 2 for row in unique_rows),
                "close_opportunity": any(bool(row["is_close"]) for row in unique_rows),
                "high_grade_opportunity": any(bool(row["is_high_grade"]) for row in unique_rows),
            }
        )

    return {
        "level": int(level),
        "issue_count": len(issue_summaries),
        "avg_unique_ticket_count": round(float(np.mean([row["unique_ticket_count"] for row in issue_summaries])), 6)
        if issue_summaries
        else 0.0,
        "avg_front_union_count": round(float(np.mean([row["front_union_count"] for row in issue_summaries])), 6)
        if issue_summaries
        else 0.0,
        "avg_back_union_count": round(float(np.mean([row["back_union_count"] for row in issue_summaries])), 6)
        if issue_summaries
        else 0.0,
        "oracle_best_single_total_profit": round(
            float(sum(float(row["best_profit"]["ticket_profit"]) for row in issue_summaries)), 6
        ),
        "oracle_best_priority_total_profit": round(
            float(sum(float(row["best_priority"]["ticket_profit"]) for row in issue_summaries)), 6
        ),
        "buy_all_total_profit": round(float(sum(float(row["buy_all_profit"]) for row in issue_summaries)), 6),
        "buy_all_total_cost": round(float(sum(2.0 * int(row["unique_ticket_count"]) for row in issue_summaries)), 6),
        "cash_opportunity_count": sum(1 for row in issue_summaries if row["cash_opportunity"]),
        "no_cash_opportunity_count": sum(1 for row in issue_summaries if not row["cash_opportunity"]),
        "front3_opportunity_count": sum(1 for row in issue_summaries if row["front3_opportunity"]),
        "front4_opportunity_count": sum(1 for row in issue_summaries if row["front4_opportunity"]),
        "back_full_opportunity_count": sum(1 for row in issue_summaries if row["back_full_opportunity"]),
        "close_opportunity_count": sum(1 for row in issue_summaries if row["close_opportunity"]),
        "high_grade_opportunity_count": sum(1 for row in issue_summaries if row["high_grade_opportunity"]),
        "issue_summaries": issue_summaries,
    }


def summarize_truth_ranks(rank_rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_issue: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rank_rows:
        by_issue[str(row["issue_id"])].append(row)

    best_rows: list[dict[str, Any]] = []
    for issue_id, rows in sorted(by_issue.items()):
        available = [row for row in rows if row["truth_rank"] is not None]
        if not available:
            best_rows.append(
                {
                    "issue_id": issue_id,
                    "draw_date": str(rows[0]["draw_date"]) if rows else "",
                    "best_candidate_id": None,
                    "best_truth_rank": None,
                    "best_truth_rank_percentile": None,
                    "best_finite_ticket_count": None,
                    "best_truth_in_top_half": False,
                    "best_truth_in_top_10pct": False,
                    "best_truth_in_top_1pct": False,
                    "best_truth_in_top_500": False,
                }
            )
            continue
        best = min(available, key=lambda row: (float(row["truth_rank_percentile"]), int(row["truth_rank"])))
        best_rows.append(
            {
                "issue_id": issue_id,
                "draw_date": str(best["draw_date"]),
                "best_candidate_id": str(best["candidate_id"]),
                "best_truth_rank": int(best["truth_rank"]),
                "best_truth_rank_percentile": float(best["truth_rank_percentile"]),
                "best_finite_ticket_count": int(best["finite_ticket_count"]),
                "best_truth_in_top_half": bool(best["truth_in_top_half"]),
                "best_truth_in_top_10pct": bool(best["truth_in_top_10pct"]),
                "best_truth_in_top_1pct": bool(best["truth_in_top_1pct"]),
                "best_truth_in_top_500": bool(best["truth_in_top_500"]),
            }
        )

    percentiles = [float(row["best_truth_rank_percentile"]) for row in best_rows if row["best_truth_rank_percentile"] is not None]
    ranks = [int(row["best_truth_rank"]) for row in best_rows if row["best_truth_rank"] is not None]
    bucket_counter: Counter[str] = Counter()
    for row in best_rows:
        percentile = row["best_truth_rank_percentile"]
        if percentile is None:
            bucket = "unavailable"
        elif float(percentile) <= 0.0001:
            bucket = "top_0.01pct"
        elif float(percentile) <= 0.001:
            bucket = "top_0.1pct"
        elif float(percentile) <= 0.01:
            bucket = "top_1pct"
        elif float(percentile) <= 0.1:
            bucket = "top_10pct"
        elif float(percentile) <= 0.5:
            bucket = "top_half"
        else:
            bucket = "bottom_half"
        bucket_counter.update([bucket])

    unavailable_issue_reasons: dict[str, set[str]] = defaultdict(set)
    for row in rank_rows:
        if row["truth_rank"] is None:
            for reason in row.get("unavailable_reasons", []):
                unavailable_issue_reasons[str(row["issue_id"])].add(str(reason))
    unavailable_reason_counter: Counter[str] = Counter()
    for reasons in unavailable_issue_reasons.values():
        unavailable_reason_counter.update(reasons)

    return {
        "issue_count": len(best_rows),
        "unavailable_issue_count": sum(1 for row in best_rows if row["best_truth_rank"] is None),
        "unavailable_reason_counts": dict(unavailable_reason_counter),
        "best_truth_rank_avg": round(float(np.mean(ranks)), 6) if ranks else None,
        "best_truth_rank_median": round(float(np.median(ranks)), 6) if ranks else None,
        "best_truth_percentile_avg": round(float(np.mean(percentiles)), 9) if percentiles else None,
        "best_truth_percentile_median": round(float(np.median(percentiles)), 9) if percentiles else None,
        "best_truth_in_top_half_count": sum(1 for row in best_rows if row["best_truth_in_top_half"]),
        "best_truth_in_top_10pct_count": sum(1 for row in best_rows if row["best_truth_in_top_10pct"]),
        "best_truth_in_top_1pct_count": sum(1 for row in best_rows if row["best_truth_in_top_1pct"]),
        "best_truth_in_top_500_count": sum(1 for row in best_rows if row["best_truth_in_top_500"]),
        "best_candidate_counts": dict(Counter(str(row["best_candidate_id"]) for row in best_rows)),
        "best_percentile_buckets": dict(bucket_counter),
        "best_rows": best_rows,
    }


def build_topk_rows(
    *,
    phase: str,
    start_date: str,
    end_date: str,
    topk_levels: list[int],
    base_windows: list[str],
    base_tail_feature_keys: list[str],
    base_entity_feature_keys: list[str],
    source_hash: str,
    draws: Any,
    draw_dates: list[Any],
    pair_cfg: dict[str, Any],
    front_cfg: dict[str, Any],
    back_weight: float,
    cache_root: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    max_k = max(topk_levels)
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

    rows: list[dict[str, Any]] = []
    truth_rank_rows: list[dict[str, Any]] = []
    issue_count = int(entity_cache["truth_fronts"].shape[0])
    pair_count = len(PAIR_ARRAY)
    front_index_by_ticket = {
        tuple(int(value) for value in front.tolist()): int(index)
        for index, front in enumerate(entity_selector["fronts"])
    }
    pair_index_by_ticket = {
        tuple(int(value) for value in pair.tolist()): int(index)
        for index, pair in enumerate(PAIR_ARRAY)
    }
    for row_index in range(issue_count):
        truth_front = tuple(int(value) for value in entity_cache["truth_fronts"][row_index].tolist())
        truth_back = tuple(int(value) for value in entity_cache["truth_backs"][row_index].tolist())
        issue_id = str(entity_cache["issue_ids"][row_index])
        draw_date = str(entity_cache["draw_date_strs"][row_index])
        truth_front_index = front_index_by_ticket.get(truth_front)
        truth_pair_index = pair_index_by_ticket.get(truth_back)
        for variant in STRATEGY_VARIANTS:
            scores = variant_total_scores(
                row_index=row_index,
                variant=variant,
                entity_cache=entity_cache,
                entity_selector=entity_selector,
                aux_cache=aux_cache,
                front_masks=front_masks,
                pair_masks=pair_masks,
                tail_flags=tail_flags,
                entity_flags=entity_flags,
                back_weight=float(back_weight),
            )
            if truth_front_index is None or truth_pair_index is None:
                unavailable_reasons: list[str] = []
                if truth_front_index is None:
                    unavailable_reasons.append("truth_front_not_in_static_selector")
                if truth_pair_index is None:
                    unavailable_reasons.append("truth_back_pair_not_in_pair_array")
                truth_rank_rows.append(
                    {
                        "phase": phase,
                        "issue_id": issue_id,
                        "draw_date": draw_date,
                        "candidate_id": str(variant["candidate_id"]),
                        "finite_ticket_count": int(np.isfinite(scores).sum()),
                        "truth_score_log": None,
                        "truth_rank": None,
                        "truth_rank_percentile": None,
                        "truth_in_top_half": False,
                        "truth_in_top_10pct": False,
                        "truth_in_top_1pct": False,
                        "truth_in_top_500": False,
                        "unavailable_reasons": unavailable_reasons,
                    }
                )
            else:
                truth_rank_rows.append(
                    truth_rank_row(
                        phase=phase,
                        issue_id=issue_id,
                        draw_date=draw_date,
                        candidate_id=str(variant["candidate_id"]),
                        scores=scores,
                        front_index=int(truth_front_index),
                        pair_index=int(truth_pair_index),
                    )
                )
            flat_indices = top_flat_indices(scores, max_k)
            flat_scores = scores.ravel()
            for rank, flat_index in enumerate(flat_indices.tolist(), start=1):
                front_index = int(flat_index // pair_count)
                pair_index = int(flat_index % pair_count)
                rows.append(
                    evaluate_top_selection(
                        phase=phase,
                        issue_id=issue_id,
                        draw_date=draw_date,
                        candidate_id=str(variant["candidate_id"]),
                        variant_rank=rank,
                        score=float(flat_scores[flat_index]),
                        front_index=front_index,
                        pair_index=pair_index,
                        fronts=entity_selector["fronts"],
                        truth_front=truth_front,
                        truth_back=truth_back,
                        payout_table=entity_cache["payout_tables"][row_index],
                        prize_level_table=entity_cache["prize_level_tables"][row_index],
                    )
                )
    return rows, truth_rank_rows


def first_hit_levels(level_payloads: list[dict[str, Any]]) -> dict[str, dict[str, int | None]]:
    issue_ids = sorted({row["issue_id"] for payload in level_payloads for row in payload["issue_summaries"]})
    output: dict[str, dict[str, int | None]] = {}
    for issue_id in issue_ids:
        output[issue_id] = {
            "cash": None,
            "front3": None,
            "front4": None,
            "back_full": None,
            "close": None,
            "high_grade": None,
        }
    for payload in sorted(level_payloads, key=lambda item: int(item["level"])):
        level = int(payload["level"])
        for row in payload["issue_summaries"]:
            target = output[str(row["issue_id"])]
            if target["cash"] is None and bool(row["cash_opportunity"]):
                target["cash"] = level
            if target["front3"] is None and bool(row["front3_opportunity"]):
                target["front3"] = level
            if target["front4"] is None and bool(row["front4_opportunity"]):
                target["front4"] = level
            if target["back_full"] is None and bool(row["back_full_opportunity"]):
                target["back_full"] = level
            if target["close"] is None and bool(row["close_opportunity"]):
                target["close"] = level
            if target["high_grade"] is None and bool(row["high_grade_opportunity"]):
                target["high_grade"] = level
    return output


def level_row_without_issues(payload: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in payload.items() if key != "issue_summaries"}


def markdown_report(payload: dict[str, Any]) -> str:
    lines = [
        "# Candidate Pool Top-K Ceiling Review",
        "",
        f"- created_at: {payload['created_at']}",
        f"- period: {payload['period']['phase']} {payload['period']['start']} ~ {payload['period']['end']}",
        f"- topk_levels: {payload['topk_levels']}",
        f"- strategy_variant_count: {payload['strategy_variant_count']}",
        f"- note: each level means top-K tickets per existing strategy variant, then union/deduplicate by ticket.",
        "",
        "## Level Summary",
        "",
        "| topK_per_variant | avg_unique_tickets | buy_all_cost | buy_all_profit | oracle_best_single_profit | cash | front3 | front4 | back_full | close | high_grade |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for item in payload["level_summaries"]:
        lines.append(
            f"| {item['level']} | {item['avg_unique_ticket_count']} | {item['buy_all_total_cost']} | "
            f"{item['buy_all_total_profit']} | {item['oracle_best_single_total_profit']} | "
            f"{item['cash_opportunity_count']} | {item['front3_opportunity_count']} | "
            f"{item['front4_opportunity_count']} | {item['back_full_opportunity_count']} | "
            f"{item['close_opportunity_count']} | {item['high_grade_opportunity_count']} |"
        )
    lines.extend(
        [
            "",
            "## First Hit Level Distribution",
            "",
        ]
    )
    for metric, counts in payload["first_hit_level_distribution"].items():
        lines.append(f"- {metric}: {counts}")
    rank_summary = payload["truth_rank_summary"]
    lines.extend(
        [
            "",
            "## Exact Jackpot Ticket Rank",
            "",
            f"- unavailable_issue_count: {rank_summary['unavailable_issue_count']}",
            f"- unavailable_reason_counts: {rank_summary['unavailable_reason_counts']}",
            f"- best_truth_in_top_half_count: {rank_summary['best_truth_in_top_half_count']}",
            f"- best_truth_in_top_10pct_count: {rank_summary['best_truth_in_top_10pct_count']}",
            f"- best_truth_in_top_1pct_count: {rank_summary['best_truth_in_top_1pct_count']}",
            f"- best_truth_in_top_500_count: {rank_summary['best_truth_in_top_500_count']}",
            f"- best_truth_percentile_median: {rank_summary['best_truth_percentile_median']}",
            f"- best_percentile_buckets: {rank_summary['best_percentile_buckets']}",
            f"- best_candidate_counts: {rank_summary['best_candidate_counts']}",
        ]
    )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- Top1 per strategy is the old 7-ticket ceiling.",
            "- Higher levels measure whether the existing scoring lines have useful signal below rank 1.",
            "- buy_all_profit is the literal result if every unique ticket in the pool were bought; oracle_best_single_profit is a ceiling diagnostic and cannot be used as a real strategy.",
            "- Exact jackpot rank measures where the actual 5+2 ticket falls in the full scored space.",
            "- If top-half inclusion is weak, expanding to half the space is not a serious strategy; if it is strong but top-K is weak, the hard problem is compression/reranking.",
            "- If oracle_best_single_profit rises while buy_all_profit collapses, the issue is ranking/compression, not that more tickets should be bought.",
            "",
        ]
    )
    return "\n".join(lines)


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False, sort_keys=True) for row in rows) + ("\n" if rows else ""),
        encoding="utf-8",
    )


def build_payload(args: argparse.Namespace) -> dict[str, Any]:
    topk_levels = parse_topk_levels(str(args.topk_levels))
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
    cache_root = paths.processed_dir / "candidate_pool_topk_ceiling"
    cache_root.mkdir(parents=True, exist_ok=True)

    topk_rows, truth_rank_rows = build_topk_rows(
        phase=str(args.phase),
        start_date=str(args.start),
        end_date=str(args.end),
        topk_levels=topk_levels,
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

    level_payloads = [summarize_level(topk_rows, level) for level in topk_levels]
    truth_rank_summary = summarize_truth_ranks(truth_rank_rows)
    first_levels = first_hit_levels(level_payloads)
    distributions: dict[str, dict[str, int]] = {}
    for metric in ("cash", "front3", "front4", "back_full", "close", "high_grade"):
        counter = Counter(
            "none" if values[metric] is None else str(values[metric])
            for values in first_levels.values()
        )
        distributions[metric] = dict(sorted(counter.items(), key=lambda item: (item[0] == "none", item[0])))

    max_level_payload = level_payloads[-1]
    issue_level_rows = []
    for row in max_level_payload["issue_summaries"]:
        issue_level_rows.append(
            {
                "issue_id": row["issue_id"],
                "draw_date": row["draw_date"],
                "max_level": max(topk_levels),
                "unique_ticket_count": row["unique_ticket_count"],
                "buy_all_profit": row["buy_all_profit"],
                "best_profit": row["best_profit"],
                "best_priority": row["best_priority"],
                "first_hit_levels": first_levels.get(str(row["issue_id"]), {}),
            }
        )

    return {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "source_file": str(source_file),
        "source_hash": source_hash,
        "base_report": str(base_selection["report_path"]),
        "base_window_keys": base_windows,
        "base_tail_feature_keys": base_tail_feature_keys,
        "base_entity_feature_keys": base_entity_feature_keys,
        "period": {
            "phase": str(args.phase),
            "start": str(args.start),
            "end": str(args.end),
        },
        "topk_levels": topk_levels,
        "strategy_variant_count": len(STRATEGY_VARIANTS),
        "back_weight": float(args.back_weight),
        "level_summaries": [level_row_without_issues(item) for item in level_payloads],
        "first_hit_levels_by_issue": first_levels,
        "first_hit_level_distribution": distributions,
        "truth_rank_summary": {key: value for key, value in truth_rank_summary.items() if key != "best_rows"},
        "truth_rank_best_rows": truth_rank_summary["best_rows"],
        "truth_rank_rows": truth_rank_rows,
        "max_level_issue_rows": issue_level_rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Review candidate-pool ceiling using top-K per existing strategy line.")
    parser.add_argument("--source-file", default=None)
    parser.add_argument("--base-report", default=str(DEFAULT_BASE_REPORT))
    parser.add_argument("--phase", default="validation")
    parser.add_argument("--start", default="2026-01-01")
    parser.add_argument("--end", default="2026-12-31")
    parser.add_argument("--topk-levels", default="1,5,20,100,500")
    parser.add_argument("--back-weight", type=float, default=3.0)
    args = parser.parse_args()

    started = time.perf_counter()
    payload = build_payload(args)
    payload["runtime_sec"] = round(time.perf_counter() - started, 3)

    run_dir = OUTPUT_DIR / ("candidate_pool_topk_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
    run_dir.mkdir(parents=True, exist_ok=True)
    json_path = run_dir / "candidate_pool_topk_ceiling.json"
    md_path = run_dir / "candidate_pool_topk_ceiling.md"
    issue_rows_path = run_dir / "candidate_pool_topk_issue_rows.jsonl"
    rank_rows_path = run_dir / "candidate_pool_truth_rank_rows.jsonl"
    best_rank_rows_path = run_dir / "candidate_pool_truth_best_rank_rows.jsonl"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(markdown_report(payload), encoding="utf-8")
    write_jsonl(issue_rows_path, payload["max_level_issue_rows"])
    write_jsonl(rank_rows_path, payload["truth_rank_rows"])
    write_jsonl(best_rank_rows_path, payload["truth_rank_best_rows"])

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    latest_json = OUTPUT_DIR / "candidate_pool_topk_ceiling_latest.json"
    latest_md = OUTPUT_DIR / "candidate_pool_topk_ceiling_latest.md"
    latest_issue_rows = OUTPUT_DIR / "candidate_pool_topk_issue_rows_latest.jsonl"
    latest_rank_rows = OUTPUT_DIR / "candidate_pool_truth_rank_rows_latest.jsonl"
    latest_best_rank_rows = OUTPUT_DIR / "candidate_pool_truth_best_rank_rows_latest.jsonl"
    latest_json.write_text(json_path.read_text(encoding="utf-8"), encoding="utf-8")
    latest_md.write_text(md_path.read_text(encoding="utf-8"), encoding="utf-8")
    latest_issue_rows.write_text(issue_rows_path.read_text(encoding="utf-8"), encoding="utf-8")
    latest_rank_rows.write_text(rank_rows_path.read_text(encoding="utf-8"), encoding="utf-8")
    latest_best_rank_rows.write_text(best_rank_rows_path.read_text(encoding="utf-8"), encoding="utf-8")

    print(
        json.dumps(
            {
                "latest_json": str(latest_json),
                "latest_md": str(latest_md),
                "latest_issue_rows": str(latest_issue_rows),
                "latest_rank_rows": str(latest_rank_rows),
                "latest_best_rank_rows": str(latest_best_rank_rows),
                "runtime_sec": payload["runtime_sec"],
                "level_summaries": payload["level_summaries"],
                "truth_rank_summary": payload["truth_rank_summary"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
