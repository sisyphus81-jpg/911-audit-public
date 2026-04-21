from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

try:
    import cupy as cp
except Exception:  # pragma: no cover - optional GPU runtime
    cp = None


ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.run_candidate_pool_topk_ceiling_review import (  # noqa: E402
    evaluate_top_selection,
    parse_topk_levels,
    summarize_level,
    top_flat_indices,
    variant_total_scores,
)
from scripts.run_front4_garbage_cut_experiment import (  # noqa: E402
    build_skeleton_to_front_indices,
    skeleton_order_by_support,
)
from scripts.run_front4_skeleton_recall_audit import (  # noqa: E402
    aggregate_front5_to_front4,
    build_front4_index,
    rank_pair_desc,
    round_float,
    true_skeleton_ids,
    variant_front_scores,
)
from scripts.run_front4_true_vs_fake_cut_experiment import (  # noqa: E402
    build_issue_features,
    build_static_features,
    direct_front4_scores,
    mask_for_skeletons,
    predicate_masks,
)
from scripts.run_right_tail_gap_diagnostics import (  # noqa: E402
    build_runtime,
    choose_right_tail_rows,
    write_jsonl,
)
from scripts.run_strategy_review import (  # noqa: E402
    DEFAULT_BASE_REPORT,
    STRATEGY_VARIANTS,
    base_entity_flags,
    base_tail_flags,
    build_actual_arrays,
    draw_zone_mask,
)
from scripts.run_window_combo_entity_feature_ablation_exact import (  # noqa: E402
    MASK_SPACE,
    WINDOW_VALUES,
    batch_run_stats,
    build_static_selector as build_entity_selector,
    numbers_to_mask_batch,
    pair_neighbor_mask,
)
from scripts.run_window_combo_feature_top3_exact import (  # noqa: E402
    EPS,
    MASK_GROUP_COUNT,
    MASK_LONGEST_RUN,
    PAIR_ARRAY,
    centered_log_bonus,
    hist_draws,
    iso_date,
    tail_digit_mask,
)
from scripts.run_window_combo_repeat_feature_ablation_exact import load_entity_base_selection  # noqa: E402
from src.dlt_back.clean import attach_rule_versions, normalize_back_draw_rows  # noqa: E402
from src.dlt_back.io import file_sha256, load_clean_rows, resolve_source_file  # noqa: E402
from src.dlt_back.models.front_dirichlet import predict_front_dirichlet  # noqa: E402
from src.dlt_back.models.pair_dirichlet import predict_pair_dirichlet  # noqa: E402
from src.utils import AppConfig, PathManager, setup_logging  # noqa: E402


OUTPUT_DIR = ROOT_DIR / "data" / "reports" / "right_tail_mainline_v1"
DEFAULT_BLOCKER_RULES = ROOT_DIR / "data" / "reports" / "right_tail_samples" / "front4_iterative_blocker_sweeper_latest.json"
DEFAULT_TOPK_LEVELS = "1,5,20,100,500"
DEFAULT_RANK_CANDIDATE_IDS = ",".join(str(item["candidate_id"]) for item in STRATEGY_VARIANTS)


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def next_issue_id(draws: list[Any]) -> str:
    numeric = [int(draw.issue_id) for draw in draws if str(draw.issue_id).isdigit()]
    width = max(len(str(draws[-1].issue_id)), 5)
    return str(max(numeric) + 1).zfill(width)


def load_draw_context(source_file_arg: str | None, base_report_arg: str) -> dict[str, Any]:
    config = AppConfig(ROOT_DIR)
    paths = PathManager(config)
    paths.ensure_dirs()
    setup_logging(paths.logs_dir, level=str(config.get("app.log_level", "INFO")))

    source_file = resolve_source_file(
        ROOT_DIR,
        source_file=source_file_arg,
        pattern=str(config.get("backtest.source_pattern", "data/raw/dlt_clean_*.json")),
    )
    source_hash = file_sha256(source_file)
    raw_rows = load_clean_rows(source_file)
    draws = attach_rule_versions(
        normalize_back_draw_rows(raw_rows, source_file, source_hash),
        list(config.get("backtest.rule_versions", [])),
    )
    base_selection = load_entity_base_selection(Path(base_report_arg))
    return {
        "config": config,
        "paths": paths,
        "source_file": source_file,
        "source_hash": source_hash,
        "draws": draws,
        "draw_dates": [iso_date(str(draw.draw_date)) for draw in draws],
        "base_selection": base_selection,
        "base_windows": list(base_selection["window_keys"]),
        "base_tail_feature_keys": list(base_selection["base_tail_feature_keys"]),
        "base_entity_feature_keys": list(base_selection["base_entity_feature_keys"]),
        "pair_cfg": dict(config.get("backtest.pair", {})),
        "front_cfg": dict(config.get("backtest.front", {})),
    }


def union_last_masks(zone_masks: np.ndarray, lookback: int) -> np.uint64:
    value = np.uint64(0)
    start = max(0, int(zone_masks.shape[0]) - int(lookback))
    for index in range(start, int(zone_masks.shape[0])):
        value |= zone_masks[index]
    return value


def build_next_entity_cache(
    *,
    draws: list[Any],
    selector: dict[str, np.ndarray],
    base_windows: list[str],
    base_tail_feature_keys: list[str],
    pair_cfg: dict[str, Any],
    front_cfg: dict[str, Any],
) -> dict[str, np.ndarray]:
    front_raw = np.zeros((1, 35), dtype=np.float32)
    pair_raw = np.zeros((1, len(PAIR_ARRAY)), dtype=np.float32)
    base_tail_front_len_bonus = np.zeros((1, 6), dtype=np.float32)
    base_tail_front_mask_bonus = np.zeros((1, MASK_SPACE), dtype=np.float32)
    base_tail_combined_group_bonus = np.zeros((1, 8), dtype=np.float32)
    base_tail_bridge_bonus = np.zeros((1, 2), dtype=np.float32)
    front_entity_len_bonus = np.zeros((1, 6), dtype=np.float32)
    combined_entity_len_bonus = np.zeros((1, 8), dtype=np.float32)
    front_entity_pattern_bonus = np.zeros((1, len(selector["front_entity_pattern_codes"])), dtype=np.float32)
    front_entity_group_bonus = np.zeros((1, 6), dtype=np.float32)
    combined_entity_group_bonus = np.zeros((1, 8), dtype=np.float32)
    entity_bridge_bonus = np.zeros((1, 2), dtype=np.float32)

    weight = 1.0 / max(1, len(base_windows))
    front_pattern_codes = selector["front_entity_pattern_codes"]
    current_index = len(draws)
    for window_key in base_windows:
        hist_idx = hist_draws(current_index, int(WINDOW_VALUES[window_key]))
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
            front_raw[0, number - 1] += float(weight) * float(front_prediction.number_scores.get(number, 0.0))
        for pair_index, pair in enumerate(tuple(tuple(int(v) for v in row.tolist()) for row in PAIR_ARRAY)):
            pair_raw[0, pair_index] += float(weight) * float(pair_prediction.pair_scores.get(pair, 0.0))

        front_tail_slice = np.array([tail_digit_mask(front) for front in history_fronts], dtype=np.uint16)
        combined_tail_slice = np.array(
            [tail_digit_mask(tuple(draws[i].front_numbers) + tuple(draws[i].back_numbers)) for i in hist_idx],
            dtype=np.uint16,
        )
        tail_bridge_slice = np.array(
            [
                int(has_cross_tail_bridge(draws[i].front_numbers, draws[i].back_numbers))
                for i in hist_idx
            ],
            dtype=np.int8,
        )
        base_tail_front_len_bonus[0] += float(weight) * centered_log_bonus(
            np.bincount(MASK_LONGEST_RUN[front_tail_slice], minlength=6),
            alpha=1.0,
        )
        base_tail_front_mask_bonus[0] += float(weight) * centered_log_bonus(
            np.bincount(front_tail_slice, minlength=MASK_SPACE),
            alpha=0.1,
        )
        base_tail_combined_group_bonus[0] += float(weight) * centered_log_bonus(
            np.bincount(MASK_GROUP_COUNT[combined_tail_slice], minlength=8),
            alpha=1.0,
        )
        base_tail_bridge_bonus[0] += float(weight) * centered_log_bonus(
            np.bincount(tail_bridge_slice, minlength=2),
            alpha=1.0,
        )

        history_front_matrix = np.array(history_fronts, dtype=np.int16) if history_fronts else np.zeros((0, 5), dtype=np.int16)
        history_pair_matrix = np.array(history_pairs, dtype=np.int16) if history_pairs else np.zeros((0, 2), dtype=np.int16)
        front_entity_masks = numbers_to_mask_batch(history_front_matrix) if len(history_front_matrix) else np.zeros(0, dtype=np.uint64)
        combined_entity_masks = (
            np.bitwise_or(front_entity_masks, numbers_to_mask_batch(history_pair_matrix))
            if len(history_front_matrix)
            else np.zeros(0, dtype=np.uint64)
        )
        entity_bridge_slice = np.zeros(len(hist_idx), dtype=np.int8)
        for local_index, hist_draw_index in enumerate(hist_idx):
            front_mask = int(numbers_to_mask_batch(np.array([draws[hist_draw_index].front_numbers], dtype=np.int16))[0])
            neighbor_mask = int(pair_neighbor_mask(tuple(draws[hist_draw_index].back_numbers)))
            entity_bridge_slice[local_index] = int((front_mask & neighbor_mask) > 0)
        front_len_slice, front_group_slice, front_pattern_code_slice, _ = batch_run_stats(front_entity_masks)
        combined_len_slice, combined_group_slice, _, _ = batch_run_stats(combined_entity_masks)
        front_pattern_ids = np.searchsorted(front_pattern_codes, front_pattern_code_slice)
        front_entity_len_bonus[0] += float(weight) * centered_log_bonus(np.bincount(front_len_slice, minlength=6), alpha=1.0)
        combined_entity_len_bonus[0] += float(weight) * centered_log_bonus(np.bincount(combined_len_slice, minlength=8), alpha=1.0)
        front_entity_pattern_bonus[0] += float(weight) * centered_log_bonus(
            np.bincount(front_pattern_ids, minlength=len(front_pattern_codes)),
            alpha=1.0,
        )
        front_entity_group_bonus[0] += float(weight) * centered_log_bonus(np.bincount(front_group_slice, minlength=6), alpha=1.0)
        combined_entity_group_bonus[0] += float(weight) * centered_log_bonus(np.bincount(combined_group_slice, minlength=8), alpha=1.0)
        entity_bridge_bonus[0] += float(weight) * centered_log_bonus(np.bincount(entity_bridge_slice, minlength=2), alpha=1.0)

    return {
        "front_raw": front_raw,
        "pair_raw": pair_raw,
        "base_tail_front_len_bonus": base_tail_front_len_bonus,
        "base_tail_front_mask_bonus": base_tail_front_mask_bonus,
        "base_tail_combined_group_bonus": base_tail_combined_group_bonus,
        "base_tail_bridge_bonus": base_tail_bridge_bonus,
        "front_entity_len_bonus": front_entity_len_bonus,
        "combined_entity_len_bonus": combined_entity_len_bonus,
        "front_entity_pattern_bonus": front_entity_pattern_bonus,
        "front_entity_group_bonus": front_entity_group_bonus,
        "combined_entity_group_bonus": combined_entity_group_bonus,
        "entity_bridge_bonus": entity_bridge_bonus,
        "issue_ids": np.array([next_issue_id(draws)], dtype="<U16"),
        "draw_date_strs": np.array([""], dtype="<U10"),
    }


def has_cross_tail_bridge(front: tuple[int, ...] | list[int], back: tuple[int, ...] | list[int]) -> int:
    front_mask = tail_digit_mask(tuple(front))
    back_mask = tail_digit_mask(tuple(back))
    for digit in range(9):
        left = 1 << digit
        right = 1 << (digit + 1)
        if ((front_mask & left) and (back_mask & right)) or ((back_mask & left) and (front_mask & right)):
            return 1
    return 0


def build_next_aux_cache(*, draws: list[Any], base_windows: list[str]) -> dict[str, np.ndarray]:
    actual = build_actual_arrays(draws)
    front_prev1_mask = np.array([union_last_masks(actual["front_masks"], 1)], dtype=np.uint64)
    front_prev2_mask = np.array([union_last_masks(actual["front_masks"], 2)], dtype=np.uint64)
    front_prev4_mask = np.array([union_last_masks(actual["front_masks"], 4)], dtype=np.uint64)
    front_prev10_mask = np.array([union_last_masks(actual["front_masks"], 10)], dtype=np.uint64)
    back_prev2_mask = np.array([union_last_masks(actual["back_masks"], 2)], dtype=np.uint64)

    front_clean_prev1_bonus = np.zeros((1, 6), dtype=np.float32)
    front_clean_prev4_bonus = np.zeros((1, 6), dtype=np.float32)
    front_clean_prev10_bonus = np.zeros((1, 6), dtype=np.float32)
    front_repeat_prev2_bonus = np.zeros((1, 6), dtype=np.float32)
    front_repeat_prev4_bonus = np.zeros((1, 6), dtype=np.float32)
    back_repeat_prev2_bonus = np.zeros((1, 3), dtype=np.float32)
    back_singleton_bonus = np.zeros((1, 12), dtype=np.float32)

    weight = 1.0 / max(1, len(base_windows))
    current_index = len(draws)
    for window_key in base_windows:
        hist_idx = hist_draws(current_index, int(WINDOW_VALUES[window_key]))
        front_clean_prev1_bonus[0] += float(weight) * centered_log_bonus(
            np.bincount(actual["front_clean_prev1"][hist_idx], minlength=6),
            alpha=1.0,
        )
        front_clean_prev4_bonus[0] += float(weight) * centered_log_bonus(
            np.bincount(actual["front_clean_prev4"][hist_idx], minlength=6),
            alpha=1.0,
        )
        front_clean_prev10_bonus[0] += float(weight) * centered_log_bonus(
            np.bincount(actual["front_clean_prev10"][hist_idx], minlength=6),
            alpha=1.0,
        )
        front_repeat_prev2_bonus[0] += float(weight) * centered_log_bonus(
            np.bincount(actual["front_repeat_prev2"][hist_idx], minlength=6),
            alpha=1.0,
        )
        front_repeat_prev4_bonus[0] += float(weight) * centered_log_bonus(
            np.bincount(actual["front_repeat_prev4"][hist_idx], minlength=6),
            alpha=1.0,
        )
        back_repeat_prev2_bonus[0] += float(weight) * centered_log_bonus(
            np.bincount(actual["back_repeat_prev2"][hist_idx], minlength=3),
            alpha=1.0,
        )
        singleton_counts = np.zeros(12, dtype=np.int32)
        for hist_draw_index in hist_idx:
            for number in draws[hist_draw_index].back_numbers:
                singleton_counts[int(number) - 1] += 1
        back_singleton_bonus[0] += float(weight) * centered_log_bonus(singleton_counts, alpha=1.0)

    return {
        "front_prev1_mask": front_prev1_mask,
        "front_prev2_mask": front_prev2_mask,
        "front_prev4_mask": front_prev4_mask,
        "front_prev10_mask": front_prev10_mask,
        "back_prev2_mask": back_prev2_mask,
        "front_clean_prev1_bonus": front_clean_prev1_bonus,
        "front_clean_prev4_bonus": front_clean_prev4_bonus,
        "front_clean_prev10_bonus": front_clean_prev10_bonus,
        "front_repeat_prev2_bonus": front_repeat_prev2_bonus,
        "front_repeat_prev4_bonus": front_repeat_prev4_bonus,
        "back_repeat_prev2_bonus": back_repeat_prev2_bonus,
        "back_singleton_bonus": back_singleton_bonus,
    }


def build_prediction_runtime(args: argparse.Namespace) -> dict[str, Any]:
    context = load_draw_context(args.source_file, str(args.base_report))
    paths: PathManager = context["paths"]
    selector_path = paths.processed_dir / "right_tail_mainline_v1" / "static_selector_entity_v1.npz"
    selector = build_entity_selector(selector_path)
    entity_cache = build_next_entity_cache(
        draws=context["draws"],
        selector=selector,
        base_windows=context["base_windows"],
        base_tail_feature_keys=context["base_tail_feature_keys"],
        pair_cfg=context["pair_cfg"],
        front_cfg=context["front_cfg"],
    )
    aux_cache = build_next_aux_cache(draws=context["draws"], base_windows=context["base_windows"])
    front_masks = numbers_to_mask_batch(selector["fronts"]).astype(np.uint64)
    pair_masks = numbers_to_mask_batch(PAIR_ARRAY).astype(np.uint64)
    return {
        "mode": "predict",
        "source_file": context["source_file"],
        "source_hash": context["source_hash"],
        "base_report": str(context["base_selection"]["report_path"]),
        "base_window_keys": context["base_windows"],
        "base_tail_feature_keys": context["base_tail_feature_keys"],
        "base_entity_feature_keys": context["base_entity_feature_keys"],
        "source_latest_issue": str(context["draws"][-1].issue_id),
        "source_latest_draw_date": str(context["draws"][-1].draw_date),
        "prediction_issue_id": next_issue_id(context["draws"]),
        "entity_selector": selector,
        "entity_cache": entity_cache,
        "aux_cache": aux_cache,
        "front_masks": front_masks,
        "pair_masks": pair_masks,
        "tail_flags": base_tail_flags(context["base_tail_feature_keys"]),
        "entity_flags": base_entity_flags(context["base_entity_feature_keys"]),
        "front_index_by_ticket": {
            tuple(int(value) for value in front.tolist()): int(index)
            for index, front in enumerate(selector["fronts"])
        },
        "pair_index_by_ticket": {
            tuple(int(value) for value in pair.tolist()): int(index)
            for index, pair in enumerate(PAIR_ARRAY)
        },
    }


def candidate_ids_from_arg(value: str) -> list[str]:
    requested = [item.strip() for item in str(value).split(",") if item.strip()]
    available = {str(item["candidate_id"]) for item in STRATEGY_VARIANTS}
    missing = [item for item in requested if item not in available]
    if missing:
        raise SystemExit(f"Unknown candidate ids: {missing}")
    return requested or [str(item["candidate_id"]) for item in STRATEGY_VARIANTS]


def ticket_key(front: list[int] | tuple[int, ...], back: list[int] | tuple[int, ...]) -> str:
    return f"{','.join(str(int(v)) for v in front)}|{','.join(str(int(v)) for v in back)}"


def build_gpu_context(runtime: dict[str, Any]) -> dict[str, Any]:
    if cp is None:
        raise SystemExit("score-device=gpu requires CuPy, but CuPy is not available in this Python environment.")
    selector = runtime["entity_selector"]
    return {
        "tail_combined_group_table": cp.asarray(selector["tail_combined_group_table"]),
        "tail_bridge_table": cp.asarray(selector["tail_bridge_table"]),
        "combined_entity_len_table": cp.asarray(selector["combined_entity_len_table"]),
        "combined_entity_group_count_table": cp.asarray(selector["combined_entity_group_count_table"]),
        "combined_entity_bridge_table": cp.asarray(selector["combined_entity_bridge_table"]),
        "combined_entity_has_run_table": cp.asarray(selector["combined_entity_has_run_table"]),
    }


def variant_score_terms_cpu(
    *,
    row_index: int,
    variant: dict[str, Any],
    runtime: dict[str, Any],
    back_weight: float,
) -> dict[str, np.ndarray]:
    entity_selector = runtime["entity_selector"]
    entity_cache = runtime["entity_cache"]
    aux_cache = runtime["aux_cache"]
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
        if runtime["tail_flags"]["front_tail_len"]:
            front_bonus += entity_cache["base_tail_front_len_bonus"][row_index][entity_selector["front_tail_len_by_front"]]
        if runtime["tail_flags"]["front_tail_mask"]:
            front_bonus += entity_cache["base_tail_front_mask_bonus"][row_index][tail_masks]
    if bool(variant["entity"]):
        if runtime["entity_flags"]["front_entity_run_len"]:
            front_bonus += entity_cache["front_entity_len_bonus"][row_index][entity_selector["front_entity_len"]]
        if runtime["entity_flags"]["front_entity_run_pattern"]:
            front_bonus += entity_cache["front_entity_pattern_bonus"][row_index][entity_selector["front_entity_pattern_id"]]
        if runtime["entity_flags"]["front_entity_group_count"]:
            front_bonus += entity_cache["front_entity_group_bonus"][row_index][entity_selector["front_entity_group_count"]]

    for key in variant["clean_front"]:
        mask = aux_cache[f"front_{key}_mask"][row_index]
        clean_count = (5 - np.bitwise_count(runtime["front_masks"] & mask).astype(np.int16)).astype(np.int8)
        front_bonus += aux_cache[f"front_clean_{key}_bonus"][row_index][clean_count]

    for key in variant["repeat_front"]:
        mask = aux_cache[f"front_{key}_mask"][row_index]
        repeat_count = np.bitwise_count(runtime["front_masks"] & mask).astype(np.int8)
        front_bonus += aux_cache[f"front_repeat_{key}_bonus"][row_index][repeat_count]

    pair_scores = np.maximum(entity_cache["pair_raw"][row_index], 0.0)
    pair_log_scores = np.full(len(PAIR_ARRAY), -np.inf, dtype=np.float32)
    positive = pair_scores > 0.0
    pair_log_scores[positive] = np.log(pair_scores[positive]).astype(np.float32)

    pair_bonus = np.zeros(len(PAIR_ARRAY), dtype=np.float32)
    for key in variant["repeat_back"]:
        mask = aux_cache[f"back_{key}_mask"][row_index]
        repeat_count = np.bitwise_count(runtime["pair_masks"] & mask).astype(np.int8)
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

    return {
        "front_log_scores": front_log_scores,
        "front_bonus": front_bonus,
        "pair_bonus": pair_bonus,
        "weighted_pair_log_scores": (float(back_weight) * pair_log_scores).astype(np.float32),
    }


def variant_total_scores_gpu(
    *,
    row_index: int,
    variant: dict[str, Any],
    runtime: dict[str, Any],
    gpu_context: dict[str, Any],
    back_weight: float,
) -> Any:
    terms = variant_score_terms_cpu(
        row_index=row_index,
        variant=variant,
        runtime=runtime,
        back_weight=float(back_weight),
    )
    scores = cp.asarray(terms["front_log_scores"])[:, None]
    scores = scores + cp.asarray(terms["front_bonus"])[:, None]

    combined_bonus = None
    if bool(variant["tail"]):
        if runtime["tail_flags"]["combined_tail_group_count"]:
            table = gpu_context["tail_combined_group_table"]
            values = cp.asarray(runtime["entity_cache"]["base_tail_combined_group_bonus"][row_index])
            combined_bonus = values[table] if combined_bonus is None else combined_bonus + values[table]
        if runtime["tail_flags"]["cross_zone_bridge"]:
            table = gpu_context["tail_bridge_table"]
            values = cp.asarray(runtime["entity_cache"]["base_tail_bridge_bonus"][row_index])
            combined_bonus = values[table] if combined_bonus is None else combined_bonus + values[table]
    if bool(variant["entity"]):
        if runtime["entity_flags"]["combined_entity_run_len"]:
            table = gpu_context["combined_entity_len_table"]
            values = cp.asarray(runtime["entity_cache"]["combined_entity_len_bonus"][row_index])
            combined_bonus = values[table] if combined_bonus is None else combined_bonus + values[table]
        if runtime["entity_flags"]["combined_entity_group_count"]:
            table = gpu_context["combined_entity_group_count_table"]
            values = cp.asarray(runtime["entity_cache"]["combined_entity_group_bonus"][row_index])
            combined_bonus = values[table] if combined_bonus is None else combined_bonus + values[table]
        if runtime["entity_flags"]["cross_zone_entity_bridge"]:
            table = gpu_context["combined_entity_bridge_table"]
            values = cp.asarray(runtime["entity_cache"]["entity_bridge_bonus"][row_index])
            combined_bonus = values[table] if combined_bonus is None else combined_bonus + values[table]
    if combined_bonus is not None:
        scores = scores + combined_bonus

    scores = scores + cp.asarray(terms["pair_bonus"])[None, :]
    scores = scores + cp.asarray(terms["weighted_pair_log_scores"])[None, :]
    scores = scores.astype(cp.float32, copy=False)
    if bool(variant["entity"]) and runtime["entity_flags"]["gate_combined_entity_run"]:
        scores = cp.where(gpu_context["combined_entity_has_run_table"], scores, -cp.inf)
    return scores


def top_flat_indices_gpu(scores: Any, limit: int) -> tuple[np.ndarray, np.ndarray]:
    scores_cpu = cp.asnumpy(scores)
    flat_indices = top_flat_indices(scores_cpu, int(limit))
    return flat_indices, scores_cpu.ravel()[flat_indices].astype(np.float32, copy=False)


def build_topk_rows_for_runtime(
    *,
    runtime: dict[str, Any],
    candidate_ids: list[str],
    topk: int,
    back_weight: float,
    include_truth: bool,
    score_device: str,
) -> list[dict[str, Any]]:
    fronts = runtime["entity_selector"]["fronts"]
    variant_by_id = {str(item["candidate_id"]): item for item in STRATEGY_VARIANTS}
    rows: list[dict[str, Any]] = []
    issue_ids = [str(value) for value in runtime["entity_cache"]["issue_ids"].tolist()]
    draw_dates = [str(value) for value in runtime["entity_cache"]["draw_date_strs"].tolist()]
    gpu_context = build_gpu_context(runtime) if str(score_device) == "gpu" else None
    for row_index, issue_id in enumerate(issue_ids):
        truth_front: tuple[int, ...] | None = None
        truth_back: tuple[int, ...] | None = None
        if include_truth:
            truth_front = tuple(int(value) for value in runtime["entity_cache"]["truth_fronts"][row_index].tolist())
            truth_back = tuple(int(value) for value in runtime["entity_cache"]["truth_backs"][row_index].tolist())
        for candidate_id in candidate_ids:
            if str(score_device) == "gpu":
                scores = variant_total_scores_gpu(
                    row_index=row_index,
                    variant=variant_by_id[candidate_id],
                    runtime=runtime,
                    gpu_context=gpu_context,
                    back_weight=float(back_weight),
                )
                flat_indices, selected_scores = top_flat_indices_gpu(scores, int(topk))
                del scores
            else:
                scores = variant_total_scores(
                    row_index=row_index,
                    variant=variant_by_id[candidate_id],
                    entity_cache=runtime["entity_cache"],
                    entity_selector=runtime["entity_selector"],
                    aux_cache=runtime["aux_cache"],
                    front_masks=runtime["front_masks"],
                    pair_masks=runtime["pair_masks"],
                    tail_flags=runtime["tail_flags"],
                    entity_flags=runtime["entity_flags"],
                    back_weight=float(back_weight),
                )
                flat_scores = scores.ravel()
                flat_indices = top_flat_indices(scores, int(topk))
                selected_scores = flat_scores[flat_indices].astype(np.float32, copy=False)
            for rank, (flat_index, selected_score) in enumerate(zip(flat_indices.tolist(), selected_scores.tolist()), start=1):
                front_index = int(flat_index // len(PAIR_ARRAY))
                pair_index = int(flat_index % len(PAIR_ARRAY))
                if include_truth and truth_front is not None and truth_back is not None:
                    rows.append(
                        evaluate_top_selection(
                            phase=str(runtime.get("phase", "backtest")),
                            issue_id=issue_id,
                            draw_date=draw_dates[row_index],
                            candidate_id=candidate_id,
                            variant_rank=rank,
                            score=float(selected_score),
                            front_index=front_index,
                            pair_index=pair_index,
                            fronts=fronts,
                            truth_front=truth_front,
                            truth_back=truth_back,
                            payout_table=runtime["entity_cache"]["payout_tables"][row_index],
                            prize_level_table=runtime["entity_cache"]["prize_level_tables"][row_index],
                        )
                    )
                else:
                    ticket_front = [int(value) for value in fronts[front_index].tolist()]
                    ticket_back = [int(value) for value in PAIR_ARRAY[pair_index].tolist()]
                    rows.append(
                        {
                            "phase": "predict",
                            "issue_id": issue_id,
                            "draw_date": draw_dates[row_index],
                            "candidate_id": candidate_id,
                            "variant_rank": int(rank),
                            "ticket_front": ticket_front,
                            "ticket_back": ticket_back,
                            "ticket_key": ticket_key(ticket_front, ticket_back),
                            "selection_score_log": round(float(selected_score), 6),
                            "front_index": front_index,
                            "pair_index": pair_index,
                        }
                    )
    return rows


def build_entry_from_topk_rows(topk_rows: list[dict[str, Any]], topk_levels: list[int]) -> dict[str, Any]:
    level_payloads = [summarize_level(topk_rows, level) for level in topk_levels]
    max_level = max(topk_levels)
    max_level_payload = level_payloads[-1]
    first_levels = first_hit_levels_local(level_payloads)
    issue_rows = []
    for row in max_level_payload["issue_summaries"]:
        issue_rows.append(
            {
                "issue_id": row["issue_id"],
                "draw_date": row["draw_date"],
                "max_level": max_level,
                "unique_ticket_count": row["unique_ticket_count"],
                "buy_all_profit": row["buy_all_profit"],
                "best_profit": row["best_profit"],
                "best_priority": row["best_priority"],
                "first_hit_levels": first_levels.get(str(row["issue_id"]), {}),
            }
        )
    right_tail_rows = choose_right_tail_rows(issue_rows, None)
    return {
        "topk_levels": list(topk_levels),
        "level_summaries": [{key: value for key, value in item.items() if key != "issue_summaries"} for item in level_payloads],
        "max_level_issue_rows": issue_rows,
        "right_tail_entry_rows": right_tail_rows,
        "right_tail_issue_ids": sorted(str(row["issue_id"]) for row in right_tail_rows),
    }


def first_hit_levels_local(level_payloads: list[dict[str, Any]]) -> dict[str, dict[str, int | None]]:
    issue_ids = sorted({row["issue_id"] for payload in level_payloads for row in payload["issue_summaries"]})
    output = {
        issue_id: {"cash": None, "front3": None, "front4": None, "back_full": None, "close": None, "high_grade": None}
        for issue_id in issue_ids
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


def top_predraw_entry_candidates(rows: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    by_ticket: dict[str, dict[str, Any]] = {}
    for row in rows:
        key = str(row["ticket_key"])
        existing = by_ticket.get(key)
        if existing is None or (
            int(row["variant_rank"]),
            -float(row["selection_score_log"]),
            str(row["candidate_id"]),
        ) < (
            int(existing["variant_rank"]),
            -float(existing["selection_score_log"]),
            str(existing["candidate_id"]),
        ):
            by_ticket[key] = row
    return sorted(
        by_ticket.values(),
        key=lambda row: (int(row["variant_rank"]), -float(row["selection_score_log"]), str(row["candidate_id"])),
    )[: int(limit)]


def load_blocker_rules(policy: str, path: str) -> list[list[str]]:
    if str(policy) == "none":
        return []
    if str(policy) != "latest_iterative":
        raise SystemExit(f"Unknown blocker policy: {policy}")
    p = Path(path)
    if not p.exists():
        raise SystemExit(f"Blocker rule file not found: {p}")
    payload = read_json(p)
    rules: list[list[str]] = []
    for step in payload.get("steps", []):
        rule = step.get("rule")
        if isinstance(rule, list) and all(isinstance(item, str) for item in rule):
            rules.append([str(item) for item in rule])
    if not rules:
        raise SystemExit(f"No blocker rules found in {p}")
    return rules


def rule_mask(predicates: dict[str, np.ndarray], rule: list[str]) -> np.ndarray:
    mask: np.ndarray | None = None
    for atom in rule:
        if atom not in predicates:
            raise KeyError(f"blocker atom not available for this issue: {atom}")
        mask = predicates[atom] if mask is None else (mask & predicates[atom])
    if mask is None:
        raise ValueError("empty blocker rule")
    return mask.astype(np.bool_)


def blocker_kill_mask(predicates: dict[str, np.ndarray], rules: list[list[str]], size: int) -> np.ndarray:
    kill = np.zeros(int(size), dtype=np.bool_)
    for rule in rules:
        kill |= rule_mask(predicates, rule)
    return kill


def skeleton_front_keep(front_to_skeleton_ids: np.ndarray, keep_skeleton: np.ndarray) -> np.ndarray:
    return np.any(keep_skeleton[front_to_skeleton_ids], axis=1)


def rank_true_front4_among_survivors(
    scores: np.ndarray,
    true_ids: list[int],
    survivor_mask: np.ndarray,
) -> dict[str, Any]:
    surviving_true = [int(item) for item in true_ids if bool(survivor_mask[int(item)])]
    if not surviving_true:
        return {"truth_survives": False, "rank": None, "best_true_id": None, "best_true_front4_score": None}
    candidates = []
    for true_id in surviving_true:
        score = float(scores[int(true_id)])
        rank = int(np.count_nonzero((scores > score) & survivor_mask)) + 1
        candidates.append((rank, -score, int(true_id)))
    rank, neg_score, best_id = min(candidates)
    return {
        "truth_survives": True,
        "rank": int(rank),
        "best_true_id": int(best_id),
        "best_true_front4_score": round_float(-float(neg_score)),
    }


def top_skeleton_rows(
    *,
    skeletons: np.ndarray,
    scores: np.ndarray,
    support_counts: np.ndarray,
    max_ext: np.ndarray,
    survivor_mask: np.ndarray,
    limit: int,
) -> list[dict[str, Any]]:
    ids = np.flatnonzero(survivor_mask)
    if ids.size <= 0:
        return []
    ordered = ids[np.argsort(scores[ids])[::-1]]
    rows: list[dict[str, Any]] = []
    for rank, skeleton_id in enumerate(ordered[: int(limit)].tolist(), start=1):
        rows.append(
            {
                "front4_rank": int(rank),
                "skeleton_id": int(skeleton_id),
                "front4": [int(value) for value in skeletons[int(skeleton_id)].tolist()],
                "front4_score": round_float(scores[int(skeleton_id)]),
                "support_top5000": int(support_counts[int(skeleton_id)]),
                "max_extension_score": round_float(max_ext[int(skeleton_id)]),
            }
        )
    return rows


def variant_total_scores_for_front_indices(
    *,
    row_index: int,
    variant: dict[str, Any],
    runtime: dict[str, Any],
    front_indices: np.ndarray,
    back_weight: float,
) -> np.ndarray:
    front_indices = np.asarray(front_indices, dtype=np.int64)
    if front_indices.size <= 0:
        return np.zeros((0, len(PAIR_ARRAY)), dtype=np.float32)

    entity_selector = runtime["entity_selector"]
    entity_cache = runtime["entity_cache"]
    aux_cache = runtime["aux_cache"]
    fronts = entity_selector["fronts"][front_indices]
    front_masks = runtime["front_masks"][front_indices]
    tail_masks = entity_selector["tail_masks"][front_indices]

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
        if runtime["tail_flags"]["front_tail_len"]:
            front_bonus += entity_cache["base_tail_front_len_bonus"][row_index][
                entity_selector["front_tail_len_by_front"][front_indices]
            ]
        if runtime["tail_flags"]["front_tail_mask"]:
            front_bonus += entity_cache["base_tail_front_mask_bonus"][row_index][tail_masks]
    if bool(variant["entity"]):
        if runtime["entity_flags"]["front_entity_run_len"]:
            front_bonus += entity_cache["front_entity_len_bonus"][row_index][
                entity_selector["front_entity_len"][front_indices]
            ]
        if runtime["entity_flags"]["front_entity_run_pattern"]:
            front_bonus += entity_cache["front_entity_pattern_bonus"][row_index][
                entity_selector["front_entity_pattern_id"][front_indices]
            ]
        if runtime["entity_flags"]["front_entity_group_count"]:
            front_bonus += entity_cache["front_entity_group_bonus"][row_index][
                entity_selector["front_entity_group_count"][front_indices]
            ]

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
        repeat_count = np.bitwise_count(runtime["pair_masks"] & mask).astype(np.int8)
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
        if runtime["tail_flags"]["combined_tail_group_count"]:
            combined_bonus += entity_cache["base_tail_combined_group_bonus"][row_index][
                entity_selector["tail_combined_group_table"][front_indices]
            ]
        if runtime["tail_flags"]["cross_zone_bridge"]:
            combined_bonus += entity_cache["base_tail_bridge_bonus"][row_index][
                entity_selector["tail_bridge_table"][front_indices]
            ]
    if bool(variant["entity"]):
        if runtime["entity_flags"]["combined_entity_run_len"]:
            combined_bonus += entity_cache["combined_entity_len_bonus"][row_index][
                entity_selector["combined_entity_len_table"][front_indices]
            ]
        if runtime["entity_flags"]["combined_entity_group_count"]:
            combined_bonus += entity_cache["combined_entity_group_bonus"][row_index][
                entity_selector["combined_entity_group_count_table"][front_indices]
            ]
        if runtime["entity_flags"]["cross_zone_entity_bridge"]:
            combined_bonus += entity_cache["entity_bridge_bonus"][row_index][
                entity_selector["combined_entity_bridge_table"][front_indices]
            ]

    total_scores = (
        front_log_scores[:, None]
        + front_bonus[:, None]
        + combined_bonus
        + pair_bonus[None, :]
        + float(back_weight) * pair_log_scores[None, :]
    ).astype(np.float32)
    if bool(variant["entity"]) and runtime["entity_flags"]["gate_combined_entity_run"]:
        total_scores = np.where(
            entity_selector["combined_entity_has_run_table"][front_indices],
            total_scores,
            -np.inf,
        )
    return total_scores


def top_filtered_ticket_rows(
    *,
    runtime: dict[str, Any],
    row_index: int,
    candidate_ids: list[str],
    front_keep: np.ndarray,
    back_weight: float,
    limit_per_candidate: int,
    include_truth: bool,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    fronts = runtime["entity_selector"]["fronts"]
    variant_by_id = {str(item["candidate_id"]): item for item in STRATEGY_VARIANTS}
    issue_id = str(runtime["entity_cache"]["issue_ids"][row_index])
    draw_date = str(runtime["entity_cache"]["draw_date_strs"][row_index])
    truth_front: set[int] | None = None
    truth_back: set[int] | None = None
    payout_table = None
    prize_table = None
    if include_truth:
        truth_front = {int(value) for value in runtime["entity_cache"]["truth_fronts"][row_index].tolist()}
        truth_back = {int(value) for value in runtime["entity_cache"]["truth_backs"][row_index].tolist()}
        payout_table = runtime["entity_cache"]["payout_tables"][row_index]
        prize_table = runtime["entity_cache"]["prize_level_tables"][row_index]

    front_indices = np.flatnonzero(front_keep)
    if front_indices.size <= 0:
        return rows

    for candidate_id in candidate_ids:
        scores = variant_total_scores_for_front_indices(
            row_index=row_index,
            variant=variant_by_id[candidate_id],
            runtime=runtime,
            front_indices=front_indices,
            back_weight=float(back_weight),
        )
        flat_scores = scores.ravel()
        for rank, flat_index in enumerate(top_flat_indices(scores, int(limit_per_candidate)).tolist(), start=1):
            front_index = int(front_indices[int(flat_index // len(PAIR_ARRAY))])
            pair_index = int(flat_index % len(PAIR_ARRAY))
            ticket_front = [int(value) for value in fronts[front_index].tolist()]
            ticket_back = [int(value) for value in PAIR_ARRAY[pair_index].tolist()]
            row = {
                "issue_id": issue_id,
                "draw_date": draw_date,
                "candidate_id": candidate_id,
                "filtered_rank": int(rank),
                "ticket_front": ticket_front,
                "ticket_back": ticket_back,
                "ticket_key": ticket_key(ticket_front, ticket_back),
                "selection_score_log": round(float(flat_scores[flat_index]), 6),
                "front_index": front_index,
                "pair_index": pair_index,
            }
            if include_truth and truth_front is not None and truth_back is not None and payout_table is not None and prize_table is not None:
                front_hits = len(set(ticket_front) & truth_front)
                back_hits = len(set(ticket_back) & truth_back)
                revenue = float(payout_table[front_hits, back_hits])
                row.update(
                    {
                        "truth_front": sorted(truth_front),
                        "truth_back": sorted(truth_back),
                        "front_hits": int(front_hits),
                        "back_hits": int(back_hits),
                        "hit_pattern": f"{front_hits}+{back_hits}",
                        "prize_level": int(prize_table[front_hits, back_hits]),
                        "ticket_revenue": round(float(revenue), 6),
                        "ticket_profit": round(float(revenue - 2.0), 6),
                    }
                )
            rows.append(row)
    return rows


def rank_exact_ticket_after_front_keep(
    *,
    runtime: dict[str, Any],
    row_index: int,
    candidate_id: str,
    front_keep: np.ndarray,
    back_weight: float,
) -> dict[str, Any]:
    truth_front = tuple(int(value) for value in runtime["entity_cache"]["truth_fronts"][row_index].tolist())
    truth_back = tuple(int(value) for value in runtime["entity_cache"]["truth_backs"][row_index].tolist())
    front_index = runtime["front_index_by_ticket"].get(truth_front)
    pair_index = runtime["pair_index_by_ticket"].get(truth_back)
    if front_index is None or pair_index is None:
        return {"truth_available": False, "truth_front_kept": False, "filtered_truth_rank": None, "kept_ticket_count": 0}
    variant_by_id = {str(item["candidate_id"]): item for item in STRATEGY_VARIANTS}
    variant = variant_by_id[candidate_id]
    front_indices = np.flatnonzero(front_keep)
    if front_indices.size > 0:
        scores = variant_total_scores_for_front_indices(
            row_index=row_index,
            variant=variant,
            runtime=runtime,
            front_indices=front_indices,
            back_weight=float(back_weight),
        )
        finite_keep = np.isfinite(scores)
        kept_ticket_count = int(np.count_nonzero(finite_keep))
    else:
        scores = np.zeros((0, len(PAIR_ARRAY)), dtype=np.float32)
        finite_keep = np.zeros_like(scores, dtype=np.bool_)
        kept_ticket_count = 0

    truth_kept = bool(front_keep[int(front_index)])
    if truth_kept:
        local_positions = np.flatnonzero(front_indices == int(front_index))
        truth_score = float(scores[int(local_positions[0]), int(pair_index)]) if local_positions.size else float("-inf")
    else:
        truth_only = variant_total_scores_for_front_indices(
            row_index=row_index,
            variant=variant,
            runtime=runtime,
            front_indices=np.array([int(front_index)], dtype=np.int64),
            back_weight=float(back_weight),
        )
        truth_score = float(truth_only[0, int(pair_index)])

    if not truth_kept or not np.isfinite(truth_score):
        return {
            "truth_available": True,
            "truth_front_kept": truth_kept,
            "filtered_truth_rank": None,
            "truth_score": round_float(truth_score),
            "kept_ticket_count": kept_ticket_count,
        }
    return {
        "truth_available": True,
        "truth_front_kept": True,
        "filtered_truth_rank": int(np.count_nonzero((scores > truth_score) & finite_keep)) + 1,
        "truth_score": round_float(truth_score),
        "kept_ticket_count": kept_ticket_count,
    }


def summarize_rank_rows(rows: list[dict[str, Any]], key: str) -> dict[str, Any]:
    ranks = [int(row[key]) for row in rows if row.get(key) is not None]
    if not ranks:
        return {"issue_count": len(rows), "ranked_count": 0, "top1": 0, "top3": 0, "top10": 0, "top100": 0, "top1000": 0, "median_rank": None, "worst_rank": None}
    arr = np.asarray(ranks, dtype=np.int64)
    return {
        "issue_count": len(rows),
        "ranked_count": len(ranks),
        "top1": int(np.count_nonzero(arr <= 1)),
        "top3": int(np.count_nonzero(arr <= 3)),
        "top10": int(np.count_nonzero(arr <= 10)),
        "top100": int(np.count_nonzero(arr <= 100)),
        "top1000": int(np.count_nonzero(arr <= 1000)),
        "median_rank": round_float(float(np.median(arr)), 3),
        "worst_rank": int(np.max(arr)),
    }


def build_mainline_for_runtime(
    *,
    runtime: dict[str, Any],
    mode: str,
    entry_issue_ids: set[str] | None,
    args: argparse.Namespace,
) -> dict[str, Any]:
    candidate_ids = candidate_ids_from_arg(str(args.rank_candidate_ids))
    variant_by_id = {str(item["candidate_id"]): item for item in STRATEGY_VARIANTS}
    if str(args.skeleton_candidate_id) not in variant_by_id:
        raise SystemExit(f"Unknown skeleton_candidate_id: {args.skeleton_candidate_id}")
    blocker_rules = load_blocker_rules(str(args.blocker_policy), str(args.blocker_rules))

    front4_payload = build_front4_index(runtime["entity_selector"]["fronts"])
    skeletons = front4_payload["skeletons"]
    skeleton_masks = mask_for_skeletons(skeletons)
    static_features = build_static_features(front4_payload, skeleton_masks)
    skeleton_to_front_indices = build_skeleton_to_front_indices(
        front4_payload["front_to_skeleton_ids"],
        int(skeletons.shape[0]),
    )
    del skeleton_to_front_indices  # kept here to make the layer-2 dependency explicit.

    issue_ids = [str(value) for value in runtime["entity_cache"]["issue_ids"].tolist()]
    draw_dates = [str(value) for value in runtime["entity_cache"]["draw_date_strs"].tolist()]
    skeleton_variant = variant_by_id[str(args.skeleton_candidate_id)]

    layer_rows: list[dict[str, Any]] = []
    skeleton_rows: list[dict[str, Any]] = []
    ticket_rows: list[dict[str, Any]] = []
    exact_rank_rows: list[dict[str, Any]] = []

    for row_index, issue_id in enumerate(issue_ids):
        if entry_issue_ids is not None and issue_id not in entry_issue_ids:
            continue
        front_scores = variant_front_scores(row_index, skeleton_variant, runtime)
        agg = aggregate_front5_to_front4(
            front_scores,
            front4_payload["front_to_skeleton_ids"],
            int(skeletons.shape[0]),
        )
        support_counts = agg["support_counts"][int(args.support_window)]
        max_ext = agg["max_ext"]
        support_order = skeleton_order_by_support(support_counts, max_ext)
        protected_ids = support_order[: min(int(args.skeleton_level), int(support_order.size))]
        protected_mask = np.zeros(int(skeletons.shape[0]), dtype=np.bool_)
        protected_mask[protected_ids] = True

        direct_scores = direct_front4_scores(
            row_index=row_index,
            variant=skeleton_variant,
            runtime=runtime,
            front4_payload=front4_payload,
            skeleton_masks=skeleton_masks,
            score_mode=str(args.front4_score_mode),
        )
        features = build_issue_features(
            row_index=row_index,
            runtime=runtime,
            static_features=static_features,
            skeletons=skeletons,
            skeleton_masks=skeleton_masks,
        )
        predicates = predicate_masks(features)
        kill_mask = blocker_kill_mask(predicates, blocker_rules, int(skeletons.shape[0])) if blocker_rules else np.zeros(int(skeletons.shape[0]), dtype=np.bool_)
        survivor_mask = protected_mask & (~kill_mask)
        if not np.any(survivor_mask):
            blocker_status = "all_killed"
        else:
            blocker_status = "applied" if blocker_rules else "none"
        final_front_keep = skeleton_front_keep(front4_payload["front_to_skeleton_ids"], survivor_mask)

        truth_payload: dict[str, Any] = {}
        if mode == "backtest":
            truth_front = [int(value) for value in runtime["entity_cache"]["truth_fronts"][row_index].tolist()]
            truth_ids = true_skeleton_ids(truth_front, front4_payload["skeleton_index"])
            best_big_rank = min(rank_pair_desc(support_counts, max_ext, item) for item in truth_ids)
            layer3_rank = rank_true_front4_among_survivors(direct_scores, truth_ids, survivor_mask)
            truth_payload = {
                "truth_front": truth_front,
                "layer2_best_true_front4_rank": int(best_big_rank),
                "layer2_truth_front_kept": any(bool(protected_mask[int(item)]) for item in truth_ids),
                "layer3_truth_survives": bool(layer3_rank["truth_survives"]),
                "layer3_best_true_front4_rank": layer3_rank["rank"],
                "layer3_best_true_front4": (
                    [int(value) for value in skeletons[int(layer3_rank["best_true_id"])].tolist()]
                    if layer3_rank["best_true_id"] is not None
                    else None
                ),
            }

        layer_rows.append(
            {
                "issue_id": issue_id,
                "draw_date": draw_dates[row_index],
                "mode": mode,
                "layer1_entry_passed": True if mode == "predict" else issue_id in (entry_issue_ids or set()),
                "layer2_skeleton_candidate_id": str(args.skeleton_candidate_id),
                "layer2_support_window": int(args.support_window),
                "layer2_skeleton_level": int(args.skeleton_level),
                "layer2_protected_skeleton_count": int(np.count_nonzero(protected_mask)),
                "layer2_kept_front5_count": int(np.count_nonzero(skeleton_front_keep(front4_payload["front_to_skeleton_ids"], protected_mask))),
                "layer3_blocker_policy": str(args.blocker_policy),
                "layer3_blocker_rule_count": len(blocker_rules),
                "layer3_blocker_status": blocker_status,
                "layer3_killed_protected_skeleton_count": int(np.count_nonzero(protected_mask & kill_mask)),
                "layer3_survivor_skeleton_count": int(np.count_nonzero(survivor_mask)),
                "layer4_kept_front5_count": int(np.count_nonzero(final_front_keep)),
                **truth_payload,
            }
        )
        for row in top_skeleton_rows(
            skeletons=skeletons,
            scores=direct_scores,
            support_counts=support_counts,
            max_ext=max_ext,
            survivor_mask=protected_mask,
            limit=int(args.skeleton_output_limit),
        ):
            skeleton_rows.append({"issue_id": issue_id, "draw_date": draw_dates[row_index], "stage": "layer2_big_cut", **row})
        for row in top_skeleton_rows(
            skeletons=skeletons,
            scores=direct_scores,
            support_counts=support_counts,
            max_ext=max_ext,
            survivor_mask=survivor_mask,
            limit=int(args.skeleton_output_limit),
        ):
            skeleton_rows.append({"issue_id": issue_id, "draw_date": draw_dates[row_index], "stage": "layer3_after_blocker", **row})
        ticket_rows.extend(
            top_filtered_ticket_rows(
                runtime=runtime,
                row_index=row_index,
                candidate_ids=candidate_ids,
                front_keep=final_front_keep,
                back_weight=float(args.back_weight),
                limit_per_candidate=int(args.ticket_output_limit),
                include_truth=mode == "backtest",
            )
        )
        if mode == "backtest":
            for candidate_id in candidate_ids:
                rank_payload = rank_exact_ticket_after_front_keep(
                    runtime=runtime,
                    row_index=row_index,
                    candidate_id=candidate_id,
                    front_keep=final_front_keep,
                    back_weight=float(args.back_weight),
                )
                exact_rank_rows.append(
                    {
                        "issue_id": issue_id,
                        "draw_date": draw_dates[row_index],
                        "candidate_id": candidate_id,
                        **rank_payload,
                    }
                )

    exact_best_by_issue: list[dict[str, Any]] = []
    for issue_id, rows in group_by(exact_rank_rows, "issue_id").items():
        available = [row for row in rows if row.get("filtered_truth_rank") is not None]
        if available:
            exact_best_by_issue.append(min(available, key=lambda row: int(row["filtered_truth_rank"])))
        elif rows:
            exact_best_by_issue.append(dict(rows[0]))
    ticket_best_rows = []
    if mode == "backtest":
        for issue_id, rows in group_by(ticket_rows, "issue_id").items():
            ticket_best_rows.append(
                max(
                    rows,
                    key=lambda row: (
                        int(row.get("front_hits", 0)),
                        int(row.get("back_hits", 0)),
                        float(row.get("ticket_profit", -2.0)),
                    ),
                )
            )

    return {
        "layer_rows": layer_rows,
        "skeleton_rows": skeleton_rows,
        "ticket_rows": ticket_rows,
        "exact_rank_rows": exact_rank_rows,
        "summary": {
            "issue_count": len(layer_rows),
            "layer2_truth_front_kept_count": sum(1 for row in layer_rows if bool(row.get("layer2_truth_front_kept", False))),
            "layer3_front4_rank_summary": summarize_rank_rows(layer_rows, "layer3_best_true_front4_rank") if mode == "backtest" else None,
            "layer4_exact_ticket_best_rank_summary": summarize_rank_rows(exact_best_by_issue, "filtered_truth_rank") if mode == "backtest" else None,
            "layer4_top_ticket_hit_counts": dict(Counter(row.get("hit_pattern", "") for row in ticket_best_rows if row.get("hit_pattern"))) if mode == "backtest" else None,
            "blocker_status_counts": dict(Counter(str(row["layer3_blocker_status"]) for row in layer_rows)),
        },
    }


def group_by(rows: list[dict[str, Any]], key: str) -> dict[str, list[dict[str, Any]]]:
    grouped: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row[key])].append(row)
    return dict(grouped)


def build_backtest_payload(args: argparse.Namespace) -> dict[str, Any]:
    runtime_args = SimpleNamespace(
        source_file=args.source_file,
        base_report=args.base_report,
        phase=args.phase,
        start=args.start,
        end=args.end,
    )
    runtime = build_runtime(runtime_args)
    runtime["phase"] = str(args.phase)
    candidate_ids = candidate_ids_from_arg(str(args.rank_candidate_ids))
    topk_levels = parse_topk_levels(str(args.topk_levels))
    topk_rows = build_topk_rows_for_runtime(
        runtime=runtime,
        candidate_ids=candidate_ids,
        topk=max(topk_levels),
        back_weight=float(args.back_weight),
        include_truth=True,
        score_device=str(args.score_device),
    )
    entry = build_entry_from_topk_rows(topk_rows, topk_levels)
    mainline = build_mainline_for_runtime(
        runtime=runtime,
        mode="backtest",
        entry_issue_ids=set(entry["right_tail_issue_ids"]),
        args=args,
    )
    return {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "mode": "backtest",
        "source_file": str(runtime["source_file"]),
        "source_hash": runtime["source_hash"],
        "base_report": str(runtime["base_report"]),
        "period": {"phase": str(args.phase), "start": str(args.start), "end": str(args.end)},
        "config": config_payload(args),
        "entry": entry,
        "mainline": {key: value for key, value in mainline.items() if key not in ("ticket_rows", "skeleton_rows", "exact_rank_rows", "layer_rows")},
        "row_counts": {
            "topk_rows": len(topk_rows),
            "layer_rows": len(mainline["layer_rows"]),
            "skeleton_rows": len(mainline["skeleton_rows"]),
            "ticket_rows": len(mainline["ticket_rows"]),
            "exact_rank_rows": len(mainline["exact_rank_rows"]),
        },
        "_rows": {
            "topk_rows": topk_rows,
            "layer_rows": mainline["layer_rows"],
            "skeleton_rows": mainline["skeleton_rows"],
            "ticket_rows": mainline["ticket_rows"],
            "exact_rank_rows": mainline["exact_rank_rows"],
        },
    }


def build_predict_payload(args: argparse.Namespace) -> dict[str, Any]:
    runtime = build_prediction_runtime(args)
    candidate_ids = candidate_ids_from_arg(str(args.rank_candidate_ids))
    topk_rows = build_topk_rows_for_runtime(
        runtime=runtime,
        candidate_ids=candidate_ids,
        topk=int(args.prediction_topk),
        back_weight=float(args.back_weight),
        include_truth=False,
        score_device=str(args.score_device),
    )
    mainline = build_mainline_for_runtime(runtime=runtime, mode="predict", entry_issue_ids=None, args=args)
    return {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "mode": "predict",
        "prediction_scope": "engineering_signal_pack_not_final_execution_decision",
        "source_file": str(runtime["source_file"]),
        "source_hash": runtime["source_hash"],
        "source_latest_issue": runtime["source_latest_issue"],
        "source_latest_draw_date": runtime["source_latest_draw_date"],
        "prediction_issue_id": runtime["prediction_issue_id"],
        "base_report": str(runtime["base_report"]),
        "config": config_payload(args),
        "entry": {
            "entry_mode": "pre_draw_system_candidate_pool",
            "truth_is_not_available": True,
            "right_tail_label_status": "pending_actual_result",
            "candidate_pool_topk_per_variant": int(args.prediction_topk),
            "entry_candidate_count": len(topk_rows),
            "entry_candidates": top_predraw_entry_candidates(topk_rows, int(args.prediction_output_limit)),
        },
        "mainline": {key: value for key, value in mainline.items() if key not in ("ticket_rows", "skeleton_rows", "exact_rank_rows", "layer_rows")},
        "row_counts": {
            "topk_rows": len(topk_rows),
            "layer_rows": len(mainline["layer_rows"]),
            "skeleton_rows": len(mainline["skeleton_rows"]),
            "ticket_rows": len(mainline["ticket_rows"]),
        },
        "_rows": {
            "topk_rows": topk_rows,
            "layer_rows": mainline["layer_rows"],
            "skeleton_rows": mainline["skeleton_rows"],
            "ticket_rows": mainline["ticket_rows"],
        },
    }


def config_payload(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "topk_levels": str(args.topk_levels),
        "prediction_topk": int(args.prediction_topk),
        "rank_candidate_ids": candidate_ids_from_arg(str(args.rank_candidate_ids)),
        "skeleton_candidate_id": str(args.skeleton_candidate_id),
        "support_window": int(args.support_window),
        "skeleton_level": int(args.skeleton_level),
        "front4_score_mode": str(args.front4_score_mode),
        "blocker_policy": str(args.blocker_policy),
        "blocker_rules": str(args.blocker_rules),
        "back_weight": float(args.back_weight),
        "score_device": str(args.score_device),
        "skeleton_output_limit": int(args.skeleton_output_limit),
        "ticket_output_limit": int(args.ticket_output_limit),
    }


def markdown_report(payload: dict[str, Any]) -> str:
    lines = [
        "# RightTail Mainline v1",
        "",
        f"- created_at: {payload['created_at']}",
        f"- mode: {payload['mode']}",
        f"- source_file: {payload['source_file']}",
        f"- source_hash: {payload['source_hash']}",
    ]
    if payload["mode"] == "backtest":
        period = payload["period"]
        entry = payload["entry"]
        lines.extend(
            [
                f"- period: {period['phase']} {period['start']} ~ {period['end']}",
                f"- right_tail_entry_count: {len(entry['right_tail_issue_ids'])}",
                f"- right_tail_issue_ids: {entry['right_tail_issue_ids']}",
            ]
        )
    else:
        lines.extend(
            [
                f"- source_latest_issue: {payload['source_latest_issue']}",
                f"- source_latest_draw_date: {payload['source_latest_draw_date']}",
                f"- prediction_issue_id: {payload['prediction_issue_id']}",
                "- prediction_scope: engineering signal pack; not final execution decision",
            ]
        )
    lines.extend(
        [
            "",
            "## Config",
            "",
        ]
    )
    for key, value in payload["config"].items():
        lines.append(f"- {key}: {value}")
    lines.extend(["", "## Mainline Summary", ""])
    summary = payload["mainline"]["summary"]
    for key, value in summary.items():
        lines.append(f"- {key}: {value}")
    lines.extend(["", "## Row Counts", ""])
    for key, value in payload["row_counts"].items():
        lines.append(f"- {key}: {value}")
    if payload["mode"] == "predict":
        lines.extend(["", "## Entry Candidates", ""])
        lines.append("| rank | candidate | front | back | score |")
        lines.append("|---:|---|---|---|---:|")
        for index, row in enumerate(payload["entry"]["entry_candidates"], start=1):
            lines.append(
                f"| {index} | {row['candidate_id']}#{row['variant_rank']} | "
                f"{row['ticket_front']} | {row['ticket_back']} | {row['selection_score_log']} |"
            )
    return "\n".join(lines) + "\n"


def write_outputs(payload: dict[str, Any]) -> dict[str, str]:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = OUTPUT_DIR / f"right_tail_mainline_v1_{payload['mode']}_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    rows = payload.pop("_rows")

    json_path = run_dir / "right_tail_mainline_v1.json"
    md_path = run_dir / "right_tail_mainline_v1.md"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(markdown_report(payload), encoding="utf-8")

    row_paths: dict[str, str] = {}
    for name, row_values in rows.items():
        path = run_dir / f"{name}.jsonl"
        write_jsonl(path, row_values)
        row_paths[name] = str(path)

    latest_json = OUTPUT_DIR / f"right_tail_mainline_v1_{payload['mode']}_latest.json"
    latest_md = OUTPUT_DIR / f"right_tail_mainline_v1_{payload['mode']}_latest.md"
    latest_json.write_text(json_path.read_text(encoding="utf-8"), encoding="utf-8")
    latest_md.write_text(md_path.read_text(encoding="utf-8"), encoding="utf-8")
    for name, row_values in rows.items():
        latest_row_path = OUTPUT_DIR / f"right_tail_mainline_v1_{payload['mode']}_{name}_latest.jsonl"
        write_jsonl(latest_row_path, row_values)

    payload["_rows"] = rows
    return {
        "run_dir": str(run_dir),
        "json": str(json_path),
        "md": str(md_path),
        "latest_json": str(latest_json),
        "latest_md": str(latest_md),
        **{f"{name}_rows": path for name, path in row_paths.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run RightTail Mainline v1 as a repeatable prediction/backtest pipeline.")
    parser.add_argument("--mode", choices=("backtest", "predict"), default="backtest")
    parser.add_argument("--source-file", default=None)
    parser.add_argument("--base-report", default=str(DEFAULT_BASE_REPORT))
    parser.add_argument("--phase", default="validation")
    parser.add_argument("--start", default="2026-01-01")
    parser.add_argument("--end", default="2026-12-31")
    parser.add_argument("--topk-levels", default=DEFAULT_TOPK_LEVELS)
    parser.add_argument("--prediction-topk", type=int, default=500)
    parser.add_argument("--prediction-output-limit", type=int, default=30)
    parser.add_argument("--rank-candidate-ids", default=DEFAULT_RANK_CANDIDATE_IDS)
    parser.add_argument("--skeleton-candidate-id", default="clean_release_adjusted")
    parser.add_argument("--support-window", type=int, default=5000)
    parser.add_argument("--skeleton-level", type=int, default=2000)
    parser.add_argument("--front4-score-mode", choices=("raw4_only", "direct_front4"), default="direct_front4")
    parser.add_argument("--blocker-policy", choices=("none", "latest_iterative"), default="latest_iterative")
    parser.add_argument("--blocker-rules", default=str(DEFAULT_BLOCKER_RULES))
    parser.add_argument("--back-weight", type=float, default=3.0)
    parser.add_argument("--score-device", choices=("cpu", "gpu"), default="cpu")
    parser.add_argument("--skeleton-output-limit", type=int, default=30)
    parser.add_argument("--ticket-output-limit", type=int, default=20)
    args = parser.parse_args()

    started = time.perf_counter()
    if args.mode == "backtest":
        payload = build_backtest_payload(args)
    else:
        payload = build_predict_payload(args)
    payload["runtime_sec"] = round_float(time.perf_counter() - started, 3)
    outputs = write_outputs(payload)
    print(
        json.dumps(
            {
                "mode": payload["mode"],
                "runtime_sec": payload["runtime_sec"],
                "latest_json": outputs["latest_json"],
                "latest_md": outputs["latest_md"],
                "summary": payload["mainline"]["summary"],
                "row_counts": payload["row_counts"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
