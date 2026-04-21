from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np


ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.run_candidate_pool_topk_ceiling_review import OUTPUT_DIR as TOPK_OUTPUT_DIR
from scripts.run_strategy_review import (
    DEFAULT_BASE_REPORT,
    STRATEGY_VARIANTS,
    aux_cache_digest,
    base_entity_flags,
    base_tail_flags,
    build_review_aux_cache,
    numbers_to_mask_batch,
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


OUTPUT_DIR = ROOT_DIR / "data" / "reports" / "right_tail_samples"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False, sort_keys=True) for row in rows) + ("\n" if rows else ""),
        encoding="utf-8",
    )


def round_float(value: Any, digits: int = 6) -> float | None:
    if value is None:
        return None
    value = float(value)
    if not np.isfinite(value):
        return None
    return round(value, digits)


def list_diff(left: list[int], right: list[int]) -> list[int]:
    return sorted(set(int(value) for value in left) - set(int(value) for value in right))


def front_tail_digits(numbers: list[int]) -> list[int]:
    return sorted({int(value) % 10 for value in numbers})


def max_run_len(numbers: list[int]) -> int:
    values = sorted(set(int(value) for value in numbers))
    if not values:
        return 0
    best = 1
    current = 1
    for prev, value in zip(values, values[1:]):
        if value == prev + 1:
            current += 1
        else:
            best = max(best, current)
            current = 1
    return max(best, current)


def continuous_group_count(numbers: list[int]) -> int:
    values = sorted(set(int(value) for value in numbers))
    if not values:
        return 0
    groups = 1
    for prev, value in zip(values, values[1:]):
        if value != prev + 1:
            groups += 1
    return groups


def mask_overlap_count(mask_a: Any, mask_b: Any) -> int:
    return int(int(mask_a) & int(mask_b)).bit_count()


def mask_for_numbers(numbers: list[int]) -> int:
    mask = 0
    for number in numbers:
        mask |= 1 << (int(number) - 1)
    return mask


def build_runtime(args: argparse.Namespace) -> dict[str, Any]:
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
    entity_selector_path = cache_root / "static_selector_entity_v1.npz"
    entity_selector = build_entity_selector(entity_selector_path)
    entity_cache_path = cache_root / (
        f"{args.phase}_entity_"
        + entity_cache_digest(
            source_hash,
            str(draws[-1].issue_id),
            str(args.start),
            str(args.end),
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
        period_start=iso_date(str(args.start)),
        period_end=iso_date(str(args.end)),
        cache_path=entity_cache_path,
    )
    aux_cache_path = cache_root / (
        f"{args.phase}_aux_"
        + aux_cache_digest(
            source_hash=source_hash,
            latest_issue=str(draws[-1].issue_id),
            period_start=str(args.start),
            period_end=str(args.end),
            base_windows=base_windows,
        )
        + ".npz"
    )
    aux_cache = build_review_aux_cache(
        draws=draws,
        draw_dates=draw_dates,
        base_windows=base_windows,
        period_start=iso_date(str(args.start)),
        period_end=iso_date(str(args.end)),
        cache_path=aux_cache_path,
    )

    front_masks = numbers_to_mask_batch(entity_selector["fronts"]).astype(np.uint64)
    pair_masks = numbers_to_mask_batch(PAIR_ARRAY).astype(np.uint64)
    front_index_by_ticket = {
        tuple(int(value) for value in front.tolist()): int(index)
        for index, front in enumerate(entity_selector["fronts"])
    }
    pair_index_by_ticket = {
        tuple(int(value) for value in pair.tolist()): int(index)
        for index, pair in enumerate(PAIR_ARRAY)
    }
    issue_index_by_id = {
        str(issue_id): int(index)
        for index, issue_id in enumerate(entity_cache["issue_ids"].tolist())
    }

    return {
        "source_file": source_file,
        "source_hash": source_hash,
        "base_report": base_selection["report_path"],
        "base_window_keys": base_windows,
        "base_tail_feature_keys": base_tail_feature_keys,
        "base_entity_feature_keys": base_entity_feature_keys,
        "entity_selector": entity_selector,
        "entity_cache": entity_cache,
        "aux_cache": aux_cache,
        "front_masks": front_masks,
        "pair_masks": pair_masks,
        "front_index_by_ticket": front_index_by_ticket,
        "pair_index_by_ticket": pair_index_by_ticket,
        "issue_index_by_id": issue_index_by_id,
        "tail_flags": base_tail_flags(base_tail_feature_keys),
        "entity_flags": base_entity_flags(base_entity_feature_keys),
    }


def score_components(
    *,
    row_index: int,
    variant: dict[str, Any],
    front_index: int,
    pair_index: int,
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
    front = [int(value) for value in fronts[int(front_index)].tolist()]
    pair = [int(value) for value in PAIR_ARRAY[int(pair_index)].tolist()]
    number_scores = np.maximum(entity_cache["front_raw"][row_index], EPS)
    raw_number_logs = {
        str(number): round_float(np.log(float(number_scores[number - 1])))
        for number in front
    }
    front_raw_log = float(sum(np.log(float(number_scores[number - 1])) for number in front))

    tail_front_len_bonus = 0.0
    tail_front_mask_bonus = 0.0
    entity_front_len_bonus = 0.0
    entity_front_pattern_bonus = 0.0
    entity_front_group_bonus = 0.0
    if bool(variant["tail"]):
        if tail_flags["front_tail_len"]:
            tail_front_len_bonus = float(
                entity_cache["base_tail_front_len_bonus"][row_index][
                    int(entity_selector["front_tail_len_by_front"][front_index])
                ]
            )
        if tail_flags["front_tail_mask"]:
            tail_front_mask_bonus = float(
                entity_cache["base_tail_front_mask_bonus"][row_index][
                    int(entity_selector["tail_masks"][front_index])
                ]
            )
    if bool(variant["entity"]):
        if entity_flags["front_entity_run_len"]:
            entity_front_len_bonus = float(
                entity_cache["front_entity_len_bonus"][row_index][
                    int(entity_selector["front_entity_len"][front_index])
                ]
            )
        if entity_flags["front_entity_run_pattern"]:
            entity_front_pattern_bonus = float(
                entity_cache["front_entity_pattern_bonus"][row_index][
                    int(entity_selector["front_entity_pattern_id"][front_index])
                ]
            )
        if entity_flags["front_entity_group_count"]:
            entity_front_group_bonus = float(
                entity_cache["front_entity_group_bonus"][row_index][
                    int(entity_selector["front_entity_group_count"][front_index])
                ]
            )

    clean_front_bonus = 0.0
    clean_front_counts: dict[str, int] = {}
    front_mask = front_masks[int(front_index)]
    for key in variant["clean_front"]:
        mask = aux_cache[f"front_{key}_mask"][row_index]
        clean_count = 5 - mask_overlap_count(front_mask, mask)
        clean_front_counts[str(key)] = int(clean_count)
        clean_front_bonus += float(aux_cache[f"front_clean_{key}_bonus"][row_index][clean_count])

    repeat_front_bonus = 0.0
    repeat_front_counts: dict[str, int] = {}
    for key in variant["repeat_front"]:
        mask = aux_cache[f"front_{key}_mask"][row_index]
        repeat_count = mask_overlap_count(front_mask, mask)
        repeat_front_counts[str(key)] = int(repeat_count)
        repeat_front_bonus += float(aux_cache[f"front_repeat_{key}_bonus"][row_index][repeat_count])

    pair_score = max(float(entity_cache["pair_raw"][row_index][int(pair_index)]), 0.0)
    pair_log_raw = float(np.log(pair_score)) if pair_score > 0.0 else float("-inf")
    pair_log_weighted = float(back_weight) * pair_log_raw if np.isfinite(pair_log_raw) else float("-inf")

    repeat_back_bonus = 0.0
    repeat_back_counts: dict[str, int] = {}
    pair_mask = pair_masks[int(pair_index)]
    for key in variant["repeat_back"]:
        mask = aux_cache[f"back_{key}_mask"][row_index]
        repeat_count = mask_overlap_count(pair_mask, mask)
        repeat_back_counts[str(key)] = int(repeat_count)
        repeat_back_bonus += float(aux_cache[f"back_repeat_{key}_bonus"][row_index][repeat_count])

    singleton_bonus = aux_cache["back_singleton_bonus"][row_index]
    back_singleton_bonus = 0.0
    if "mean" in variant["back_singleton"]:
        back_singleton_bonus += float((singleton_bonus[pair[0] - 1] + singleton_bonus[pair[1] - 1]) * 0.5)
    if "min" in variant["back_singleton"]:
        back_singleton_bonus += float(min(singleton_bonus[pair[0] - 1], singleton_bonus[pair[1] - 1]))
    if "max" in variant["back_singleton"]:
        back_singleton_bonus += float(max(singleton_bonus[pair[0] - 1], singleton_bonus[pair[1] - 1]))

    tail_combined_group_bonus = 0.0
    tail_bridge_bonus = 0.0
    entity_combined_len_bonus = 0.0
    entity_combined_group_bonus = 0.0
    entity_bridge_bonus = 0.0
    if bool(variant["tail"]):
        if tail_flags["combined_tail_group_count"]:
            tail_combined_group_bonus = float(
                entity_cache["base_tail_combined_group_bonus"][row_index][
                    int(entity_selector["tail_combined_group_table"][front_index, pair_index])
                ]
            )
        if tail_flags["cross_zone_bridge"]:
            tail_bridge_bonus = float(
                entity_cache["base_tail_bridge_bonus"][row_index][
                    int(entity_selector["tail_bridge_table"][front_index, pair_index])
                ]
            )
    if bool(variant["entity"]):
        if entity_flags["combined_entity_run_len"]:
            entity_combined_len_bonus = float(
                entity_cache["combined_entity_len_bonus"][row_index][
                    int(entity_selector["combined_entity_len_table"][front_index, pair_index])
                ]
            )
        if entity_flags["combined_entity_group_count"]:
            entity_combined_group_bonus = float(
                entity_cache["combined_entity_group_bonus"][row_index][
                    int(entity_selector["combined_entity_group_count_table"][front_index, pair_index])
                ]
            )
        if entity_flags["cross_zone_entity_bridge"]:
            entity_bridge_bonus = float(
                entity_cache["entity_bridge_bonus"][row_index][
                    int(entity_selector["combined_entity_bridge_table"][front_index, pair_index])
                ]
            )

    gate_failed = bool(variant["entity"]) and bool(entity_flags["gate_combined_entity_run"]) and not bool(
        entity_selector["combined_entity_has_run_table"][front_index, pair_index]
    )
    total = (
        front_raw_log
        + tail_front_len_bonus
        + tail_front_mask_bonus
        + entity_front_len_bonus
        + entity_front_pattern_bonus
        + entity_front_group_bonus
        + clean_front_bonus
        + repeat_front_bonus
        + pair_log_weighted
        + repeat_back_bonus
        + back_singleton_bonus
        + tail_combined_group_bonus
        + tail_bridge_bonus
        + entity_combined_len_bonus
        + entity_combined_group_bonus
        + entity_bridge_bonus
    )
    if gate_failed:
        total = float("-inf")

    component_values = {
        "front_raw_log": front_raw_log,
        "tail_front_len_bonus": tail_front_len_bonus,
        "tail_front_mask_bonus": tail_front_mask_bonus,
        "entity_front_len_bonus": entity_front_len_bonus,
        "entity_front_pattern_bonus": entity_front_pattern_bonus,
        "entity_front_group_bonus": entity_front_group_bonus,
        "clean_front_bonus": clean_front_bonus,
        "repeat_front_bonus": repeat_front_bonus,
        "pair_log_weighted": pair_log_weighted,
        "repeat_back_bonus": repeat_back_bonus,
        "back_singleton_bonus": back_singleton_bonus,
        "tail_combined_group_bonus": tail_combined_group_bonus,
        "tail_bridge_bonus": tail_bridge_bonus,
        "entity_combined_len_bonus": entity_combined_len_bonus,
        "entity_combined_group_bonus": entity_combined_group_bonus,
        "entity_bridge_bonus": entity_bridge_bonus,
    }
    return {
        "front": front,
        "back": pair,
        "total_score_log": round_float(total),
        "gate_failed": gate_failed,
        "raw_number_logs": raw_number_logs,
        "pair_score_raw": round_float(pair_score),
        "clean_front_counts": clean_front_counts,
        "repeat_front_counts": repeat_front_counts,
        "repeat_back_counts": repeat_back_counts,
        "components": {key: round_float(value) for key, value in component_values.items()},
        "structure": {
            "front_tail_digits": front_tail_digits(front),
            "front_tail_len": int(entity_selector["front_tail_len_by_front"][front_index]),
            "front_tail_mask": int(entity_selector["tail_masks"][front_index]),
            "combined_tail_group_count": int(entity_selector["tail_combined_group_table"][front_index, pair_index]),
            "tail_bridge": int(entity_selector["tail_bridge_table"][front_index, pair_index]),
            "front_entity_run_len": int(entity_selector["front_entity_len"][front_index]),
            "front_entity_group_count": int(entity_selector["front_entity_group_count"][front_index]),
            "front_entity_pattern_id": int(entity_selector["front_entity_pattern_id"][front_index]),
            "combined_entity_run_len": int(entity_selector["combined_entity_len_table"][front_index, pair_index]),
            "combined_entity_group_count": int(entity_selector["combined_entity_group_count_table"][front_index, pair_index]),
            "combined_entity_bridge": int(entity_selector["combined_entity_bridge_table"][front_index, pair_index]),
            "combined_entity_has_run": bool(entity_selector["combined_entity_has_run_table"][front_index, pair_index]),
            "simple_front_run_len": max_run_len(front),
            "simple_front_group_count": continuous_group_count(front),
        },
    }


def component_deltas(near: dict[str, Any], truth: dict[str, Any]) -> dict[str, float | None]:
    output: dict[str, float | None] = {}
    for key in near["components"]:
        left = near["components"].get(key)
        right = truth["components"].get(key)
        if left is None or right is None:
            output[key] = None
        else:
            output[key] = round(float(left) - float(right), 6)
    return output


def top_positive_deltas(deltas: dict[str, float | None], limit: int = 5) -> list[dict[str, Any]]:
    items = [(key, float(value)) for key, value in deltas.items() if value is not None and float(value) > 0.0]
    items.sort(key=lambda item: item[1], reverse=True)
    return [{"component": key, "near_minus_truth": round(value, 6)} for key, value in items[:limit]]


def front_swap_analysis(
    *,
    front_missing: list[int],
    front_extra: list[int],
    near_components: dict[str, Any],
    truth_components: dict[str, Any],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if len(front_missing) != len(front_extra):
        return rows
    near_logs = near_components.get("raw_number_logs", {})
    truth_logs = truth_components.get("raw_number_logs", {})
    for missing, extra in zip(front_missing, front_extra):
        extra_log = near_logs.get(str(extra))
        missing_log = truth_logs.get(str(missing))
        delta = None
        if extra_log is not None and missing_log is not None:
            delta = round(float(extra_log) - float(missing_log), 6)
        rows.append(
            {
                "truth_missing_number": int(missing),
                "near_extra_number": int(extra),
                "extra_raw_log": extra_log,
                "missing_raw_log": missing_log,
                "extra_minus_missing_raw_log": delta,
            }
        )
    return rows


def pair_score_analysis(near_components: dict[str, Any], truth_components: dict[str, Any]) -> dict[str, Any]:
    near_score = near_components.get("pair_score_raw")
    truth_score = truth_components.get("pair_score_raw")
    ratio = None
    if near_score is not None and truth_score is not None and float(truth_score) > 0.0:
        ratio = round(float(near_score) / float(truth_score), 6)
    return {
        "near_pair": near_components.get("back"),
        "truth_pair": truth_components.get("back"),
        "near_pair_score_raw": near_score,
        "truth_pair_score_raw": truth_score,
        "near_over_truth_pair_score_ratio": ratio,
    }


def explain_labels(
    *,
    near_row: dict[str, Any],
    same_truth_rank: dict[str, Any] | None,
    best_truth_rank: dict[str, Any] | None,
    deltas: dict[str, float | None],
    front_missing: list[int],
    back_missing: list[int],
) -> list[str]:
    labels: list[str] = []
    if int(near_row["front_hits"]) >= 4:
        labels.append("near_ticket_kept_four_front_numbers")
    if int(near_row["back_hits"]) == 0 and back_missing:
        labels.append("back_pair_missed_both")
    elif int(near_row["back_hits"]) == 1 and back_missing:
        labels.append("back_pair_missed_one")
    if front_missing:
        labels.append("front_one_or_more_truth_numbers_replaced")
    if same_truth_rank and same_truth_rank.get("truth_rank") is not None:
        rank = int(same_truth_rank["truth_rank"])
        if rank > 500000:
            labels.append("truth_ticket_outside_buyable_rank_same_line")
        if rank > 1000000:
            labels.append("truth_ticket_million_rank_same_line")
    if best_truth_rank and best_truth_rank.get("best_truth_rank") is not None:
        rank = int(best_truth_rank["best_truth_rank"])
        if rank > 500000:
            labels.append("truth_ticket_outside_buyable_rank_best_line")
    if any(key.endswith("bonus") and value is not None and value > 0.2 for key, value in deltas.items()):
        labels.append("structure_bonus_favored_near_ticket")
    if deltas.get("front_raw_log") is not None and float(deltas["front_raw_log"]) > 0.2:
        labels.append("front_raw_scores_favored_near_ticket")
    if deltas.get("pair_log_weighted") is not None and float(deltas["pair_log_weighted"]) > 0.2:
        labels.append("back_pair_score_favored_near_ticket")
    return labels


def choose_right_tail_rows(issue_rows: list[dict[str, Any]], issue_filter: set[str] | None) -> list[dict[str, Any]]:
    chosen: dict[str, dict[str, Any]] = {}
    for row in issue_rows:
        issue_id = str(row["issue_id"])
        if issue_filter is not None and issue_id not in issue_filter:
            continue
        candidates = [row.get("best_profit"), row.get("best_priority")]
        available = [item for item in candidates if isinstance(item, dict)]
        if not available:
            continue
        best = max(
            available,
            key=lambda item: (
                int(item.get("front_hits", 0)) >= 4,
                bool(item.get("is_high_grade", False)),
                float(item.get("priority_score", 0.0)),
                float(item.get("ticket_profit", -2.0)),
            ),
        )
        if int(best.get("front_hits", 0)) < 4 and not bool(best.get("is_high_grade", False)):
            continue
        chosen[issue_id] = {
            "issue_id": issue_id,
            "draw_date": row["draw_date"],
            "near_row": best,
            "first_hit_levels": row.get("first_hit_levels", {}),
            "unique_ticket_count": row.get("unique_ticket_count"),
            "buy_all_profit": row.get("buy_all_profit"),
        }
    return [chosen[key] for key in sorted(chosen)]


def build_diagnostics(args: argparse.Namespace) -> dict[str, Any]:
    runtime = build_runtime(args)
    entity_selector = runtime["entity_selector"]
    entity_cache = runtime["entity_cache"]
    aux_cache = runtime["aux_cache"]
    front_masks = runtime["front_masks"]
    pair_masks = runtime["pair_masks"]
    variant_by_id = {str(item["candidate_id"]): item for item in STRATEGY_VARIANTS}

    issue_rows = read_jsonl(Path(args.issue_rows))
    rank_rows = read_jsonl(Path(args.rank_rows))
    best_rank_rows = read_jsonl(Path(args.best_rank_rows))
    rank_by_issue_candidate = {
        (str(row["issue_id"]), str(row["candidate_id"])): row
        for row in rank_rows
    }
    best_rank_by_issue = {str(row["issue_id"]): row for row in best_rank_rows}

    issue_filter = None
    if args.issues:
        issue_filter = {item.strip() for item in str(args.issues).split(",") if item.strip()}
    selected_rows = choose_right_tail_rows(issue_rows, issue_filter)

    diagnostics: list[dict[str, Any]] = []
    missing_front_counter: Counter[int] = Counter()
    extra_front_counter: Counter[int] = Counter()
    missing_back_counter: Counter[int] = Counter()
    extra_back_counter: Counter[int] = Counter()
    component_delta_sums: defaultdict[str, float] = defaultdict(float)
    component_delta_counts: Counter[str] = Counter()

    for selected in selected_rows:
        near_row = selected["near_row"]
        issue_id = str(selected["issue_id"])
        row_index = runtime["issue_index_by_id"][issue_id]
        candidate_id = str(near_row["candidate_id"])
        variant = variant_by_id[candidate_id]
        near_front_index = int(near_row["front_index"])
        near_pair_index = int(near_row["pair_index"])
        truth_front = [int(value) for value in near_row["truth_front"]]
        truth_back = [int(value) for value in near_row["truth_back"]]
        truth_front_index = runtime["front_index_by_ticket"].get(tuple(truth_front))
        truth_pair_index = runtime["pair_index_by_ticket"].get(tuple(truth_back))
        if truth_front_index is None or truth_pair_index is None:
            continue

        near_components = score_components(
            row_index=row_index,
            variant=variant,
            front_index=near_front_index,
            pair_index=near_pair_index,
            entity_cache=entity_cache,
            entity_selector=entity_selector,
            aux_cache=aux_cache,
            front_masks=front_masks,
            pair_masks=pair_masks,
            tail_flags=runtime["tail_flags"],
            entity_flags=runtime["entity_flags"],
            back_weight=float(args.back_weight),
        )
        truth_components = score_components(
            row_index=row_index,
            variant=variant,
            front_index=int(truth_front_index),
            pair_index=int(truth_pair_index),
            entity_cache=entity_cache,
            entity_selector=entity_selector,
            aux_cache=aux_cache,
            front_masks=front_masks,
            pair_masks=pair_masks,
            tail_flags=runtime["tail_flags"],
            entity_flags=runtime["entity_flags"],
            back_weight=float(args.back_weight),
        )
        deltas = component_deltas(near_components, truth_components)
        for key, value in deltas.items():
            if value is not None:
                component_delta_sums[key] += float(value)
                component_delta_counts[key] += 1

        front_missing = list_diff(truth_front, near_row["ticket_front"])
        front_extra = list_diff(near_row["ticket_front"], truth_front)
        back_missing = list_diff(truth_back, near_row["ticket_back"])
        back_extra = list_diff(near_row["ticket_back"], truth_back)
        missing_front_counter.update(front_missing)
        extra_front_counter.update(front_extra)
        missing_back_counter.update(back_missing)
        extra_back_counter.update(back_extra)

        same_truth_rank = rank_by_issue_candidate.get((issue_id, candidate_id))
        best_truth_rank = best_rank_by_issue.get(issue_id)
        near_score = near_components["total_score_log"]
        truth_score = truth_components["total_score_log"]
        score_gap = None
        if near_score is not None and truth_score is not None:
            score_gap = round(float(near_score) - float(truth_score), 6)
        same_truth_rank_value = same_truth_rank.get("truth_rank") if same_truth_rank else None
        rank_gap_same_line = None
        if same_truth_rank_value is not None:
            rank_gap_same_line = int(same_truth_rank_value) - int(near_row["variant_rank"])

        diagnostics.append(
            {
                "issue_id": issue_id,
                "draw_date": selected["draw_date"],
                "candidate_id": candidate_id,
                "ticket_front": near_row["ticket_front"],
                "ticket_back": near_row["ticket_back"],
                "truth_front": truth_front,
                "truth_back": truth_back,
                "front_hits": int(near_row["front_hits"]),
                "back_hits": int(near_row["back_hits"]),
                "hit_pattern": f"{int(near_row['front_hits'])}+{int(near_row['back_hits'])}",
                "prize_level": int(near_row["prize_level"]),
                "ticket_profit": near_row["ticket_profit"],
                "near_variant_rank": int(near_row["variant_rank"]),
                "same_line_truth_rank": same_truth_rank_value,
                "same_line_truth_rank_percentile": same_truth_rank.get("truth_rank_percentile") if same_truth_rank else None,
                "best_truth_rank_candidate_id": best_truth_rank.get("best_candidate_id") if best_truth_rank else None,
                "best_truth_rank": best_truth_rank.get("best_truth_rank") if best_truth_rank else None,
                "best_truth_rank_percentile": best_truth_rank.get("best_truth_rank_percentile") if best_truth_rank else None,
                "rank_gap_same_line": rank_gap_same_line,
                "front_missing_from_near": front_missing,
                "front_extra_in_near": front_extra,
                "back_missing_from_near": back_missing,
                "back_extra_in_near": back_extra,
                "near_score_log": near_score,
                "truth_score_log_same_line": truth_score,
                "score_gap_near_minus_truth_same_line": score_gap,
                "near_components": near_components,
                "truth_components_same_line": truth_components,
                "component_delta_near_minus_truth": deltas,
                "front_swap_analysis": front_swap_analysis(
                    front_missing=front_missing,
                    front_extra=front_extra,
                    near_components=near_components,
                    truth_components=truth_components,
                ),
                "pair_score_analysis": pair_score_analysis(near_components, truth_components),
                "top_near_advantage_components": top_positive_deltas(deltas),
                "labels": explain_labels(
                    near_row=near_row,
                    same_truth_rank=same_truth_rank,
                    best_truth_rank=best_truth_rank,
                    deltas=deltas,
                    front_missing=front_missing,
                    back_missing=back_missing,
                ),
                "first_hit_levels": selected.get("first_hit_levels", {}),
                "unique_ticket_count_at_max_level": selected.get("unique_ticket_count"),
                "buy_all_profit_at_max_level": selected.get("buy_all_profit"),
            }
        )

    component_delta_avg = {
        key: round(component_delta_sums[key] / float(component_delta_counts[key]), 6)
        for key in sorted(component_delta_sums)
        if component_delta_counts[key] > 0
    }

    return {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "source_file": str(runtime["source_file"]),
        "source_hash": runtime["source_hash"],
        "base_report": str(runtime["base_report"]),
        "base_window_keys": runtime["base_window_keys"],
        "base_tail_feature_keys": runtime["base_tail_feature_keys"],
        "base_entity_feature_keys": runtime["base_entity_feature_keys"],
        "period": {
            "phase": str(args.phase),
            "start": str(args.start),
            "end": str(args.end),
        },
        "selection_rule": "current candidate-pool max-level rows where best topK ticket has front_hits>=4 or high_grade=true",
        "issue_count": len(diagnostics),
        "hit_pattern_counts": dict(Counter(row["hit_pattern"] for row in diagnostics)),
        "candidate_counts": dict(Counter(row["candidate_id"] for row in diagnostics)),
        "missing_front_counts": dict(sorted(missing_front_counter.items())),
        "extra_front_counts": dict(sorted(extra_front_counter.items())),
        "missing_back_counts": dict(sorted(missing_back_counter.items())),
        "extra_back_counts": dict(sorted(extra_back_counter.items())),
        "avg_component_delta_near_minus_truth": component_delta_avg,
        "rows": diagnostics,
    }


def markdown_report(payload: dict[str, Any]) -> str:
    lines = [
        "# Right-Tail Gap Diagnostics",
        "",
        f"- created_at: {payload['created_at']}",
        f"- period: {payload['period']['phase']} {payload['period']['start']} ~ {payload['period']['end']}",
        f"- issue_count: {payload['issue_count']}",
        f"- selection_rule: {payload['selection_rule']}",
        f"- hit_pattern_counts: {payload['hit_pattern_counts']}",
        f"- candidate_counts: {payload['candidate_counts']}",
        "",
        "## Difference Counters",
        "",
        f"- missing_front_counts: {payload['missing_front_counts']}",
        f"- extra_front_counts: {payload['extra_front_counts']}",
        f"- missing_back_counts: {payload['missing_back_counts']}",
        f"- extra_back_counts: {payload['extra_back_counts']}",
        "",
        "## Average Score Delta: Near Ticket Minus Truth Ticket",
        "",
        "| component | avg_delta |",
        "|---|---:|",
    ]
    for key, value in sorted(payload["avg_component_delta_near_minus_truth"].items(), key=lambda item: item[1], reverse=True):
        lines.append(f"| {key} | {value} |")
    lines.extend(
        [
            "",
            "## Issue Detail",
            "",
            "| issue | hit | line | near_rank | truth_rank_same_line | best_truth_rank | gap | front_missing | front_extra | back_missing | back_extra | top_near_advantage |",
            "|---|---:|---|---:|---:|---:|---:|---|---|---|---|---|",
        ]
    )
    for row in payload["rows"]:
        top_adv = ", ".join(
            f"{item['component']}={item['near_minus_truth']}" for item in row["top_near_advantage_components"][:3]
        )
        lines.append(
            f"| {row['issue_id']} | {row['hit_pattern']} | {row['candidate_id']} | "
            f"{row['near_variant_rank']} | {row['same_line_truth_rank']} | {row['best_truth_rank']} | "
            f"{row['score_gap_near_minus_truth_same_line']} | {row['front_missing_from_near']} | "
            f"{row['front_extra_in_near']} | {row['back_missing_from_near']} | {row['back_extra_in_near']} | {top_adv} |"
        )
    lines.extend(
        [
            "",
            "## Swap And Pair Detail",
            "",
            "| issue | front_swap_raw_delta | near_pair_score | truth_pair_score | pair_score_ratio |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for row in payload["rows"]:
        swap_delta = None
        if row["front_swap_analysis"]:
            swap_delta = row["front_swap_analysis"][0]["extra_minus_missing_raw_log"]
        pair_analysis = row["pair_score_analysis"]
        lines.append(
            f"| {row['issue_id']} | {swap_delta} | {pair_analysis['near_pair_score_raw']} | "
            f"{pair_analysis['truth_pair_score_raw']} | {pair_analysis['near_over_truth_pair_score_ratio']} |"
        )
    lines.extend(
        [
            "",
            "## Reading",
            "",
            "- near_rank is where the near-hit ticket appeared inside its own strategy line.",
            "- truth_rank_same_line is where the exact 5+2 ticket ranked under that same line.",
            "- best_truth_rank is the best exact 5+2 rank among all current strategy lines.",
            "- positive component delta means the scoring formula preferred the near-hit ticket over the exact truth ticket.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Diagnose why right-tail near-hit tickets beat exact truth tickets.")
    parser.add_argument("--source-file", default=None)
    parser.add_argument("--base-report", default=str(DEFAULT_BASE_REPORT))
    parser.add_argument("--phase", default="validation")
    parser.add_argument("--start", default="2026-01-01")
    parser.add_argument("--end", default="2026-12-31")
    parser.add_argument("--back-weight", type=float, default=3.0)
    parser.add_argument("--issues", default="")
    parser.add_argument("--issue-rows", default=str(TOPK_OUTPUT_DIR / "candidate_pool_topk_issue_rows_latest.jsonl"))
    parser.add_argument("--rank-rows", default=str(TOPK_OUTPUT_DIR / "candidate_pool_truth_rank_rows_latest.jsonl"))
    parser.add_argument("--best-rank-rows", default=str(TOPK_OUTPUT_DIR / "candidate_pool_truth_best_rank_rows_latest.jsonl"))
    args = parser.parse_args()

    payload = build_diagnostics(args)
    run_dir = OUTPUT_DIR / ("right_tail_gap_diagnostics_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
    run_dir.mkdir(parents=True, exist_ok=True)
    json_path = run_dir / "right_tail_gap_diagnostics.json"
    md_path = run_dir / "right_tail_gap_diagnostics.md"
    rows_path = run_dir / "right_tail_gap_diagnostics.jsonl"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(markdown_report(payload), encoding="utf-8")
    write_jsonl(rows_path, payload["rows"])

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    latest_json = OUTPUT_DIR / "right_tail_gap_diagnostics_latest.json"
    latest_md = OUTPUT_DIR / "right_tail_gap_diagnostics_latest.md"
    latest_rows = OUTPUT_DIR / "right_tail_gap_diagnostics_latest.jsonl"
    latest_json.write_text(json_path.read_text(encoding="utf-8"), encoding="utf-8")
    latest_md.write_text(md_path.read_text(encoding="utf-8"), encoding="utf-8")
    latest_rows.write_text(rows_path.read_text(encoding="utf-8"), encoding="utf-8")

    print(
        json.dumps(
            {
                "latest_json": str(latest_json),
                "latest_md": str(latest_md),
                "latest_rows": str(latest_rows),
                "issue_count": payload["issue_count"],
                "hit_pattern_counts": payload["hit_pattern_counts"],
                "candidate_counts": payload["candidate_counts"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
