from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np


ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.run_candidate_pool_topk_ceiling_review import (  # noqa: E402
    evaluate_top_selection,
    parse_topk_levels,
    top_flat_indices,
    variant_total_scores,
)
from scripts.run_right_tail_gap_diagnostics import build_runtime, write_jsonl  # noqa: E402
from scripts.run_right_tail_mainline_v1 import (  # noqa: E402
    DEFAULT_RANK_CANDIDATE_IDS,
    build_gpu_context,
    candidate_ids_from_arg,
    top_flat_indices_gpu,
    variant_total_scores_gpu,
)
from scripts.run_strategy_review import DEFAULT_BASE_REPORT, STRATEGY_VARIANTS  # noqa: E402
from scripts.run_window_combo_feature_top3_exact import PAIR_ARRAY  # noqa: E402


OUTPUT_DIR = ROOT_DIR / "data" / "reports" / "right_tail_predraw_entry_audit"
DEFAULT_SOURCE_FILE = ROOT_DIR / "data" / "raw" / "dlt_clean_20260420_26041_merged.json"


def round_float(value: Any, digits: int = 6) -> float | None:
    if value is None:
        return None
    value = float(value)
    if not math.isfinite(value):
        return None
    return round(value, digits)


def max_run_len(numbers: list[int] | tuple[int, ...]) -> int:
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


def group_count(numbers: list[int] | tuple[int, ...]) -> int:
    values = sorted(set(int(value) for value in numbers))
    if not values:
        return 0
    groups = 1
    for prev, value in zip(values, values[1:]):
        if value != prev + 1:
            groups += 1
    return groups


def entropy_from_counter(counter: Counter[int | str]) -> float:
    total = sum(int(value) for value in counter.values())
    if total <= 0:
        return 0.0
    entropy = 0.0
    for count in counter.values():
        p = float(count) / float(total)
        entropy -= p * math.log(p, 2)
    return round(entropy, 6)


def hit_pattern(row: dict[str, Any]) -> str:
    return f"{int(row.get('front_hits', 0))}+{int(row.get('back_hits', 0))}"


def ticket_shape(front: list[int], back: list[int]) -> dict[str, float]:
    front_values = [int(value) for value in front]
    back_values = [int(value) for value in back]
    tail_digits = {value % 10 for value in front_values}
    return {
        "front_sum": float(sum(front_values)),
        "front_span": float(max(front_values) - min(front_values)),
        "front_odd_count": float(sum(1 for value in front_values if value % 2 == 1)),
        "front_high_count": float(sum(1 for value in front_values if value >= 25)),
        "front_low_count": float(sum(1 for value in front_values if value <= 12)),
        "front_tail_digit_count": float(len(tail_digits)),
        "front_run_len": float(max_run_len(front_values)),
        "front_group_count": float(group_count(front_values)),
        "back_sum": float(sum(back_values)),
        "back_span": float(max(back_values) - min(back_values)),
        "back_adjacent": float(1 if abs(back_values[1] - back_values[0]) == 1 else 0),
    }


def add_stat_features(features: dict[str, Any], prefix: str, values: list[float]) -> None:
    if not values:
        features[f"{prefix}_avg"] = 0.0
        features[f"{prefix}_min"] = 0.0
        features[f"{prefix}_max"] = 0.0
        features[f"{prefix}_std"] = 0.0
        return
    arr = np.array(values, dtype=np.float64)
    features[f"{prefix}_avg"] = round_float(float(arr.mean()))
    features[f"{prefix}_min"] = round_float(float(arr.min()))
    features[f"{prefix}_max"] = round_float(float(arr.max()))
    features[f"{prefix}_std"] = round_float(float(arr.std()))


def level_rows(topk_rows: list[dict[str, Any]], level: int) -> list[dict[str, Any]]:
    return [row for row in topk_rows if int(row["variant_rank"]) <= int(level)]


def aggregate_predraw_features(rows: list[dict[str, Any]], topk_levels: list[int]) -> dict[str, Any]:
    features: dict[str, Any] = {}
    for level in topk_levels:
        prefix = f"k{int(level)}"
        subset = level_rows(rows, int(level))
        unique_by_ticket: dict[str, dict[str, Any]] = {}
        for row in subset:
            unique_by_ticket.setdefault(str(row["ticket_key"]), row)
        unique_rows = list(unique_by_ticket.values())
        front_counter: Counter[int] = Counter()
        back_counter: Counter[int] = Counter()
        tail_counter: Counter[int] = Counter()
        front_key_counter: Counter[str] = Counter()
        pair_key_counter: Counter[str] = Counter()
        candidate_counter: Counter[str] = Counter()
        shape_values: defaultdict[str, list[float]] = defaultdict(list)
        scores = [float(row["selection_score_log"]) for row in subset]
        top1_rows = [row for row in subset if int(row["variant_rank"]) == 1]
        top1_scores = [float(row["selection_score_log"]) for row in top1_rows]

        for row in unique_rows:
            front = [int(value) for value in row["ticket_front"]]
            back = [int(value) for value in row["ticket_back"]]
            front_key_counter.update([",".join(str(value) for value in front)])
            pair_key_counter.update([",".join(str(value) for value in back)])
            candidate_counter.update([str(row["candidate_id"])])
            front_counter.update(front)
            back_counter.update(back)
            tail_counter.update([value % 10 for value in front])
            for key, value in ticket_shape(front, back).items():
                shape_values[key].append(float(value))

        raw_count = len(subset)
        unique_count = len(unique_rows)
        features[f"{prefix}_raw_row_count"] = raw_count
        features[f"{prefix}_unique_ticket_count"] = unique_count
        features[f"{prefix}_duplicate_count"] = raw_count - unique_count
        features[f"{prefix}_duplicate_rate"] = round_float((raw_count - unique_count) / raw_count if raw_count else 0.0)
        features[f"{prefix}_front_unique_count"] = len(front_key_counter)
        features[f"{prefix}_pair_unique_count"] = len(pair_key_counter)
        features[f"{prefix}_candidate_unique_count"] = len(candidate_counter)
        features[f"{prefix}_front_union_count"] = len(front_counter)
        features[f"{prefix}_back_union_count"] = len(back_counter)
        features[f"{prefix}_tail_digit_union_count"] = len(tail_counter)
        features[f"{prefix}_front_number_max_freq"] = max(front_counter.values()) if front_counter else 0
        features[f"{prefix}_back_number_max_freq"] = max(back_counter.values()) if back_counter else 0
        features[f"{prefix}_tail_digit_max_freq"] = max(tail_counter.values()) if tail_counter else 0
        features[f"{prefix}_front_number_max_share"] = round_float(max(front_counter.values()) / max(1, 5 * unique_count) if front_counter else 0.0)
        features[f"{prefix}_back_number_max_share"] = round_float(max(back_counter.values()) / max(1, 2 * unique_count) if back_counter else 0.0)
        features[f"{prefix}_tail_digit_max_share"] = round_float(max(tail_counter.values()) / max(1, 5 * unique_count) if tail_counter else 0.0)
        features[f"{prefix}_front_entropy"] = entropy_from_counter(front_counter)
        features[f"{prefix}_back_entropy"] = entropy_from_counter(back_counter)
        features[f"{prefix}_tail_digit_entropy"] = entropy_from_counter(tail_counter)
        features[f"{prefix}_same_front_max_count"] = max(front_key_counter.values()) if front_key_counter else 0
        features[f"{prefix}_same_pair_max_count"] = max(pair_key_counter.values()) if pair_key_counter else 0
        features[f"{prefix}_same_front_max_share"] = round_float(max(front_key_counter.values()) / unique_count if unique_count and front_key_counter else 0.0)
        features[f"{prefix}_same_pair_max_share"] = round_float(max(pair_key_counter.values()) / unique_count if unique_count and pair_key_counter else 0.0)
        features[f"{prefix}_top1_raw_count"] = len(top1_rows)
        features[f"{prefix}_top1_unique_ticket_count"] = len({str(row["ticket_key"]) for row in top1_rows})
        features[f"{prefix}_top1_unique_front_count"] = len({",".join(str(value) for value in row["ticket_front"]) for row in top1_rows})
        features[f"{prefix}_top1_unique_pair_count"] = len({",".join(str(value) for value in row["ticket_back"]) for row in top1_rows})
        add_stat_features(features, f"{prefix}_score", scores)
        add_stat_features(features, f"{prefix}_top1_score", top1_scores)
        features[f"{prefix}_score_spread"] = round_float(max(scores) - min(scores) if scores else 0.0)
        features[f"{prefix}_top1_score_spread"] = round_float(max(top1_scores) - min(top1_scores) if top1_scores else 0.0)
        for shape_key, values in sorted(shape_values.items()):
            add_stat_features(features, f"{prefix}_{shape_key}", values)
    return features


def aggregate_labels(rows: list[dict[str, Any]], topk_levels: list[int]) -> dict[str, Any]:
    labels: dict[str, Any] = {}
    for level in topk_levels:
        prefix = f"k{int(level)}"
        subset = level_rows(rows, int(level))
        unique_by_ticket: dict[str, dict[str, Any]] = {}
        for row in subset:
            unique_by_ticket.setdefault(str(row["ticket_key"]), row)
        unique_rows = list(unique_by_ticket.values())
        best = max(
            unique_rows,
            key=lambda row: (
                int(row["front_hits"]),
                int(row["back_hits"]),
                float(row["priority_score"]),
                float(row["ticket_profit"]),
            ),
        ) if unique_rows else None
        labels[f"label_right_tail_{prefix}"] = bool(any(int(row["front_hits"]) >= 4 or bool(row["is_high_grade"]) for row in unique_rows))
        labels[f"label_front4_{prefix}"] = bool(any(int(row["front_hits"]) >= 4 for row in unique_rows))
        labels[f"label_high_grade_{prefix}"] = bool(any(bool(row["is_high_grade"]) for row in unique_rows))
        labels[f"label_close_{prefix}"] = bool(any(bool(row["is_close"]) for row in unique_rows))
        labels[f"label_front3_{prefix}"] = bool(any(int(row["front_hits"]) >= 3 for row in unique_rows))
        labels[f"best_front_hits_{prefix}"] = int(best["front_hits"]) if best else 0
        labels[f"best_back_hits_{prefix}"] = int(best["back_hits"]) if best else 0
        labels[f"best_hit_pattern_{prefix}"] = hit_pattern(best) if best else "0+0"
        labels[f"best_candidate_id_{prefix}"] = str(best["candidate_id"]) if best else ""
        labels[f"best_variant_rank_{prefix}"] = int(best["variant_rank"]) if best else None
    return labels


def build_issue_rows(
    *,
    runtime: dict[str, Any],
    candidate_ids: list[str],
    topk_levels: list[int],
    back_weight: float,
    score_device: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    max_topk = max(topk_levels)
    variant_by_id = {str(item["candidate_id"]): item for item in STRATEGY_VARIANTS}
    fronts = runtime["entity_selector"]["fronts"]
    issue_ids = [str(value) for value in runtime["entity_cache"]["issue_ids"].tolist()]
    draw_dates = [str(value) for value in runtime["entity_cache"]["draw_date_strs"].tolist()]
    pair_count = len(PAIR_ARRAY)
    gpu_context = build_gpu_context(runtime) if str(score_device) == "gpu" else None
    issue_rows: list[dict[str, Any]] = []
    candidate_hit_counter: Counter[str] = Counter()
    started = time.perf_counter()
    for row_index, issue_id in enumerate(issue_ids):
        truth_front = tuple(int(value) for value in runtime["entity_cache"]["truth_fronts"][row_index].tolist())
        truth_back = tuple(int(value) for value in runtime["entity_cache"]["truth_backs"][row_index].tolist())
        topk_rows: list[dict[str, Any]] = []
        for candidate_id in candidate_ids:
            variant = variant_by_id[candidate_id]
            if str(score_device) == "gpu":
                scores = variant_total_scores_gpu(
                    row_index=row_index,
                    variant=variant,
                    runtime=runtime,
                    gpu_context=gpu_context,
                    back_weight=float(back_weight),
                )
                flat_indices, selected_scores = top_flat_indices_gpu(scores, int(max_topk))
                del scores
            else:
                scores = variant_total_scores(
                    row_index=row_index,
                    variant=variant,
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
                flat_indices = top_flat_indices(scores, int(max_topk))
                selected_scores = flat_scores[flat_indices].astype(np.float32, copy=False)
            for rank, (flat_index, selected_score) in enumerate(zip(flat_indices.tolist(), selected_scores.tolist()), start=1):
                front_index = int(flat_index // pair_count)
                pair_index = int(flat_index % pair_count)
                topk_rows.append(
                    evaluate_top_selection(
                        phase=str(runtime.get("phase", "full_history")),
                        issue_id=issue_id,
                        draw_date=draw_dates[row_index],
                        candidate_id=candidate_id,
                        variant_rank=int(rank),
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
        labels = aggregate_labels(topk_rows, topk_levels)
        features = aggregate_predraw_features(topk_rows, topk_levels)
        label_level_prefix = f"k{max_topk}"
        if bool(labels[f"label_right_tail_{label_level_prefix}"]):
            candidate_hit_counter.update([str(labels[f"best_candidate_id_{label_level_prefix}"])])
        issue_rows.append(
            {
                "issue_id": issue_id,
                "draw_date": draw_dates[row_index],
                "year": int(str(draw_dates[row_index])[:4]),
                **labels,
                **features,
            }
        )
        if row_index and row_index % 100 == 0:
            elapsed = time.perf_counter() - started
            print(f"processed_issues={row_index}/{len(issue_ids)} elapsed_sec={elapsed:.1f}", flush=True)
    meta = {
        "issue_count": len(issue_rows),
        "candidate_hit_counts": dict(candidate_hit_counter),
    }
    return issue_rows, meta


def numeric_feature_keys(issue_rows: list[dict[str, Any]]) -> list[str]:
    blocked_prefixes = (
        "label_",
        "best_",
    )
    blocked_keys = {"issue_id", "draw_date", "year"}
    keys: list[str] = []
    if not issue_rows:
        return keys
    for key, value in issue_rows[0].items():
        if key in blocked_keys or key.startswith(blocked_prefixes):
            continue
        if isinstance(value, bool):
            keys.append(key)
        elif isinstance(value, (int, float)) and value is not None:
            keys.append(key)
    return sorted(keys)


def make_mask(values: np.ndarray, op: str, threshold: float) -> np.ndarray:
    if op == "ge":
        return values >= float(threshold)
    if op == "le":
        return values <= float(threshold)
    raise ValueError(f"unknown op: {op}")


def calc_metrics(mask: np.ndarray, labels: np.ndarray) -> dict[str, Any]:
    pred_count = int(mask.sum())
    positive_count = int(labels.sum())
    tp = int(np.logical_and(mask, labels).sum())
    fp = int(pred_count - tp)
    fn = int(positive_count - tp)
    tn = int(labels.shape[0] - tp - fp - fn)
    precision = float(tp) / float(pred_count) if pred_count else 0.0
    recall = float(tp) / float(positive_count) if positive_count else 0.0
    f1 = 2.0 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
    prevalence = float(positive_count) / float(labels.shape[0]) if labels.shape[0] else 0.0
    lift = precision / prevalence if prevalence > 0 else 0.0
    return {
        "sample_count": int(labels.shape[0]),
        "positive_count": positive_count,
        "predicted_count": pred_count,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": round_float(precision),
        "recall": round_float(recall),
        "f1": round_float(f1),
        "prevalence": round_float(prevalence),
        "lift": round_float(lift),
    }


def rule_sort_key(rule: dict[str, Any]) -> tuple[float, float, float, int, int]:
    return (
        float(rule["f1"] or 0.0),
        float(rule["precision"] or 0.0),
        float(rule["recall"] or 0.0),
        int(rule["tp"]),
        -int(rule["fp"]),
    )


def rule_label(rule: dict[str, Any]) -> str:
    if rule["rule_type"] == "single":
        return f"{rule['feature']} {rule['op']} {rule['threshold']}"
    glue = " AND " if rule["rule_type"] == "and" else " OR "
    return glue.join(
        f"{part['feature']} {part['op']} {part['threshold']}"
        for part in rule["parts"]
    )


def strip_mask(rule: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in rule.items() if key != "_mask"}


def apply_rule_to_rows(rule: dict[str, Any], rows: list[dict[str, Any]]) -> np.ndarray:
    if rule["rule_type"] == "single":
        values = np.array([float(row[rule["feature"]]) for row in rows], dtype=np.float64)
        return make_mask(values, str(rule["op"]), float(rule["threshold"]))
    part_masks = [apply_rule_to_rows({"rule_type": "single", **part}, rows) for part in rule["parts"]]
    if rule["rule_type"] == "and":
        return np.logical_and.reduce(part_masks)
    if rule["rule_type"] == "or":
        return np.logical_or.reduce(part_masks)
    raise ValueError(f"unknown rule_type: {rule['rule_type']}")


def mine_rules(
    *,
    rows: list[dict[str, Any]],
    labels: np.ndarray,
    feature_keys: list[str],
    min_predicted: int,
    pair_base_limit: int,
    keep_rule_limit: int,
    include_or_rules: bool,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    single_rules: list[dict[str, Any]] = []
    scanned = {"single": 0, "and": 0, "or": 0}
    n = len(rows)
    for feature in feature_keys:
        values = np.array([float(row[feature]) for row in rows], dtype=np.float64)
        finite = np.isfinite(values)
        if not bool(finite.all()):
            continue
        unique_values = np.unique(values)
        if unique_values.size <= 1:
            continue
        for threshold in unique_values.tolist():
            threshold = float(threshold)
            for op in ("ge", "le"):
                mask = make_mask(values, op, threshold)
                pred_count = int(mask.sum())
                if pred_count < int(min_predicted) or pred_count >= n:
                    continue
                scanned["single"] += 1
                metrics = calc_metrics(mask, labels)
                rule = {
                    "rule_type": "single",
                    "feature": feature,
                    "op": op,
                    "threshold": round_float(threshold),
                    "label": "",
                    **metrics,
                    "_mask": mask,
                }
                rule["label"] = rule_label(rule)
                single_rules.append(rule)

    single_rules.sort(key=rule_sort_key, reverse=True)
    pair_base = single_rules[: max(0, int(pair_base_limit))]
    combo_rules: list[dict[str, Any]] = []
    for left_index in range(len(pair_base)):
        left = pair_base[left_index]
        for right in pair_base[left_index + 1 :]:
            left_part = {
                "feature": left["feature"],
                "op": left["op"],
                "threshold": left["threshold"],
            }
            right_part = {
                "feature": right["feature"],
                "op": right["op"],
                "threshold": right["threshold"],
            }
            and_mask = np.logical_and(left["_mask"], right["_mask"])
            if int(and_mask.sum()) >= int(min_predicted) and int(and_mask.sum()) < n:
                scanned["and"] += 1
                metrics = calc_metrics(and_mask, labels)
                rule = {
                    "rule_type": "and",
                    "parts": [left_part, right_part],
                    "label": "",
                    **metrics,
                    "_mask": and_mask,
                }
                rule["label"] = rule_label(rule)
                combo_rules.append(rule)
            if include_or_rules:
                or_mask = np.logical_or(left["_mask"], right["_mask"])
                if int(or_mask.sum()) >= int(min_predicted) and int(or_mask.sum()) < n:
                    scanned["or"] += 1
                    metrics = calc_metrics(or_mask, labels)
                    rule = {
                        "rule_type": "or",
                        "parts": [left_part, right_part],
                        "label": "",
                        **metrics,
                        "_mask": or_mask,
                    }
                    rule["label"] = rule_label(rule)
                    combo_rules.append(rule)

    all_rules = single_rules + combo_rules
    all_rules.sort(key=rule_sort_key, reverse=True)
    return [strip_mask(rule) for rule in all_rules[: int(keep_rule_limit)]], scanned


def evaluate_rule(rule: dict[str, Any], rows: list[dict[str, Any]], label_key: str) -> dict[str, Any]:
    labels = np.array([bool(row[label_key]) for row in rows], dtype=np.bool_)
    mask = apply_rule_to_rows(rule, rows)
    metrics = calc_metrics(mask, labels)
    return {
        "rule_label": rule_label(rule),
        **metrics,
    }


def year_summary(issue_rows: list[dict[str, Any]], label_key: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    grouped: defaultdict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in issue_rows:
        grouped[int(row["year"])].append(row)
    for year in sorted(grouped):
        items = grouped[year]
        positives = sum(1 for row in items if bool(row[label_key]))
        rows.append(
            {
                "year": year,
                "issue_count": len(items),
                "right_tail_count": positives,
                "right_tail_rate": round_float(positives / len(items) if items else 0.0),
            }
        )
    return rows


def walk_forward_audit(
    *,
    issue_rows: list[dict[str, Any]],
    label_key: str,
    feature_keys: list[str],
    start_year: int,
    min_predicted: int,
    min_train_positives: int,
    pair_base_limit: int,
    include_or_rules: bool,
) -> dict[str, Any]:
    years = sorted({int(row["year"]) for row in issue_rows if int(row["year"]) >= int(start_year)})
    rows: list[dict[str, Any]] = []
    total_mask: list[bool] = []
    total_labels: list[bool] = []
    for year in years:
        train_rows = [row for row in issue_rows if int(row["year"]) < int(year)]
        test_rows = [row for row in issue_rows if int(row["year"]) == int(year)]
        train_labels = np.array([bool(row[label_key]) for row in train_rows], dtype=np.bool_)
        if len(test_rows) <= 0 or int(train_labels.sum()) < int(min_train_positives):
            continue
        rules, scanned = mine_rules(
            rows=train_rows,
            labels=train_labels,
            feature_keys=feature_keys,
            min_predicted=max(1, int(min_predicted)),
            pair_base_limit=int(pair_base_limit),
            keep_rule_limit=1,
            include_or_rules=include_or_rules,
        )
        if not rules:
            continue
        rule = rules[0]
        test_labels = np.array([bool(row[label_key]) for row in test_rows], dtype=np.bool_)
        test_mask = apply_rule_to_rows(rule, test_rows)
        test_metrics = calc_metrics(test_mask, test_labels)
        train_metrics = evaluate_rule(rule, train_rows, label_key)
        total_mask.extend(bool(value) for value in test_mask.tolist())
        total_labels.extend(bool(value) for value in test_labels.tolist())
        rows.append(
            {
                "year": int(year),
                "rule": rule_label(rule),
                "train": train_metrics,
                "test": test_metrics,
                "scanned_rules": scanned,
            }
        )
    aggregate = calc_metrics(np.array(total_mask, dtype=np.bool_), np.array(total_labels, dtype=np.bool_)) if total_labels else {}
    return {
        "start_year": int(start_year),
        "rows": rows,
        "aggregate": aggregate,
    }


def markdown_report(payload: dict[str, Any]) -> str:
    label_summary = payload["label_summary"]
    best = payload["best_rules"][0] if payload["best_rules"] else None
    holdout = payload["holdout_2025_2026"]
    walk = payload["walk_forward"]["aggregate"]
    lines = [
        "# 右尾赛前入口穷举审计",
        "",
        f"- created_at: {payload['created_at']}",
        f"- source_file: {payload['source_file']}",
        f"- source_hash: {payload['source_hash']}",
        f"- period: {payload['period']['start']} ~ {payload['period']['end']}",
        f"- issue_count: {payload['issue_count']}",
        f"- label_key: {payload['label_key']}",
        f"- label_positive_count: {label_summary['positive_count']}",
        f"- label_positive_rate: {label_summary['positive_rate']}",
        f"- topk_levels: {payload['topk_levels']}",
        f"- score_device: {payload['score_device']}",
        "",
        "## 结论口径",
        "",
        "- 标签：事后看当前候选池 topK 是否出现 4+ 前区或高等级候选。",
        "- 信号：只用开奖前已经存在的候选池形态特征，不使用 front_hits、back_hits、中奖金额、开奖结果。",
        "- walk-forward：每个目标年只用该年之前历史选规则，再测该年。",
        "",
        "## 最强样本内规则",
        "",
    ]
    if best:
        lines.extend(
            [
                f"- rule: {best['label']}",
                f"- precision: {best['precision']}",
                f"- recall: {best['recall']}",
                f"- f1: {best['f1']}",
                f"- lift: {best['lift']}",
                f"- tp/fp/fn/tn: {best['tp']}/{best['fp']}/{best['fn']}/{best['tn']}",
            ]
        )
    else:
        lines.append("- no rule found")
    lines.extend(
        [
            "",
            "## 2025-2026 留出验证",
            "",
            f"- rule: {holdout.get('rule_label')}",
            f"- precision: {holdout.get('precision')}",
            f"- recall: {holdout.get('recall')}",
            f"- f1: {holdout.get('f1')}",
            f"- lift: {holdout.get('lift')}",
            f"- tp/fp/fn/tn: {holdout.get('tp')}/{holdout.get('fp')}/{holdout.get('fn')}/{holdout.get('tn')}",
            "",
            "## 逐年前推验证",
            "",
            f"- precision: {walk.get('precision')}",
            f"- recall: {walk.get('recall')}",
            f"- f1: {walk.get('f1')}",
            f"- lift: {walk.get('lift')}",
            f"- tp/fp/fn/tn: {walk.get('tp')}/{walk.get('fp')}/{walk.get('fn')}/{walk.get('tn')}",
            "",
            "## 年度右尾标签率",
            "",
            "| year | issues | right_tail | rate |",
            "|---:|---:|---:|---:|",
        ]
    )
    for row in payload["year_summary"]:
        lines.append(f"| {row['year']} | {row['issue_count']} | {row['right_tail_count']} | {row['right_tail_rate']} |")
    lines.extend(
        [
            "",
            "## Top Rules",
            "",
            "| rank | type | rule | precision | recall | f1 | lift | tp | fp |",
            "|---:|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for index, row in enumerate(payload["best_rules"][:20], start=1):
        lines.append(
            f"| {index} | {row['rule_type']} | {row['label']} | {row['precision']} | "
            f"{row['recall']} | {row['f1']} | {row['lift']} | {row['tp']} | {row['fp']} |"
        )
    return "\n".join(lines) + "\n"


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_outputs(payload: dict[str, Any], issue_rows: list[dict[str, Any]]) -> dict[str, str]:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = OUTPUT_DIR / f"right_tail_predraw_entry_audit_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    json_path = run_dir / "right_tail_predraw_entry_audit.json"
    md_path = run_dir / "right_tail_predraw_entry_audit.md"
    issue_path = run_dir / "issue_predraw_features.jsonl"
    rules_path = run_dir / "best_rules.csv"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(markdown_report(payload), encoding="utf-8")
    write_jsonl(issue_path, issue_rows)
    write_csv(rules_path, payload["best_rules"])
    latest_json = OUTPUT_DIR / "right_tail_predraw_entry_audit_latest.json"
    latest_md = OUTPUT_DIR / "right_tail_predraw_entry_audit_latest.md"
    latest_issue = OUTPUT_DIR / "right_tail_predraw_entry_audit_issue_features_latest.jsonl"
    latest_rules = OUTPUT_DIR / "right_tail_predraw_entry_audit_best_rules_latest.csv"
    latest_json.write_text(json_path.read_text(encoding="utf-8"), encoding="utf-8")
    latest_md.write_text(md_path.read_text(encoding="utf-8"), encoding="utf-8")
    latest_issue.write_text(issue_path.read_text(encoding="utf-8"), encoding="utf-8")
    latest_rules.write_text(rules_path.read_text(encoding="utf-8"), encoding="utf-8")
    return {
        "run_dir": str(run_dir),
        "json": str(json_path),
        "md": str(md_path),
        "issue_features": str(issue_path),
        "best_rules": str(rules_path),
        "latest_json": str(latest_json),
        "latest_md": str(latest_md),
    }


def build_payload(args: argparse.Namespace) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    topk_levels = parse_topk_levels(str(args.topk_levels))
    runtime_args = SimpleNamespace(
        source_file=str(args.source_file),
        base_report=str(args.base_report),
        phase=str(args.phase),
        start=str(args.start),
        end=str(args.end),
    )
    runtime = build_runtime(runtime_args)
    runtime["phase"] = str(args.phase)
    candidate_ids = candidate_ids_from_arg(str(args.rank_candidate_ids))
    issue_rows, issue_meta = build_issue_rows(
        runtime=runtime,
        candidate_ids=candidate_ids,
        topk_levels=topk_levels,
        back_weight=float(args.back_weight),
        score_device=str(args.score_device),
    )
    max_topk = max(topk_levels)
    label_key = f"label_right_tail_k{max_topk}"
    labels = np.array([bool(row[label_key]) for row in issue_rows], dtype=np.bool_)
    feature_keys = numeric_feature_keys(issue_rows)
    best_rules, scanned = mine_rules(
        rows=issue_rows,
        labels=labels,
        feature_keys=feature_keys,
        min_predicted=int(args.min_predicted),
        pair_base_limit=int(args.pair_base_limit),
        keep_rule_limit=int(args.keep_rule_limit),
        include_or_rules=bool(args.include_or_rules),
    )
    train_rows = [row for row in issue_rows if int(row["year"]) <= int(args.holdout_train_end_year)]
    test_rows = [row for row in issue_rows if int(row["year"]) > int(args.holdout_train_end_year)]
    train_labels = np.array([bool(row[label_key]) for row in train_rows], dtype=np.bool_)
    holdout_rules, holdout_scanned = mine_rules(
        rows=train_rows,
        labels=train_labels,
        feature_keys=feature_keys,
        min_predicted=int(args.min_predicted),
        pair_base_limit=int(args.pair_base_limit),
        keep_rule_limit=1,
        include_or_rules=bool(args.include_or_rules),
    )
    holdout_eval = evaluate_rule(holdout_rules[0], test_rows, label_key) if holdout_rules and test_rows else {}
    walk = walk_forward_audit(
        issue_rows=issue_rows,
        label_key=label_key,
        feature_keys=feature_keys,
        start_year=int(args.walk_start_year),
        min_predicted=int(args.walk_min_predicted),
        min_train_positives=int(args.walk_min_train_positives),
        pair_base_limit=int(args.walk_pair_base_limit),
        include_or_rules=bool(args.include_or_rules),
    )
    positive_count = int(labels.sum())
    payload = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "source_file": str(runtime["source_file"]),
        "source_hash": runtime["source_hash"],
        "base_report": str(runtime["base_report"]),
        "period": {"phase": str(args.phase), "start": str(args.start), "end": str(args.end)},
        "issue_count": len(issue_rows),
        "topk_levels": topk_levels,
        "rank_candidate_ids": candidate_ids,
        "score_device": str(args.score_device),
        "back_weight": float(args.back_weight),
        "label_key": label_key,
        "label_definition": "candidate-pool post-result label: any unique topK ticket has front_hits>=4 or is_high_grade",
        "predraw_feature_definition": "only candidate pool shape, score, diversity, duplicate and structural statistics available before draw",
        "label_summary": {
            "positive_count": positive_count,
            "negative_count": int(len(issue_rows) - positive_count),
            "positive_rate": round_float(positive_count / len(issue_rows) if issue_rows else 0.0),
            "candidate_hit_counts": issue_meta["candidate_hit_counts"],
        },
        "feature_count": len(feature_keys),
        "scanned_rules": scanned,
        "best_rules": best_rules,
        "holdout_2025_2026": {
            "train_end_year": int(args.holdout_train_end_year),
            "train_issue_count": len(train_rows),
            "test_issue_count": len(test_rows),
            "selected_rule": holdout_rules[0] if holdout_rules else None,
            "scanned_rules": holdout_scanned,
            **holdout_eval,
        },
        "walk_forward": walk,
        "year_summary": year_summary(issue_rows, label_key),
    }
    return payload, issue_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Exhaustively audit whether current candidate-pool shape can identify right-tail entry issues before draw.")
    parser.add_argument("--source-file", default=str(DEFAULT_SOURCE_FILE))
    parser.add_argument("--base-report", default=str(DEFAULT_BASE_REPORT))
    parser.add_argument("--phase", default="full_history")
    parser.add_argument("--start", default="2007-05-30")
    parser.add_argument("--end", default="2026-04-18")
    parser.add_argument("--topk-levels", default="1,5,20,100,500")
    parser.add_argument("--rank-candidate-ids", default=DEFAULT_RANK_CANDIDATE_IDS)
    parser.add_argument("--back-weight", type=float, default=3.0)
    parser.add_argument("--score-device", choices=("cpu", "gpu"), default="gpu")
    parser.add_argument("--min-predicted", type=int, default=20)
    parser.add_argument("--pair-base-limit", type=int, default=400)
    parser.add_argument("--keep-rule-limit", type=int, default=300)
    parser.add_argument("--include-or-rules", action="store_true")
    parser.add_argument("--holdout-train-end-year", type=int, default=2024)
    parser.add_argument("--walk-start-year", type=int, default=2015)
    parser.add_argument("--walk-min-predicted", type=int, default=10)
    parser.add_argument("--walk-min-train-positives", type=int, default=20)
    parser.add_argument("--walk-pair-base-limit", type=int, default=120)
    args = parser.parse_args()

    started = time.perf_counter()
    payload, issue_rows = build_payload(args)
    payload["runtime_sec"] = round_float(time.perf_counter() - started, 3)
    outputs = write_outputs(payload, issue_rows)
    print(json.dumps({"outputs": outputs, "runtime_sec": payload["runtime_sec"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
