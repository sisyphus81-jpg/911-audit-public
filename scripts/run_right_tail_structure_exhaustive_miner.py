from __future__ import annotations

import argparse
import itertools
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
from scripts.run_front4_skeleton_recall_audit import (  # noqa: E402
    aggregate_front5_to_front4,
    build_front4_index,
    true_skeleton_ids,
    variant_front_scores,
)
from scripts.run_front4_true_vs_fake_cut_experiment import (  # noqa: E402
    build_issue_features,
    build_static_features,
    mask_for_skeletons,
    predicate_masks,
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


OUTPUT_DIR = ROOT_DIR / "data" / "reports" / "right_tail_structure_miner"
DEFAULT_SOURCE_FILE = ROOT_DIR / "data" / "raw" / "dlt_clean_20260420_26041_merged.json"
RANK_LEVELS = (1, 5, 20, 100, 500)
COUNT_THRESHOLDS = (1, 2, 3, 5, 10, 20)
SHARE_THRESHOLDS = (0.25, 0.4, 0.5, 0.67, 0.8, 1.0)
SUPPORT_THRESHOLDS = (1, 2, 3, 4, 5)


def round_float(value: Any, digits: int = 6) -> float | None:
    if value is None:
        return None
    value = float(value)
    if not math.isfinite(value):
        return None
    return round(value, digits)


def bit_count(value: int) -> int:
    return int(int(value).bit_count())


def topk_rows_for_issue(
    *,
    runtime: dict[str, Any],
    row_index: int,
    candidate_ids: list[str],
    topk: int,
    back_weight: float,
    score_device: str,
    gpu_context: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    variant_by_id = {str(item["candidate_id"]): item for item in STRATEGY_VARIANTS}
    fronts = runtime["entity_selector"]["fronts"]
    truth_front = tuple(int(value) for value in runtime["entity_cache"]["truth_fronts"][row_index].tolist())
    truth_back = tuple(int(value) for value in runtime["entity_cache"]["truth_backs"][row_index].tolist())
    issue_id = str(runtime["entity_cache"]["issue_ids"][row_index])
    draw_date = str(runtime["entity_cache"]["draw_date_strs"][row_index])
    rows: list[dict[str, Any]] = []
    pair_count = len(PAIR_ARRAY)
    for candidate_id in candidate_ids:
        variant = variant_by_id[candidate_id]
        if str(score_device) == "gpu":
            if gpu_context is None:
                raise RuntimeError("gpu_context is required for score_device=gpu")
            scores = variant_total_scores_gpu(
                row_index=row_index,
                variant=variant,
                runtime=runtime,
                gpu_context=gpu_context,
                back_weight=float(back_weight),
            )
            flat_indices, selected_scores = top_flat_indices_gpu(scores, int(topk))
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
            flat_indices = top_flat_indices(scores, int(topk))
            selected_scores = flat_scores[flat_indices].astype(np.float32, copy=False)
        for rank, (flat_index, selected_score) in enumerate(zip(flat_indices.tolist(), selected_scores.tolist()), start=1):
            front_index = int(flat_index // pair_count)
            pair_index = int(flat_index % pair_count)
            rows.append(
                evaluate_top_selection(
                    phase=str(runtime.get("phase", "structure_miner")),
                    issue_id=issue_id,
                    draw_date=draw_date,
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
    return rows


def fifth_number(ticket_front: list[int], skeleton: np.ndarray) -> int:
    skeleton_set = {int(value) for value in skeleton.tolist()}
    extras = [int(value) for value in ticket_front if int(value) not in skeleton_set]
    if len(extras) != 1:
        raise ValueError(f"front4 skeleton is not contained in ticket front: {ticket_front} vs {skeleton.tolist()}")
    return int(extras[0])


def aggregate_candidate_skeletons(
    *,
    topk_rows: list[dict[str, Any]],
    front4_payload: dict[str, Any],
    candidate_ids: list[str],
) -> dict[str, Any]:
    front_to_skeleton_ids = front4_payload["front_to_skeleton_ids"]
    skeletons = front4_payload["skeletons"]
    candidate_index = {candidate_id: index for index, candidate_id in enumerate(candidate_ids)}
    occ_skeleton_ids: list[int] = []
    occ_ranks: list[int] = []
    occ_scores: list[float] = []
    occ_candidate_indices: list[int] = []
    occ_fifths: list[int] = []
    occ_pair_indices: list[int] = []
    occ_back_numbers: list[tuple[int, int]] = []
    for row in topk_rows:
        front_index = int(row["front_index"])
        candidate_id = str(row["candidate_id"])
        if candidate_id not in candidate_index:
            raise ValueError(f"unknown candidate_id in topk row: {candidate_id}")
        for skeleton_id in front_to_skeleton_ids[front_index].tolist():
            skeleton_id = int(skeleton_id)
            occ_skeleton_ids.append(skeleton_id)
            occ_ranks.append(int(row["variant_rank"]))
            occ_scores.append(float(row["selection_score_log"]))
            occ_candidate_indices.append(int(candidate_index[candidate_id]))
            occ_fifths.append(fifth_number([int(value) for value in row["ticket_front"]], skeletons[skeleton_id]))
            pair_index = int(row["pair_index"])
            occ_pair_indices.append(pair_index)
            back = tuple(int(value) for value in row["ticket_back"])
            occ_back_numbers.append((back[0], back[1]))

    if not occ_skeleton_ids:
        return {
            "unique_skeleton_ids": np.array([], dtype=np.int32),
            "features": {},
        }
    occ_sid = np.asarray(occ_skeleton_ids, dtype=np.int32)
    unique_ids, inverse = np.unique(occ_sid, return_inverse=True)
    sample_count = int(unique_ids.size)
    occ_rank = np.asarray(occ_ranks, dtype=np.int16)
    occ_score = np.asarray(occ_scores, dtype=np.float32)
    occ_candidate = np.asarray(occ_candidate_indices, dtype=np.int8)
    occ_fifth = np.asarray(occ_fifths, dtype=np.int8)
    occ_pair = np.asarray(occ_pair_indices, dtype=np.int16)

    occurrence_count = np.bincount(inverse, minlength=sample_count).astype(np.int32)
    best_rank = np.full(sample_count, 9999, dtype=np.int16)
    np.minimum.at(best_rank, inverse, occ_rank)
    best_score = np.full(sample_count, -np.inf, dtype=np.float32)
    np.maximum.at(best_score, inverse, occ_score)
    score_sum = np.bincount(inverse, weights=occ_score, minlength=sample_count).astype(np.float64)
    score_avg = (score_sum / np.maximum(1, occurrence_count)).astype(np.float32)

    rank_counts: dict[int, np.ndarray] = {}
    for level in RANK_LEVELS:
        mask = occ_rank <= int(level)
        rank_counts[int(level)] = np.bincount(inverse[mask], minlength=sample_count).astype(np.int16)

    candidate_masks = np.zeros(sample_count, dtype=object)
    fifth_masks = np.zeros(sample_count, dtype=object)
    pair_masks = np.zeros(sample_count, dtype=object)
    back_masks = np.zeros(sample_count, dtype=object)
    same_pair_counter: list[Counter[int]] = [Counter() for _ in range(sample_count)]
    same_fifth_counter: list[Counter[int]] = [Counter() for _ in range(sample_count)]
    for local_index, candidate_idx, fifth, pair_idx, back in zip(
        inverse.tolist(),
        occ_candidate.tolist(),
        occ_fifth.tolist(),
        occ_pair.tolist(),
        occ_back_numbers,
    ):
        local_index = int(local_index)
        candidate_masks[local_index] = int(candidate_masks[local_index]) | (1 << int(candidate_idx))
        fifth_masks[local_index] = int(fifth_masks[local_index]) | (1 << (int(fifth) - 1))
        pair_masks[local_index] = int(pair_masks[local_index]) | (1 << int(pair_idx))
        back_masks[local_index] = int(back_masks[local_index]) | (1 << (int(back[0]) - 1)) | (1 << (int(back[1]) - 1))
        same_pair_counter[local_index].update([int(pair_idx)])
        same_fifth_counter[local_index].update([int(fifth)])

    candidate_line_count = np.array([bit_count(int(value)) for value in candidate_masks], dtype=np.int8)
    fifth_distinct_count = np.array([bit_count(int(value)) for value in fifth_masks], dtype=np.int8)
    pair_distinct_count = np.array([bit_count(int(value)) for value in pair_masks], dtype=np.int8)
    back_number_distinct_count = np.array([bit_count(int(value)) for value in back_masks], dtype=np.int8)
    same_pair_max_count = np.array(
        [max(counter.values()) if counter else 0 for counter in same_pair_counter],
        dtype=np.int16,
    )
    same_fifth_max_count = np.array(
        [max(counter.values()) if counter else 0 for counter in same_fifth_counter],
        dtype=np.int16,
    )
    same_pair_max_share = (same_pair_max_count.astype(np.float32) / np.maximum(1, occurrence_count)).astype(np.float32)
    same_fifth_max_share = (same_fifth_max_count.astype(np.float32) / np.maximum(1, occurrence_count)).astype(np.float32)

    features: dict[str, Any] = {
        "occurrence_count": occurrence_count,
        "candidate_line_count": candidate_line_count,
        "best_variant_rank": best_rank,
        "best_selection_score": best_score,
        "avg_selection_score": score_avg,
        "fifth_distinct_count": fifth_distinct_count,
        "pair_distinct_count": pair_distinct_count,
        "back_number_distinct_count": back_number_distinct_count,
        "same_pair_max_count": same_pair_max_count,
        "same_fifth_max_count": same_fifth_max_count,
        "same_pair_max_share": same_pair_max_share,
        "same_fifth_max_share": same_fifth_max_share,
        "candidate_masks": candidate_masks,
    }
    for level, counts in rank_counts.items():
        features[f"rank_le{level}_occurrence_count"] = counts
    return {"unique_skeleton_ids": unique_ids.astype(np.int32), "features": features}


def add_threshold_atoms(
    atoms: dict[str, np.ndarray],
    name: str,
    values: np.ndarray,
    thresholds: tuple[int | float, ...],
    *,
    ge: bool = True,
    le: bool = False,
) -> None:
    arr = np.asarray(values)
    for threshold in thresholds:
        safe = str(threshold).replace(".", "p")
        if ge:
            atoms[f"{name}_ge{safe}"] = arr >= threshold
        if le:
            atoms[f"{name}_le{safe}"] = arr <= threshold


def build_structure_atom_masks(
    *,
    row_index: int,
    runtime: dict[str, Any],
    topk_rows: list[dict[str, Any]],
    front4_payload: dict[str, Any],
    skeleton_masks: np.ndarray,
    static_features: dict[str, np.ndarray],
    candidate_ids: list[str],
    skeleton_candidate_id: str,
) -> dict[str, Any]:
    aggregated = aggregate_candidate_skeletons(
        topk_rows=topk_rows,
        front4_payload=front4_payload,
        candidate_ids=candidate_ids,
    )
    unique_ids = aggregated["unique_skeleton_ids"]
    if unique_ids.size <= 0:
        return {"unique_skeleton_ids": unique_ids, "atom_masks": {}, "labels": np.zeros(0, dtype=bool)}

    truth_front = [int(value) for value in runtime["entity_cache"]["truth_fronts"][row_index].tolist()]
    true_ids = set(true_skeleton_ids(truth_front, front4_payload["skeleton_index"]))
    labels = np.array([int(skeleton_id) in true_ids for skeleton_id in unique_ids.tolist()], dtype=bool)

    issue_features = build_issue_features(
        row_index=row_index,
        runtime=runtime,
        static_features=static_features,
        skeletons=front4_payload["skeletons"],
        skeleton_masks=skeleton_masks,
    )
    base_predicates = predicate_masks(issue_features)
    atoms: dict[str, np.ndarray] = {f"base_{key}": value[unique_ids].astype(bool, copy=False) for key, value in base_predicates.items()}

    agg = aggregated["features"]
    add_threshold_atoms(atoms, "pool_occ", agg["occurrence_count"], COUNT_THRESHOLDS)
    add_threshold_atoms(atoms, "pool_lines", agg["candidate_line_count"], tuple(range(1, len(candidate_ids) + 1)))
    add_threshold_atoms(atoms, "pool_best_rank", agg["best_variant_rank"], RANK_LEVELS, ge=False, le=True)
    add_threshold_atoms(atoms, "pool_fifth_distinct", agg["fifth_distinct_count"], (1, 2, 3, 5, 8, 12, 20))
    add_threshold_atoms(atoms, "pool_pair_distinct", agg["pair_distinct_count"], (1, 2, 3, 5, 8, 12, 20))
    add_threshold_atoms(atoms, "pool_back_num_distinct", agg["back_number_distinct_count"], (2, 3, 4, 5, 6, 8, 10))
    add_threshold_atoms(atoms, "pool_same_pair_max", agg["same_pair_max_count"], COUNT_THRESHOLDS)
    add_threshold_atoms(atoms, "pool_same_fifth_max", agg["same_fifth_max_count"], COUNT_THRESHOLDS)
    add_threshold_atoms(atoms, "pool_same_pair_share", agg["same_pair_max_share"], SHARE_THRESHOLDS)
    add_threshold_atoms(atoms, "pool_same_fifth_share", agg["same_fifth_max_share"], SHARE_THRESHOLDS)
    for level in RANK_LEVELS:
        add_threshold_atoms(atoms, f"pool_rank_le{level}_occ", agg[f"rank_le{level}_occurrence_count"], COUNT_THRESHOLDS)

    candidate_masks = agg["candidate_masks"]
    for candidate_index, candidate_id in enumerate(candidate_ids):
        atoms[f"line_has_{candidate_id}"] = np.array(
            [(int(mask) & (1 << candidate_index)) != 0 for mask in candidate_masks],
            dtype=bool,
        )

    variant_by_id = {str(item["candidate_id"]): item for item in STRATEGY_VARIANTS}
    front_scores = variant_front_scores(row_index, variant_by_id[skeleton_candidate_id], runtime)
    support_payload = aggregate_front5_to_front4(
        front_scores=front_scores,
        front_to_skeleton_ids=front4_payload["front_to_skeleton_ids"],
        skeleton_count=int(front4_payload["skeletons"].shape[0]),
    )
    support5000 = support_payload["support_counts"][5000][unique_ids]
    add_threshold_atoms(atoms, "layer2_support5000", support5000, SUPPORT_THRESHOLDS)

    atom_names = sorted(atoms)
    matrix = np.column_stack([atoms[name] for name in atom_names]).astype(bool, copy=False)
    return {
        "unique_skeleton_ids": unique_ids,
        "atom_names": atom_names,
        "atom_matrix": matrix,
        "labels": labels,
        "issue_positive": bool(labels.any()),
    }


class ExactRuleCounter:
    def __init__(self, max_terms: int) -> None:
        self.max_terms = int(max_terms)
        self.atom_names: list[str] | None = None
        self.total_samples = 0
        self.positive_samples = 0
        self.issue_count = 0
        self.positive_issue_count = 0
        self.single_total: np.ndarray | None = None
        self.single_pos: np.ndarray | None = None
        self.pair_total: np.ndarray | None = None
        self.pair_pos: np.ndarray | None = None
        self.triple_total: np.ndarray | None = None
        self.triple_pos: np.ndarray | None = None
        self.triple_slices: list[dict[str, Any]] = []

    def _init_atoms(self, atom_names: list[str]) -> None:
        self.atom_names = list(atom_names)
        count = len(atom_names)
        self.single_total = np.zeros(count, dtype=np.int64)
        self.single_pos = np.zeros(count, dtype=np.int64)
        self.pair_total = np.zeros((count, count), dtype=np.int64)
        self.pair_pos = np.zeros((count, count), dtype=np.int64)
        if self.max_terms >= 3:
            triples = list(itertools.combinations(range(count), 3))
            self.triple_total = np.zeros(len(triples), dtype=np.int64)
            self.triple_pos = np.zeros(len(triples), dtype=np.int64)
            by_first: defaultdict[int, list[tuple[int, int, int]]] = defaultdict(list)
            for index, (i, j, k) in enumerate(triples):
                by_first[int(i)].append((int(j), int(k), int(index)))
            for i in range(count):
                entries = by_first.get(i, [])
                if not entries:
                    continue
                rest = count - i - 1
                r_positions = np.array([j - i - 1 for j, _, _ in entries], dtype=np.int64)
                c_positions = np.array([k - i - 1 for _, k, _ in entries], dtype=np.int64)
                indices = np.array([idx for _, _, idx in entries], dtype=np.int64)
                self.triple_slices.append(
                    {"i": i, "rest": rest, "r": r_positions, "c": c_positions, "indices": indices}
                )

    def add_issue(self, atom_names: list[str], matrix: np.ndarray, labels: np.ndarray, issue_positive: bool) -> None:
        if self.atom_names is None:
            self._init_atoms(atom_names)
        elif self.atom_names != list(atom_names):
            raise ValueError("atom name set changed between issues; exact counting would be invalid")
        if matrix.shape[0] != labels.shape[0]:
            raise ValueError("atom matrix and labels length mismatch")
        self.issue_count += 1
        self.positive_issue_count += int(bool(issue_positive))
        self.total_samples += int(matrix.shape[0])
        self.positive_samples += int(np.count_nonzero(labels))
        if matrix.shape[0] <= 0:
            return
        m = matrix.astype(np.int64, copy=False)
        mp = matrix[labels].astype(np.int64, copy=False)
        assert self.single_total is not None and self.single_pos is not None
        assert self.pair_total is not None and self.pair_pos is not None
        self.single_total += m.sum(axis=0)
        if mp.shape[0]:
            self.single_pos += mp.sum(axis=0)
        self.pair_total += m.T @ m
        if mp.shape[0]:
            self.pair_pos += mp.T @ mp
        if self.max_terms >= 3:
            assert self.triple_total is not None and self.triple_pos is not None
            for item in self.triple_slices:
                i = int(item["i"])
                active = matrix[:, i]
                if not bool(np.any(active)):
                    continue
                sub = matrix[active, i + 1 :].astype(np.int64, copy=False)
                counts = sub.T @ sub
                self.triple_total[item["indices"]] += counts[item["r"], item["c"]]
                if mp.shape[0]:
                    active_pos = matrix[labels, i]
                    if bool(np.any(active_pos)):
                        sub_pos = matrix[labels][active_pos, i + 1 :].astype(np.int64, copy=False)
                        pos_counts = sub_pos.T @ sub_pos
                        self.triple_pos[item["indices"]] += pos_counts[item["r"], item["c"]]


def metrics_from_counts(tp: int, predicted: int, positive: int, sample_count: int) -> dict[str, Any]:
    fp = int(predicted - tp)
    fn = int(positive - tp)
    tn = int(sample_count - tp - fp - fn)
    precision = float(tp) / float(predicted) if predicted else 0.0
    recall = float(tp) / float(positive) if positive else 0.0
    f1 = 2.0 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
    prevalence = float(positive) / float(sample_count) if sample_count else 0.0
    lift = precision / prevalence if prevalence else 0.0
    return {
        "sample_count": int(sample_count),
        "positive_count": int(positive),
        "predicted_count": int(predicted),
        "tp": int(tp),
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": round_float(precision),
        "recall": round_float(recall),
        "f1": round_float(f1),
        "prevalence": round_float(prevalence),
        "lift": round_float(lift),
    }


def rule_label(rule: tuple[int, ...], atom_names: list[str]) -> str:
    return " AND ".join(atom_names[index] for index in rule)


def rule_sort_key(row: dict[str, Any]) -> tuple[float, float, float, int, int]:
    return (
        float(row["precision"] or 0.0),
        float(row["recall"] or 0.0),
        float(row["f1"] or 0.0),
        int(row["tp"]),
        -int(row["fp"]),
    )


def f1_rule_sort_key(row: dict[str, Any]) -> tuple[float, float, float, int, int]:
    return (
        float(row["f1"] or 0.0),
        float(row["precision"] or 0.0),
        float(row["recall"] or 0.0),
        int(row["tp"]),
        -int(row["fp"]),
    )


def recall_rule_sort_key(row: dict[str, Any]) -> tuple[float, float, float, int, int]:
    return (
        float(row["recall"] or 0.0),
        float(row["precision"] or 0.0),
        float(row["f1"] or 0.0),
        int(row["tp"]),
        -int(row["fp"]),
    )


def tp_rule_sort_key(row: dict[str, Any]) -> tuple[int, float, float, float, int]:
    return (
        int(row["tp"]),
        float(row["precision"] or 0.0),
        float(row["recall"] or 0.0),
        float(row["f1"] or 0.0),
        -int(row["fp"]),
    )


def build_rule_rows(
    counter: ExactRuleCounter,
    min_predicted: int,
    min_tp: int,
    limit: int,
) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    if counter.atom_names is None:
        return [], {}
    atom_names = counter.atom_names
    rows: list[dict[str, Any]] = []
    assert counter.single_total is not None and counter.single_pos is not None
    for i, predicted in enumerate(counter.single_total.tolist()):
        tp = int(counter.single_pos[i])
        if predicted >= min_predicted and tp >= min_tp:
            rule = (int(i),)
            rows.append(
                {
                    "term_count": 1,
                    "rule_indices": list(rule),
                    "rule": rule_label(rule, atom_names),
                    **metrics_from_counts(tp, int(predicted), counter.positive_samples, counter.total_samples),
                }
            )
    assert counter.pair_total is not None and counter.pair_pos is not None
    atom_count = len(atom_names)
    for i in range(atom_count):
        for j in range(i + 1, atom_count):
            predicted = int(counter.pair_total[i, j])
            tp = int(counter.pair_pos[i, j])
            if predicted >= min_predicted and tp >= min_tp:
                rule = (int(i), int(j))
                rows.append(
                    {
                        "term_count": 2,
                        "rule_indices": list(rule),
                        "rule": rule_label(rule, atom_names),
                        **metrics_from_counts(tp, predicted, counter.positive_samples, counter.total_samples),
                    }
                )
    if counter.max_terms >= 3 and counter.triple_total is not None and counter.triple_pos is not None:
        triple_index = 0
        for i, j, k in itertools.combinations(range(atom_count), 3):
            predicted = int(counter.triple_total[triple_index])
            tp = int(counter.triple_pos[triple_index])
            if predicted >= min_predicted and tp >= min_tp:
                rule = (int(i), int(j), int(k))
                rows.append(
                    {
                        "term_count": 3,
                        "rule_indices": list(rule),
                        "rule": rule_label(rule, atom_names),
                        **metrics_from_counts(tp, predicted, counter.positive_samples, counter.total_samples),
                    }
                )
            triple_index += 1
    output_limit = int(limit)
    leaderboards = {
        "precision": sorted(rows, key=rule_sort_key, reverse=True)[:output_limit],
        "f1": sorted(rows, key=f1_rule_sort_key, reverse=True)[:output_limit],
        "recall": sorted(rows, key=recall_rule_sort_key, reverse=True)[:output_limit],
        "tp": sorted(rows, key=tp_rule_sort_key, reverse=True)[:output_limit],
    }
    return leaderboards["precision"], leaderboards


def unique_rules_for_evaluation(
    leaderboards: dict[str, list[dict[str, Any]]],
    per_board_limit: int,
) -> list[dict[str, Any]]:
    selected: dict[tuple[int, ...], dict[str, Any]] = {}
    for rows in leaderboards.values():
        for row in rows[: int(per_board_limit)]:
            key = tuple(int(index) for index in row["rule_indices"])
            selected.setdefault(key, row)
    return list(selected.values())


def evaluate_issue_level(
    *,
    runtime: dict[str, Any],
    candidate_ids: list[str],
    topk: int,
    back_weight: float,
    score_device: str,
    front4_payload: dict[str, Any],
    skeleton_masks: np.ndarray,
    static_features: dict[str, np.ndarray],
    skeleton_candidate_id: str,
    rules: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    if not rules:
        return []
    gpu_context = build_gpu_context(runtime) if str(score_device) == "gpu" else None
    atom_names: list[str] | None = None
    states = [
        {
            "rule": row["rule"],
            "rule_indices": tuple(int(index) for index in row["rule_indices"]),
            "issue_predicted": 0,
            "issue_tp": 0,
            "issue_fp": 0,
            "issue_fn": 0,
            "structure_hit_issue_count": 0,
            "triggered_positive_without_structure_hit": 0,
            "structure_tp": 0,
            "structure_predicted": 0,
        }
        for row in rules
    ]
    issue_count = int(runtime["entity_cache"]["issue_ids"].shape[0])
    positive_issue_count = 0
    positive_structure_count = 0
    for row_index in range(issue_count):
        topk_rows = topk_rows_for_issue(
            runtime=runtime,
            row_index=row_index,
            candidate_ids=candidate_ids,
            topk=topk,
            back_weight=float(back_weight),
            score_device=str(score_device),
            gpu_context=gpu_context,
        )
        payload = build_structure_atom_masks(
            row_index=row_index,
            runtime=runtime,
            topk_rows=topk_rows,
            front4_payload=front4_payload,
            skeleton_masks=skeleton_masks,
            static_features=static_features,
            candidate_ids=candidate_ids,
            skeleton_candidate_id=skeleton_candidate_id,
        )
        matrix = payload["atom_matrix"]
        labels = payload["labels"]
        issue_positive = bool(payload["issue_positive"])
        positive_issue_count += int(issue_positive)
        positive_structure_count += int(np.count_nonzero(labels))
        if atom_names is None:
            atom_names = list(payload["atom_names"])
        elif atom_names != list(payload["atom_names"]):
            raise ValueError("atom name set changed during issue-level evaluation")
        for state in states:
            rule_mask = np.ones(matrix.shape[0], dtype=bool)
            for atom_index in state["rule_indices"]:
                rule_mask &= matrix[:, int(atom_index)]
            predicted = bool(np.any(rule_mask))
            structure_hit = bool(np.any(rule_mask & labels))
            state["issue_predicted"] += int(predicted)
            state["issue_tp"] += int(predicted and issue_positive)
            state["issue_fp"] += int(predicted and not issue_positive)
            state["issue_fn"] += int((not predicted) and issue_positive)
            state["structure_hit_issue_count"] += int(structure_hit)
            state["triggered_positive_without_structure_hit"] += int(predicted and issue_positive and not structure_hit)
            state["structure_tp"] += int(np.count_nonzero(rule_mask & labels))
            state["structure_predicted"] += int(np.count_nonzero(rule_mask))
    output: list[dict[str, Any]] = []
    for state in states:
        predicted = int(state["issue_predicted"])
        tp = int(state["issue_tp"])
        precision = float(tp) / float(predicted) if predicted else 0.0
        recall = float(tp) / float(positive_issue_count) if positive_issue_count else 0.0
        structure_precision = (
            float(state["structure_tp"]) / float(state["structure_predicted"])
            if int(state["structure_predicted"]) > 0
            else 0.0
        )
        structure_recall = (
            float(state["structure_tp"]) / float(positive_structure_count)
            if positive_structure_count > 0
            else 0.0
        )
        output.append(
            {
                "rule": state["rule"],
                "issue_count": issue_count,
                "positive_issue_count": positive_issue_count,
                "positive_structure_count": positive_structure_count,
                "issue_predicted": predicted,
                "issue_tp": tp,
                "issue_fp": int(state["issue_fp"]),
                "issue_fn": int(state["issue_fn"]),
                "issue_precision": round_float(precision),
                "issue_recall": round_float(recall),
                "structure_hit_issue_count": int(state["structure_hit_issue_count"]),
                "triggered_positive_without_structure_hit": int(state["triggered_positive_without_structure_hit"]),
                "structure_predicted": int(state["structure_predicted"]),
                "structure_tp": int(state["structure_tp"]),
                "structure_precision": round_float(structure_precision),
                "structure_recall": round_float(structure_recall),
            }
        )
    return output


def mine_period(args: argparse.Namespace, *, phase: str, start: str, end: str) -> tuple[ExactRuleCounter, dict[str, Any]]:
    runtime_args = SimpleNamespace(
        source_file=str(args.source_file),
        base_report=str(args.base_report),
        phase=str(phase),
        start=str(start),
        end=str(end),
    )
    runtime = build_runtime(runtime_args)
    runtime["phase"] = str(phase)
    candidate_ids = candidate_ids_from_arg(str(args.rank_candidate_ids))
    topk = max(parse_topk_levels(str(args.topk_levels)))
    gpu_context = build_gpu_context(runtime) if str(args.score_device) == "gpu" else None
    front4_payload = build_front4_index(runtime["entity_selector"]["fronts"])
    skeleton_masks = mask_for_skeletons(front4_payload["skeletons"])
    static_features = build_static_features(front4_payload, skeleton_masks)
    counter = ExactRuleCounter(max_terms=int(args.max_terms))
    issue_count = int(runtime["entity_cache"]["issue_ids"].shape[0])
    started = time.perf_counter()
    for row_index in range(issue_count):
        topk_rows = topk_rows_for_issue(
            runtime=runtime,
            row_index=row_index,
            candidate_ids=candidate_ids,
            topk=topk,
            back_weight=float(args.back_weight),
            score_device=str(args.score_device),
            gpu_context=gpu_context,
        )
        payload = build_structure_atom_masks(
            row_index=row_index,
            runtime=runtime,
            topk_rows=topk_rows,
            front4_payload=front4_payload,
            skeleton_masks=skeleton_masks,
            static_features=static_features,
            candidate_ids=candidate_ids,
            skeleton_candidate_id=str(args.skeleton_candidate_id),
        )
        counter.add_issue(
            atom_names=list(payload["atom_names"]),
            matrix=payload["atom_matrix"],
            labels=payload["labels"],
            issue_positive=bool(payload["issue_positive"]),
        )
        if row_index and row_index % int(args.progress_every) == 0:
            print(
                f"{phase}: processed_issues={row_index}/{issue_count} "
                f"skeleton_samples={counter.total_samples} elapsed_sec={time.perf_counter() - started:.1f}",
                flush=True,
            )
    meta = {
        "runtime": runtime,
        "candidate_ids": candidate_ids,
        "topk": topk,
        "front4_payload": front4_payload,
        "skeleton_masks": skeleton_masks,
        "static_features": static_features,
    }
    return counter, meta


def build_eval_meta(args: argparse.Namespace, *, phase: str, start: str, end: str) -> dict[str, Any]:
    runtime_args = SimpleNamespace(
        source_file=str(args.source_file),
        base_report=str(args.base_report),
        phase=str(phase),
        start=str(start),
        end=str(end),
    )
    runtime = build_runtime(runtime_args)
    runtime["phase"] = str(phase)
    front4_payload = build_front4_index(runtime["entity_selector"]["fronts"])
    skeleton_masks = mask_for_skeletons(front4_payload["skeletons"])
    static_features = build_static_features(front4_payload, skeleton_masks)
    return {
        "runtime": runtime,
        "candidate_ids": candidate_ids_from_arg(str(args.rank_candidate_ids)),
        "topk": max(parse_topk_levels(str(args.topk_levels))),
        "front4_payload": front4_payload,
        "skeleton_masks": skeleton_masks,
        "static_features": static_features,
    }


def markdown_report(payload: dict[str, Any]) -> str:
    lines = [
        "# Right-Tail Structure Exhaustive Miner",
        "",
        f"- created_at: {payload['created_at']}",
        f"- source_file: {payload['source_file']}",
        f"- source_hash: {payload['source_hash']}",
        f"- train_period: {payload['train_period']}",
        f"- topk_levels: {payload['topk_levels']}",
        f"- max_terms: {payload['max_terms']}",
        f"- atom_count: {payload['atom_count']}",
        f"- structure_sample_count: {payload['structure_sample_count']}",
        f"- positive_structure_count: {payload['positive_structure_count']}",
        f"- positive_issue_count: {payload['positive_issue_count']}",
        f"- score_device: {payload['score_device']}",
        "",
        "## Scope",
        "",
        "- Sample is one front4 skeleton that appeared inside the exact pre-draw candidate pool.",
        "- Positive label means the skeleton is one of the actual draw front4 skeletons.",
        "- No post-draw fields are used as rule atoms; draw result is used only for labels.",
        "- Rule counts are exact over all candidate-pool skeletons in scope.",
        "",
        "## Top Structure Rules",
        "",
        "| rank | terms | rule | precision | recall | f1 | lift | predicted | tp | fp |",
        "|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for index, row in enumerate(payload["best_rules"][:30], start=1):
        lines.append(
            f"| {index} | {row['term_count']} | {row['rule']} | {row['precision']} | {row['recall']} | "
            f"{row['f1']} | {row['lift']} | {row['predicted_count']} | {row['tp']} | {row['fp']} |"
        )
    leaderboards = payload.get("rule_leaderboards") or {}
    for board_key, board_title in (("f1", "Top F1 Rules"), ("recall", "Top Recall Rules"), ("tp", "Top TP Rules")):
        board_rows = leaderboards.get(board_key) or []
        if not board_rows:
            continue
        lines.extend(
            [
                "",
                f"## {board_title}",
                "",
                "| rank | terms | rule | precision | recall | f1 | predicted | tp | fp |",
                "|---:|---:|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for index, row in enumerate(board_rows[:10], start=1):
            lines.append(
                f"| {index} | {row['term_count']} | {row['rule']} | {row['precision']} | {row['recall']} | "
                f"{row['f1']} | {row['predicted_count']} | {row['tp']} | {row['fp']} |"
            )
    if payload.get("issue_level_eval"):
        lines.extend(
            [
                "",
                "## Issue-Level Trigger Check",
                "",
                "| rule | issue_precision | issue_recall | predicted | tp | fp | structure_hit_issues | missed_structure_inside_positive |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for row in payload["issue_level_eval"]:
            lines.append(
                f"| {row['rule']} | {row['issue_precision']} | {row['issue_recall']} | "
                f"{row['issue_predicted']} | {row['issue_tp']} | {row['issue_fp']} | "
                f"{row['structure_hit_issue_count']} | {row['triggered_positive_without_structure_hit']} |"
            )
    if payload.get("test_issue_level_eval"):
        lines.extend(
            [
                "",
                "## Test Period Trigger Check",
                "",
                f"- test_period: {payload['test_period']}",
                "",
                "| rule | issue_precision | issue_recall | structure_precision | structure_recall | predicted | tp | fp |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for row in payload["test_issue_level_eval"]:
            lines.append(
                f"| {row['rule']} | {row['issue_precision']} | {row['issue_recall']} | "
                f"{row['structure_precision']} | {row['structure_recall']} | "
                f"{row['issue_predicted']} | {row['issue_tp']} | {row['issue_fp']} |"
            )
    return "\n".join(lines) + "\n"


def write_outputs(payload: dict[str, Any], rows: list[dict[str, Any]]) -> dict[str, str]:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = OUTPUT_DIR / f"right_tail_structure_miner_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    json_path = run_dir / "right_tail_structure_miner.json"
    md_path = run_dir / "right_tail_structure_miner.md"
    rows_path = run_dir / "best_rules.jsonl"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(markdown_report(payload), encoding="utf-8")
    write_jsonl(rows_path, rows)
    latest_json = OUTPUT_DIR / "right_tail_structure_miner_latest.json"
    latest_md = OUTPUT_DIR / "right_tail_structure_miner_latest.md"
    latest_rows = OUTPUT_DIR / "right_tail_structure_miner_best_rules_latest.jsonl"
    latest_json.write_text(json_path.read_text(encoding="utf-8"), encoding="utf-8")
    latest_md.write_text(md_path.read_text(encoding="utf-8"), encoding="utf-8")
    latest_rows.write_text(rows_path.read_text(encoding="utf-8"), encoding="utf-8")
    return {
        "run_dir": str(run_dir),
        "json": str(json_path),
        "md": str(md_path),
        "best_rules": str(rows_path),
        "latest_json": str(latest_json),
        "latest_md": str(latest_md),
    }


def build_payload(args: argparse.Namespace) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    started = time.perf_counter()
    counter, meta = mine_period(args, phase=str(args.train_phase), start=str(args.train_start), end=str(args.train_end))
    best_rules, rule_leaderboards = build_rule_rows(
        counter,
        min_predicted=int(args.min_predicted),
        min_tp=int(args.min_tp),
        limit=int(args.keep_rule_limit),
    )
    issue_eval: list[dict[str, Any]] = []
    test_issue_eval: list[dict[str, Any]] = []
    if int(args.issue_eval_limit) > 0 and best_rules:
        eval_rules = unique_rules_for_evaluation(rule_leaderboards, int(args.issue_eval_limit))
        issue_eval = evaluate_issue_level(
            runtime=meta["runtime"],
            candidate_ids=meta["candidate_ids"],
            topk=int(meta["topk"]),
            back_weight=float(args.back_weight),
            score_device=str(args.score_device),
            front4_payload=meta["front4_payload"],
            skeleton_masks=meta["skeleton_masks"],
            static_features=meta["static_features"],
            skeleton_candidate_id=str(args.skeleton_candidate_id),
            rules=eval_rules,
        )
        if args.test_start and args.test_end:
            test_meta = build_eval_meta(
                args,
                phase=str(args.test_phase),
                start=str(args.test_start),
                end=str(args.test_end),
            )
            test_issue_eval = evaluate_issue_level(
                runtime=test_meta["runtime"],
                candidate_ids=test_meta["candidate_ids"],
                topk=int(test_meta["topk"]),
                back_weight=float(args.back_weight),
                score_device=str(args.score_device),
                front4_payload=test_meta["front4_payload"],
                skeleton_masks=test_meta["skeleton_masks"],
                static_features=test_meta["static_features"],
                skeleton_candidate_id=str(args.skeleton_candidate_id),
                rules=eval_rules,
            )
    payload = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "source_file": str(meta["runtime"]["source_file"]),
        "source_hash": meta["runtime"]["source_hash"],
        "base_report": str(meta["runtime"]["base_report"]),
        "train_period": {"phase": str(args.train_phase), "start": str(args.train_start), "end": str(args.train_end)},
        "test_period": {"phase": str(args.test_phase), "start": str(args.test_start), "end": str(args.test_end)}
        if args.test_start and args.test_end
        else None,
        "topk_levels": parse_topk_levels(str(args.topk_levels)),
        "rank_candidate_ids": meta["candidate_ids"],
        "skeleton_candidate_id": str(args.skeleton_candidate_id),
        "score_device": str(args.score_device),
        "back_weight": float(args.back_weight),
        "max_terms": int(args.max_terms),
        "atom_count": len(counter.atom_names or []),
        "atom_names": counter.atom_names or [],
        "issue_count": int(counter.issue_count),
        "positive_issue_count": int(counter.positive_issue_count),
        "structure_sample_count": int(counter.total_samples),
        "positive_structure_count": int(counter.positive_samples),
        "positive_structure_rate": round_float(counter.positive_samples / counter.total_samples if counter.total_samples else 0.0),
        "best_rules": best_rules,
        "rule_leaderboards": rule_leaderboards,
        "issue_level_eval": issue_eval,
        "test_issue_level_eval": test_issue_eval,
        "runtime_sec": round_float(time.perf_counter() - started, 3),
    }
    return payload, best_rules


def main() -> None:
    parser = argparse.ArgumentParser(description="Exact exhaustive miner for right-tail front4 structures inside the pre-draw candidate pool.")
    parser.add_argument("--source-file", default=str(DEFAULT_SOURCE_FILE))
    parser.add_argument("--base-report", default=str(DEFAULT_BASE_REPORT))
    parser.add_argument("--train-phase", default="train")
    parser.add_argument("--train-start", default="2025-01-01")
    parser.add_argument("--train-end", default="2025-12-31")
    parser.add_argument("--test-phase", default="test")
    parser.add_argument("--test-start", default=None)
    parser.add_argument("--test-end", default=None)
    parser.add_argument("--topk-levels", default="1,5,20,100,500")
    parser.add_argument("--rank-candidate-ids", default=DEFAULT_RANK_CANDIDATE_IDS)
    parser.add_argument("--skeleton-candidate-id", default="clean_release_adjusted")
    parser.add_argument("--back-weight", type=float, default=3.0)
    parser.add_argument("--score-device", choices=("cpu", "gpu"), default="gpu")
    parser.add_argument("--max-terms", type=int, choices=(1, 2, 3), default=2)
    parser.add_argument("--min-predicted", type=int, default=20)
    parser.add_argument("--min-tp", type=int, default=1)
    parser.add_argument("--keep-rule-limit", type=int, default=300)
    parser.add_argument("--issue-eval-limit", type=int, default=20)
    parser.add_argument("--progress-every", type=int, default=25)
    args = parser.parse_args()
    payload, rows = build_payload(args)
    outputs = write_outputs(payload, rows)
    print(json.dumps({"outputs": outputs, "runtime_sec": payload["runtime_sec"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
