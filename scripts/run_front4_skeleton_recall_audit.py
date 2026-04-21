from __future__ import annotations

import argparse
import itertools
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
from scripts.run_right_tail_gap_diagnostics import (
    OUTPUT_DIR,
    build_runtime,
    choose_right_tail_rows,
    read_jsonl,
    write_jsonl,
)
from scripts.run_strategy_review import DEFAULT_BASE_REPORT, STRATEGY_VARIANTS
from scripts.run_window_combo_feature_top3_exact import EPS


SUPPORT_WINDOWS = (500, 2000, 5000, 10000)


def round_float(value: Any, digits: int = 6) -> float | None:
    if value is None:
        return None
    value = float(value)
    if not np.isfinite(value):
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


def tail_mask(numbers: list[int] | tuple[int, ...]) -> int:
    mask = 0
    for value in numbers:
        mask |= 1 << (int(value) % 10)
    return int(mask)


def bit_run_len_10(mask: int) -> int:
    digits = [digit for digit in range(10) if int(mask) & (1 << digit)]
    if not digits:
        return 0
    best = 1
    current = 1
    for prev, digit in zip(digits, digits[1:]):
        if digit == prev + 1:
            current += 1
        else:
            best = max(best, current)
            current = 1
    return max(best, current)


def bit_group_count_10(mask: int) -> int:
    digits = [digit for digit in range(10) if int(mask) & (1 << digit)]
    if not digits:
        return 0
    groups = 1
    for prev, digit in zip(digits, digits[1:]):
        if digit != prev + 1:
            groups += 1
    return groups


def build_front4_index(fronts: np.ndarray) -> dict[str, Any]:
    skeletons = np.array(list(itertools.combinations(range(1, 36), 4)), dtype=np.int16)
    skeleton_index = {tuple(int(value) for value in row.tolist()): int(index) for index, row in enumerate(skeletons)}
    front_to_skeleton_ids = np.empty((fronts.shape[0], 5), dtype=np.int32)
    for front_index, front in enumerate(fronts.tolist()):
        for sub_index, skeleton in enumerate(itertools.combinations([int(value) for value in front], 4)):
            front_to_skeleton_ids[front_index, sub_index] = skeleton_index[tuple(skeleton)]
    tail_masks = np.array([tail_mask(tuple(row.tolist())) for row in skeletons], dtype=np.uint16)
    return {
        "skeletons": skeletons,
        "skeleton_index": skeleton_index,
        "front_to_skeleton_ids": front_to_skeleton_ids,
        "tail_masks": tail_masks,
        "tail_digit_count": np.array([int(int(mask).bit_count()) for mask in tail_masks], dtype=np.int8),
        "tail_run_len": np.array([bit_run_len_10(int(mask)) for mask in tail_masks], dtype=np.int8),
        "tail_group_count": np.array([bit_group_count_10(int(mask)) for mask in tail_masks], dtype=np.int8),
        "entity_run_len": np.array([max_run_len(tuple(row.tolist())) for row in skeletons], dtype=np.int8),
        "entity_group_count": np.array([group_count(tuple(row.tolist())) for row in skeletons], dtype=np.int8),
    }


def variant_front_scores(row_index: int, variant: dict[str, Any], runtime: dict[str, Any]) -> np.ndarray:
    entity_selector = runtime["entity_selector"]
    entity_cache = runtime["entity_cache"]
    aux_cache = runtime["aux_cache"]
    fronts = entity_selector["fronts"]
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
        if runtime["tail_flags"].get("front_tail_len", False):
            front_bonus += entity_cache["base_tail_front_len_bonus"][row_index][
                entity_selector["front_tail_len_by_front"]
            ]
        if runtime["tail_flags"].get("front_tail_mask", False):
            front_bonus += entity_cache["base_tail_front_mask_bonus"][row_index][entity_selector["tail_masks"]]
    if bool(variant["entity"]):
        if runtime["entity_flags"].get("front_entity_run_len", False):
            front_bonus += entity_cache["front_entity_len_bonus"][row_index][entity_selector["front_entity_len"]]
        if runtime["entity_flags"].get("front_entity_run_pattern", False):
            front_bonus += entity_cache["front_entity_pattern_bonus"][row_index][
                entity_selector["front_entity_pattern_id"]
            ]
        if runtime["entity_flags"].get("front_entity_group_count", False):
            front_bonus += entity_cache["front_entity_group_bonus"][row_index][
                entity_selector["front_entity_group_count"]
            ]
    for key in variant["clean_front"]:
        mask = aux_cache[f"front_{key}_mask"][row_index]
        clean_count = (5 - np.bitwise_count(runtime["front_masks"] & mask).astype(np.int16)).astype(np.int8)
        front_bonus += aux_cache[f"front_clean_{key}_bonus"][row_index][clean_count]
    for key in variant["repeat_front"]:
        mask = aux_cache[f"front_{key}_mask"][row_index]
        repeat_count = np.bitwise_count(runtime["front_masks"] & mask).astype(np.int8)
        front_bonus += aux_cache[f"front_repeat_{key}_bonus"][row_index][repeat_count]
    return (front_log_scores + front_bonus).astype(np.float32)


def raw4_scores(row_index: int, skeletons: np.ndarray, runtime: dict[str, Any]) -> np.ndarray:
    number_scores = np.maximum(runtime["entity_cache"]["front_raw"][row_index], EPS)
    return (
        np.log(number_scores[skeletons[:, 0] - 1])
        + np.log(number_scores[skeletons[:, 1] - 1])
        + np.log(number_scores[skeletons[:, 2] - 1])
        + np.log(number_scores[skeletons[:, 3] - 1])
    ).astype(np.float32)


def aggregate_front5_to_front4(
    front_scores: np.ndarray,
    front_to_skeleton_ids: np.ndarray,
    skeleton_count: int,
) -> dict[str, Any]:
    max_scores = np.full(skeleton_count, -np.inf, dtype=np.float32)
    for sub_index in range(front_to_skeleton_ids.shape[1]):
        np.maximum.at(max_scores, front_to_skeleton_ids[:, sub_index], front_scores)

    finite = np.isfinite(front_scores)
    finite_count = int(np.count_nonzero(finite))
    support_counts: dict[int, np.ndarray] = {}
    for window in SUPPORT_WINDOWS:
        limit = min(int(window), finite_count)
        counts = np.zeros(skeleton_count, dtype=np.int16)
        if limit > 0:
            finite_indices = np.flatnonzero(finite)
            if limit >= finite_indices.size:
                top_indices = finite_indices[np.argsort(front_scores[finite_indices])[::-1]]
            else:
                partition_indices = finite_indices[np.argpartition(front_scores[finite_indices], -limit)[-limit:]]
                top_indices = partition_indices[np.argsort(front_scores[partition_indices])[::-1]]
            top_skeleton_ids = front_to_skeleton_ids[top_indices].reshape(-1)
            counts = np.bincount(top_skeleton_ids, minlength=skeleton_count).astype(np.int16)
        support_counts[int(window)] = counts
    return {"max_ext": max_scores, "support_counts": support_counts}


def rank_desc(values: np.ndarray, item_id: int) -> int:
    value = float(values[int(item_id)])
    if not np.isfinite(value):
        return int(np.count_nonzero(np.isfinite(values))) + 1
    return int(np.count_nonzero(values > value)) + 1


def rank_pair_desc(primary: np.ndarray, secondary: np.ndarray, item_id: int) -> int:
    item_id = int(item_id)
    p = int(primary[item_id])
    s = float(secondary[item_id])
    better = (primary > p) | ((primary == p) & (secondary > s))
    return int(np.count_nonzero(better)) + 1


def true_skeleton_ids(truth_front: list[int], skeleton_index: dict[tuple[int, ...], int]) -> list[int]:
    return [
        int(skeleton_index[tuple(int(value) for value in skeleton)])
        for skeleton in itertools.combinations(sorted(int(value) for value in truth_front), 4)
    ]


def best_true_skeleton_row(
    *,
    method_id: str,
    values: np.ndarray,
    support_primary: np.ndarray | None,
    max_scores: np.ndarray,
    skeleton_ids: list[int],
    skeleton_payload: dict[str, Any],
) -> dict[str, Any]:
    candidates: list[dict[str, Any]] = []
    for skeleton_id in skeleton_ids:
        if support_primary is None:
            rank = rank_desc(values, skeleton_id)
            primary_value = round_float(values[skeleton_id])
            support_value = None
        else:
            rank = rank_pair_desc(support_primary, max_scores, skeleton_id)
            primary_value = int(support_primary[skeleton_id])
            support_value = int(support_primary[skeleton_id])
        candidates.append(
            {
                "skeleton_id": int(skeleton_id),
                "rank": int(rank),
                "primary_value": primary_value,
                "support_value": support_value,
                "max_ext_score": round_float(max_scores[skeleton_id]),
            }
        )
    best = min(candidates, key=lambda row: (int(row["rank"]), -float(row["max_ext_score"] or -999.0)))
    skeleton = [int(value) for value in skeleton_payload["skeletons"][best["skeleton_id"]].tolist()]
    return {
        "method_id": method_id,
        "best_true_front4_rank": int(best["rank"]),
        "best_true_front4": skeleton,
        "best_true_front4_id": int(best["skeleton_id"]),
        "primary_value": best["primary_value"],
        "support_value": best["support_value"],
        "max_ext_score": best["max_ext_score"],
        "true_front4_ranks": [int(row["rank"]) for row in sorted(candidates, key=lambda item: item["rank"])],
        "tail_digit_count": int(skeleton_payload["tail_digit_count"][best["skeleton_id"]]),
        "tail_run_len": int(skeleton_payload["tail_run_len"][best["skeleton_id"]]),
        "tail_group_count": int(skeleton_payload["tail_group_count"][best["skeleton_id"]]),
        "entity_run_len": int(skeleton_payload["entity_run_len"][best["skeleton_id"]]),
        "entity_group_count": int(skeleton_payload["entity_group_count"][best["skeleton_id"]]),
    }


def summarize_ranks(rows: list[dict[str, Any]]) -> dict[str, Any]:
    ranks = [int(row["best_true_front4_rank"]) for row in rows]
    if not ranks:
        return {
            "issue_count": 0,
            "top50": 0,
            "top100": 0,
            "top500": 0,
            "top1000": 0,
            "top5000": 0,
            "top10000": 0,
            "median_rank": None,
            "avg_rank": None,
        }
    arr = np.asarray(ranks, dtype=np.int64)
    return {
        "issue_count": len(ranks),
        "top50": int(np.count_nonzero(arr <= 50)),
        "top100": int(np.count_nonzero(arr <= 100)),
        "top500": int(np.count_nonzero(arr <= 500)),
        "top1000": int(np.count_nonzero(arr <= 1000)),
        "top5000": int(np.count_nonzero(arr <= 5000)),
        "top10000": int(np.count_nonzero(arr <= 10000)),
        "median_rank": round_float(float(np.median(arr)), 3),
        "avg_rank": round_float(float(np.mean(arr)), 3),
        "worst_rank": int(np.max(arr)),
        "best_rank": int(np.min(arr)),
    }


def build_payload(args: argparse.Namespace) -> dict[str, Any]:
    runtime = build_runtime(args)
    fronts = runtime["entity_selector"]["fronts"]
    skeleton_payload = build_front4_index(fronts)
    skeletons = skeleton_payload["skeletons"]
    skeleton_count = int(skeletons.shape[0])
    front_to_skeleton_ids = skeleton_payload["front_to_skeleton_ids"]
    variant_by_id = {str(item["candidate_id"]): item for item in STRATEGY_VARIANTS}
    requested = [item.strip() for item in str(args.candidate_ids).split(",") if item.strip()]
    candidate_ids = requested if requested else list(variant_by_id)
    missing = [candidate_id for candidate_id in candidate_ids if candidate_id not in variant_by_id]
    if missing:
        raise SystemExit(f"Unknown candidate_ids: {missing}")

    issue_rows = read_jsonl(Path(args.issue_rows))
    right_tail_rows = choose_right_tail_rows(issue_rows, None)
    right_tail_issue_ids = {str(row["issue_id"]) for row in right_tail_rows}

    issue_detail_rows: list[dict[str, Any]] = []
    method_groups: defaultdict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    right_tail_signature_rows: list[dict[str, Any]] = []

    issue_ids = [str(value) for value in runtime["entity_cache"]["issue_ids"].tolist()]
    draw_dates = [str(value) for value in runtime["entity_cache"]["draw_date_strs"].tolist()]
    truth_fronts = runtime["entity_cache"]["truth_fronts"]

    for row_index, issue_id in enumerate(issue_ids):
        draw_date = draw_dates[row_index]
        truth_front = [int(value) for value in truth_fronts[row_index].tolist()]
        skeleton_ids = true_skeleton_ids(truth_front, skeleton_payload["skeleton_index"])
        raw4 = raw4_scores(row_index, skeletons, runtime)
        raw4_best = best_true_skeleton_row(
            method_id="raw4_direct",
            values=raw4,
            support_primary=None,
            max_scores=raw4,
            skeleton_ids=skeleton_ids,
            skeleton_payload=skeleton_payload,
        )
        for candidate_id in candidate_ids:
            variant = variant_by_id[candidate_id]
            front_scores = variant_front_scores(row_index, variant, runtime)
            agg = aggregate_front5_to_front4(front_scores, front_to_skeleton_ids, skeleton_count)
            max_scores = agg["max_ext"]
            methods: list[dict[str, Any]] = [
                best_true_skeleton_row(
                    method_id="max_ext",
                    values=max_scores,
                    support_primary=None,
                    max_scores=max_scores,
                    skeleton_ids=skeleton_ids,
                    skeleton_payload=skeleton_payload,
                ),
                raw4_best,
            ]
            for window, counts in agg["support_counts"].items():
                methods.append(
                    best_true_skeleton_row(
                        method_id=f"support_top{window}",
                        values=max_scores,
                        support_primary=counts,
                        max_scores=max_scores,
                        skeleton_ids=skeleton_ids,
                        skeleton_payload=skeleton_payload,
                    )
                )
            for method in methods:
                row = {
                    "phase": str(args.phase),
                    "issue_id": issue_id,
                    "draw_date": draw_date,
                    "candidate_id": candidate_id,
                    "is_right_tail_sample": issue_id in right_tail_issue_ids,
                    "truth_front": truth_front,
                    **method,
                }
                issue_detail_rows.append(row)
                method_groups[(candidate_id, str(method["method_id"]), "all")].append(row)
                if issue_id in right_tail_issue_ids:
                    method_groups[(candidate_id, str(method["method_id"]), "right_tail")].append(row)

    summaries: list[dict[str, Any]] = []
    for candidate_id in candidate_ids:
        for method_id in ["max_ext", "raw4_direct", *[f"support_top{window}" for window in SUPPORT_WINDOWS]]:
            all_summary = summarize_ranks(method_groups[(candidate_id, method_id, "all")])
            right_tail_summary = summarize_ranks(method_groups[(candidate_id, method_id, "right_tail")])
            summaries.append(
                {
                    "candidate_id": candidate_id,
                    "method_id": method_id,
                    "all_issues": all_summary,
                    "right_tail_samples": right_tail_summary,
                }
            )

    best_right_tail = max(
        summaries,
        key=lambda row: (
            int(row["right_tail_samples"]["top1000"]),
            int(row["right_tail_samples"]["top5000"]),
            int(row["right_tail_samples"]["top10000"]),
            -float(row["right_tail_samples"]["median_rank"] or 999999999.0),
            -float(row["right_tail_samples"]["avg_rank"] or 999999999.0),
        ),
    )
    best_key = (str(best_right_tail["candidate_id"]), str(best_right_tail["method_id"]), "right_tail")
    for row in method_groups[best_key]:
        right_tail_signature_rows.append(row)

    signature_counts = {
        "tail_digit_count": dict(Counter(str(row["tail_digit_count"]) for row in right_tail_signature_rows)),
        "tail_run_len": dict(Counter(str(row["tail_run_len"]) for row in right_tail_signature_rows)),
        "tail_group_count": dict(Counter(str(row["tail_group_count"]) for row in right_tail_signature_rows)),
        "entity_run_len": dict(Counter(str(row["entity_run_len"]) for row in right_tail_signature_rows)),
        "entity_group_count": dict(Counter(str(row["entity_group_count"]) for row in right_tail_signature_rows)),
    }

    return {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "source_file": str(runtime["source_file"]),
        "source_hash": runtime["source_hash"],
        "base_report": str(runtime["base_report"]),
        "period": {"phase": str(args.phase), "start": str(args.start), "end": str(args.end)},
        "base_window_keys": runtime["base_window_keys"],
        "base_tail_feature_keys": runtime["base_tail_feature_keys"],
        "base_entity_feature_keys": runtime["base_entity_feature_keys"],
        "candidate_ids": candidate_ids,
        "method_ids": ["max_ext", "raw4_direct", *[f"support_top{window}" for window in SUPPORT_WINDOWS]],
        "front4_space_count": skeleton_count,
        "front5_space_count": int(fronts.shape[0]),
        "right_tail_issue_ids": sorted(right_tail_issue_ids),
        "summary_rows": summaries,
        "best_right_tail_config": {
            "candidate_id": str(best_right_tail["candidate_id"]),
            "method_id": str(best_right_tail["method_id"]),
            "right_tail_samples": best_right_tail["right_tail_samples"],
            "all_issues": best_right_tail["all_issues"],
        },
        "right_tail_signature_counts_for_best_config": signature_counts,
        "right_tail_signature_rows_for_best_config": right_tail_signature_rows,
        "issue_detail_rows": issue_detail_rows,
    }


def markdown_report(payload: dict[str, Any]) -> str:
    lines = [
        "# Front4 Skeleton Recall Audit",
        "",
        f"- created_at: {payload['created_at']}",
        f"- period: {payload['period']['phase']} {payload['period']['start']} ~ {payload['period']['end']}",
        f"- front4_space_count: {payload['front4_space_count']}",
        f"- front5_space_count: {payload['front5_space_count']}",
        f"- right_tail_issue_ids: {payload['right_tail_issue_ids']}",
        "",
        "## Best Right-Tail Config",
        "",
        f"- candidate_id: {payload['best_right_tail_config']['candidate_id']}",
        f"- method_id: {payload['best_right_tail_config']['method_id']}",
        f"- right_tail_samples: {payload['best_right_tail_config']['right_tail_samples']}",
        f"- all_issues: {payload['best_right_tail_config']['all_issues']}",
        "",
        "## Candidate / Method Summary",
        "",
        "| candidate | method | all top1000 | all top5000 | all median | right top1000 | right top5000 | right median | right worst |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in sorted(
        payload["summary_rows"],
        key=lambda item: (
            -int(item["right_tail_samples"]["top1000"]),
            -int(item["right_tail_samples"]["top5000"]),
            float(item["right_tail_samples"]["median_rank"] or 999999.0),
            str(item["candidate_id"]),
            str(item["method_id"]),
        ),
    ):
        all_issues = row["all_issues"]
        right = row["right_tail_samples"]
        lines.append(
            f"| {row['candidate_id']} | {row['method_id']} | {all_issues['top1000']} | "
            f"{all_issues['top5000']} | {all_issues['median_rank']} | {right['top1000']} | "
            f"{right['top5000']} | {right['median_rank']} | {right.get('worst_rank')} |"
        )
    lines.extend(
        [
            "",
            "## Right-Tail Best-Config Skeleton Rows",
            "",
            "| issue | candidate | method | rank | truth_front | best_front4 | tail_run | tail_groups | entity_run | entity_groups | support | max_ext |",
            "|---|---|---|---:|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in payload["right_tail_signature_rows_for_best_config"]:
        lines.append(
            f"| {row['issue_id']} | {row['candidate_id']} | {row['method_id']} | "
            f"{row['best_true_front4_rank']} | {row['truth_front']} | {row['best_true_front4']} | "
            f"{row['tail_run_len']} | {row['tail_group_count']} | {row['entity_run_len']} | "
            f"{row['entity_group_count']} | {row['support_value']} | {row['max_ext_score']} |"
        )
    lines.extend(
        [
            "",
            "## Best-Config Signature Counts",
            "",
        ]
    )
    for key, value in payload["right_tail_signature_counts_for_best_config"].items():
        lines.append(f"- {key}: {value}")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit whether true front4 skeletons are visible before draw.")
    parser.add_argument("--source-file", default=None)
    parser.add_argument("--base-report", default=str(DEFAULT_BASE_REPORT))
    parser.add_argument("--phase", default="validation")
    parser.add_argument("--start", default="2026-01-01")
    parser.add_argument("--end", default="2026-12-31")
    parser.add_argument("--back-weight", type=float, default=3.0)
    parser.add_argument("--candidate-ids", default=",".join(str(item["candidate_id"]) for item in STRATEGY_VARIANTS))
    parser.add_argument("--issue-rows", default=str(TOPK_OUTPUT_DIR / "candidate_pool_topk_issue_rows_latest.jsonl"))
    args = parser.parse_args()

    payload = build_payload(args)
    run_dir = OUTPUT_DIR / ("front4_skeleton_recall_audit_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
    run_dir.mkdir(parents=True, exist_ok=True)
    json_path = run_dir / "front4_skeleton_recall_audit.json"
    md_path = run_dir / "front4_skeleton_recall_audit.md"
    rows_path = run_dir / "front4_skeleton_recall_issue_rows.jsonl"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(markdown_report(payload), encoding="utf-8")
    write_jsonl(rows_path, payload["issue_detail_rows"])

    latest_json = OUTPUT_DIR / "front4_skeleton_recall_audit_latest.json"
    latest_md = OUTPUT_DIR / "front4_skeleton_recall_audit_latest.md"
    latest_rows = OUTPUT_DIR / "front4_skeleton_recall_issue_rows_latest.jsonl"
    latest_json.write_text(json_path.read_text(encoding="utf-8"), encoding="utf-8")
    latest_md.write_text(md_path.read_text(encoding="utf-8"), encoding="utf-8")
    latest_rows.write_text(rows_path.read_text(encoding="utf-8"), encoding="utf-8")

    print(
        json.dumps(
            {
                "latest_json": str(latest_json),
                "latest_md": str(latest_md),
                "latest_rows": str(latest_rows),
                "best_right_tail_config": payload["best_right_tail_config"],
                "signature_counts": payload["right_tail_signature_counts_for_best_config"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
