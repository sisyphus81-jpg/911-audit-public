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

from scripts.run_candidate_pool_topk_ceiling_review import (
    OUTPUT_DIR as TOPK_OUTPUT_DIR,
    top_flat_indices,
    variant_total_scores,
)
from scripts.run_right_tail_gap_diagnostics import (
    OUTPUT_DIR,
    build_runtime,
    choose_right_tail_rows,
    read_jsonl,
    write_jsonl,
)
from scripts.run_strategy_review import DEFAULT_BASE_REPORT, STRATEGY_VARIANTS
from scripts.run_window_combo_feature_top3_exact import EPS, PAIR_ARRAY


def round_float(value: Any, digits: int = 6) -> float | None:
    if value is None:
        return None
    value = float(value)
    if not np.isfinite(value):
        return None
    return round(value, digits)


def numbers_mask(numbers: list[int]) -> np.uint64:
    mask = 0
    for number in numbers:
        mask |= 1 << (int(number) - 1)
    return np.uint64(mask)


def quantile_mask(values: np.ndarray, quantile: float) -> tuple[np.ndarray, float | None]:
    arr = np.asarray(values, dtype=np.float32)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return np.zeros(arr.shape, dtype=bool), None
    if float(np.max(finite)) - float(np.min(finite)) < 1.0e-9:
        return np.zeros(arr.shape, dtype=bool), round_float(float(np.max(finite)))
    threshold = float(np.quantile(finite, float(quantile)))
    return arr >= threshold, round_float(threshold)


def front_raw_log_scores(row_index: int, runtime: dict[str, Any]) -> np.ndarray:
    fronts = runtime["entity_selector"]["fronts"]
    number_scores = np.maximum(runtime["entity_cache"]["front_raw"][row_index], EPS)
    return (
        np.log(number_scores[fronts[:, 0] - 1])
        + np.log(number_scores[fronts[:, 1] - 1])
        + np.log(number_scores[fronts[:, 2] - 1])
        + np.log(number_scores[fronts[:, 3] - 1])
        + np.log(number_scores[fronts[:, 4] - 1])
    ).astype(np.float32)


def pair_log_weighted_scores(row_index: int, runtime: dict[str, Any], back_weight: float) -> np.ndarray:
    pair_scores = np.maximum(runtime["entity_cache"]["pair_raw"][row_index], EPS)
    return (float(back_weight) * np.log(pair_scores)).astype(np.float32)


def tail_mask_scores(
    *,
    row_index: int,
    variant: dict[str, Any],
    runtime: dict[str, Any],
) -> np.ndarray:
    front_count = runtime["entity_selector"]["fronts"].shape[0]
    output = np.zeros(front_count, dtype=np.float32)
    if not bool(variant["tail"]):
        return output
    if not bool(runtime["tail_flags"].get("front_tail_mask", False)):
        return output
    tail_masks = runtime["entity_selector"]["tail_masks"]
    return runtime["entity_cache"]["base_tail_front_mask_bonus"][row_index][tail_masks].astype(np.float32)


def hit_pattern(front: list[int], back: list[int], truth_front: list[int], truth_back: list[int]) -> str:
    front_hits = len(set(front) & set(truth_front))
    back_hits = len(set(back) & set(truth_back))
    return f"{front_hits}+{back_hits}"


def top_patterns_after_filter(
    *,
    scores: np.ndarray,
    kill_mask: np.ndarray,
    runtime: dict[str, Any],
    truth_front: list[int],
    truth_back: list[int],
    limit: int,
) -> dict[str, int]:
    filtered = np.where(kill_mask, -np.inf, scores)
    flat_indices = top_flat_indices(filtered, int(limit))
    pair_count = scores.shape[1]
    counter: Counter[str] = Counter()
    fronts = runtime["entity_selector"]["fronts"]
    for flat_index in flat_indices.tolist():
        front_index = int(flat_index // pair_count)
        pair_index = int(flat_index % pair_count)
        front = [int(value) for value in fronts[front_index].tolist()]
        back = [int(value) for value in PAIR_ARRAY[pair_index].tolist()]
        counter.update([hit_pattern(front, back, truth_front, truth_back)])
    return dict(counter.most_common())


def build_filter_masks(
    *,
    row_index: int,
    variant: dict[str, Any],
    runtime: dict[str, Any],
    near_front: list[int],
    back_weight: float,
    pair_quantile: float,
    tail_quantile: float,
    raw_quantile: float,
) -> dict[str, Any]:
    front_raw = front_raw_log_scores(row_index, runtime)
    pair_log = pair_log_weighted_scores(row_index, runtime, back_weight)
    tail_mask = tail_mask_scores(row_index=row_index, variant=variant, runtime=runtime)

    raw_high, raw_threshold = quantile_mask(front_raw, raw_quantile)
    pair_high, pair_threshold = quantile_mask(pair_log, pair_quantile)
    tail_high, tail_threshold = quantile_mask(tail_mask, tail_quantile)

    near_mask = numbers_mask(near_front)
    front_overlap = np.bitwise_count(runtime["front_masks"] & near_mask).astype(np.int8)
    front4_protected = front_overlap >= 4

    return {
        "front_raw": front_raw,
        "pair_log": pair_log,
        "tail_mask": tail_mask,
        "raw_high": raw_high,
        "pair_high": pair_high,
        "tail_high": tail_high,
        "front4_protected": front4_protected,
        "thresholds": {
            "raw_quantile": float(raw_quantile),
            "raw_threshold": raw_threshold,
            "pair_quantile": float(pair_quantile),
            "pair_threshold": pair_threshold,
            "tail_quantile": float(tail_quantile),
            "tail_threshold": tail_threshold,
        },
    }


def filter_variants(mask_payload: dict[str, Any]) -> dict[str, np.ndarray]:
    raw = mask_payload["raw_high"][:, None]
    pair = mask_payload["pair_high"][None, :]
    tail = mask_payload["tail_high"][:, None]
    protected = mask_payload["front4_protected"][:, None]
    any_spike = raw | pair | tail
    pair_or_tail = pair | tail
    return {
        "pair_high_anywhere": pair,
        "tail_high_anywhere": tail,
        "raw_high_anywhere": raw,
        "any_high_anywhere": any_spike,
        "pair_or_tail_high_anywhere": pair_or_tail,
        "outside_front4_all": ~protected,
        "outside_front4_any_high": (~protected) & any_spike,
        "outside_front4_pair_or_tail_high": (~protected) & pair_or_tail,
        "outside_front4_pair_high": (~protected) & pair,
        "outside_front4_tail_high": (~protected) & tail,
        "outside_front4_raw_high": (~protected) & raw,
        "outside_front4_or_pair_tail_high": (~protected) | pair_or_tail,
        "outside_front4_or_any_high": (~protected) | any_spike,
    }


def analyze_filter(
    *,
    name: str,
    kill_mask: np.ndarray,
    scores: np.ndarray,
    truth_front_index: int,
    truth_pair_index: int,
    truth_score: float,
    finite_mask: np.ndarray,
    top_pattern_limit: int,
    runtime: dict[str, Any],
    truth_front: list[int],
    truth_back: list[int],
) -> dict[str, Any]:
    truth_front_axis = 0 if kill_mask.shape[0] == 1 else int(truth_front_index)
    truth_pair_axis = 0 if kill_mask.shape[1] == 1 else int(truth_pair_index)
    truth_killed = bool(kill_mask[truth_front_axis, truth_pair_axis])
    above_truth = scores > truth_score
    killed_above = int(np.count_nonzero(above_truth & kill_mask))
    remaining_above = int(np.count_nonzero(above_truth & (~kill_mask)))
    killed_total = int(np.count_nonzero(finite_mask & kill_mask))
    finite_total = int(np.count_nonzero(finite_mask))
    if truth_killed:
        filtered_rank = None
        top_patterns = {}
    else:
        filtered_rank = remaining_above + 1
        top_patterns = top_patterns_after_filter(
            scores=scores,
            kill_mask=kill_mask,
            runtime=runtime,
            truth_front=truth_front,
            truth_back=truth_back,
            limit=top_pattern_limit,
        )
    return {
        "filter_id": name,
        "truth_killed": truth_killed,
        "filtered_truth_rank": filtered_rank,
        "killed_above_truth": killed_above,
        "remaining_above_truth": remaining_above,
        "killed_total": killed_total,
        "finite_total": finite_total,
        "killed_total_share": round_float(killed_total / float(finite_total), 9) if finite_total else None,
        "top_patterns_after_filter": top_patterns,
    }


def analyze_issue_line(
    *,
    selected: dict[str, Any],
    candidate_id: str,
    line_role: str,
    runtime: dict[str, Any],
    variant_by_id: dict[str, dict[str, Any]],
    back_weight: float,
    pair_quantile: float,
    tail_quantile: float,
    raw_quantile: float,
    top_pattern_limit: int,
) -> dict[str, Any] | None:
    near_row = selected["near_row"]
    issue_id = str(selected["issue_id"])
    row_index = runtime["issue_index_by_id"][issue_id]
    variant = variant_by_id.get(candidate_id)
    if variant is None:
        return None
    truth_front = [int(value) for value in near_row["truth_front"]]
    truth_back = [int(value) for value in near_row["truth_back"]]
    truth_front_index = runtime["front_index_by_ticket"].get(tuple(truth_front))
    truth_pair_index = runtime["pair_index_by_ticket"].get(tuple(truth_back))
    if truth_front_index is None or truth_pair_index is None:
        return None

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
    truth_score = float(scores[int(truth_front_index), int(truth_pair_index)])
    if not np.isfinite(truth_score):
        return None
    finite_mask = np.isfinite(scores)
    baseline_rank = int(np.count_nonzero(scores > truth_score)) + 1
    baseline_patterns = top_patterns_after_filter(
        scores=scores,
        kill_mask=np.zeros(scores.shape, dtype=bool),
        runtime=runtime,
        truth_front=truth_front,
        truth_back=truth_back,
        limit=top_pattern_limit,
    )

    mask_payload = build_filter_masks(
        row_index=row_index,
        variant=variant,
        runtime=runtime,
        near_front=[int(value) for value in near_row["ticket_front"]],
        back_weight=float(back_weight),
        pair_quantile=float(pair_quantile),
        tail_quantile=float(tail_quantile),
        raw_quantile=float(raw_quantile),
    )
    masks = filter_variants(mask_payload)
    filter_results = [
        analyze_filter(
            name=name,
            kill_mask=kill_mask,
            scores=scores,
            truth_front_index=int(truth_front_index),
            truth_pair_index=int(truth_pair_index),
            truth_score=truth_score,
            finite_mask=finite_mask,
            top_pattern_limit=top_pattern_limit,
            runtime=runtime,
            truth_front=truth_front,
            truth_back=truth_back,
        )
        for name, kill_mask in masks.items()
    ]
    near_mask = numbers_mask([int(value) for value in near_row["ticket_front"]])
    truth_front_mask = numbers_mask(truth_front)
    front_overlap = int(int(near_mask & truth_front_mask).bit_count())

    return {
        "issue_id": issue_id,
        "draw_date": selected["draw_date"],
        "line_role": line_role,
        "candidate_id": candidate_id,
        "near_front": near_row["ticket_front"],
        "truth_front": truth_front,
        "truth_back": truth_back,
        "near_truth_front_overlap": front_overlap,
        "truth_score": round_float(truth_score),
        "baseline_truth_rank": baseline_rank,
        "baseline_truth_rank_percentile": round_float(baseline_rank / float(np.count_nonzero(finite_mask)), 9),
        "baseline_top_patterns": baseline_patterns,
        "thresholds": mask_payload["thresholds"],
        "truth_component_flags": {
            "raw_high": bool(mask_payload["raw_high"][int(truth_front_index)]),
            "tail_high": bool(mask_payload["tail_high"][int(truth_front_index)]),
            "pair_high": bool(mask_payload["pair_high"][int(truth_pair_index)]),
            "front4_protected": bool(mask_payload["front4_protected"][int(truth_front_index)]),
        },
        "filter_results": filter_results,
    }


def read_best_rank_rows(path: Path) -> dict[str, dict[str, Any]]:
    return {str(row["issue_id"]): row for row in read_jsonl(path)}


def summarize_filters(issue_lines: list[dict[str, Any]]) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    baseline_ranks: dict[tuple[str, str, str], int] = {}
    for line in issue_lines:
        key = (line["issue_id"], line["line_role"], line["candidate_id"])
        baseline_ranks[key] = int(line["baseline_truth_rank"])
        for result in line["filter_results"]:
            item = dict(result)
            item["baseline_truth_rank"] = int(line["baseline_truth_rank"])
            grouped[str(result["filter_id"])].append(item)

    summary: dict[str, Any] = {}
    for filter_id, rows in sorted(grouped.items()):
        survived = [row for row in rows if not bool(row["truth_killed"]) and row["filtered_truth_rank"] is not None]
        killed = [row for row in rows if bool(row["truth_killed"])]
        improvements = [
            int(row["baseline_truth_rank"]) - int(row["filtered_truth_rank"])
            for row in survived
        ]
        ranks = [int(row["filtered_truth_rank"]) for row in survived]
        summary[filter_id] = {
            "line_count": len(rows),
            "truth_survived_count": len(survived),
            "truth_killed_count": len(killed),
            "improved_count": sum(1 for value in improvements if value > 0),
            "top1000_count": sum(1 for rank in ranks if rank <= 1000),
            "top5000_count": sum(1 for rank in ranks if rank <= 5000),
            "top10000_count": sum(1 for rank in ranks if rank <= 10000),
            "median_filtered_rank": round_float(np.median(ranks)) if ranks else None,
            "avg_filtered_rank": round_float(np.mean(ranks)) if ranks else None,
            "median_rank_improvement": round_float(np.median(improvements)) if improvements else None,
            "avg_rank_improvement": round_float(np.mean(improvements)) if improvements else None,
            "avg_killed_total_share": round_float(np.mean([row["killed_total_share"] for row in rows if row["killed_total_share"] is not None]))
            if rows
            else None,
        }
    return summary


def build_payload(args: argparse.Namespace) -> dict[str, Any]:
    runtime = build_runtime(args)
    issue_rows = read_jsonl(Path(args.issue_rows))
    best_rank_by_issue = read_best_rank_rows(Path(args.best_rank_rows))
    issue_filter = None
    if args.issues:
        issue_filter = {item.strip() for item in str(args.issues).split(",") if item.strip()}
    selected_rows = choose_right_tail_rows(issue_rows, issue_filter)
    variant_by_id = {str(item["candidate_id"]): item for item in STRATEGY_VARIANTS}
    line_roles = [item.strip() for item in str(args.line_roles).split(",") if item.strip()]

    issue_lines: list[dict[str, Any]] = []
    for selected in selected_rows:
        candidates: list[tuple[str, str]] = []
        if "near" in line_roles:
            candidates.append(("near", str(selected["near_row"]["candidate_id"])))
        if "best_truth" in line_roles:
            best = best_rank_by_issue.get(str(selected["issue_id"]))
            if best and best.get("best_candidate_id"):
                candidates.append(("best_truth", str(best["best_candidate_id"])))
        seen: set[tuple[str, str]] = set()
        for role, candidate_id in candidates:
            key = (role, candidate_id)
            if key in seen:
                continue
            seen.add(key)
            line = analyze_issue_line(
                selected=selected,
                candidate_id=candidate_id,
                line_role=role,
                runtime=runtime,
                variant_by_id=variant_by_id,
                back_weight=float(args.back_weight),
                pair_quantile=float(args.pair_quantile),
                tail_quantile=float(args.tail_quantile),
                raw_quantile=float(args.raw_quantile),
                top_pattern_limit=int(args.top_pattern_limit),
            )
            if line is not None:
                issue_lines.append(line)

    return {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "source_file": str(runtime["source_file"]),
        "source_hash": runtime["source_hash"],
        "base_report": str(runtime["base_report"]),
        "period": {
            "phase": str(args.phase),
            "start": str(args.start),
            "end": str(args.end),
        },
        "selection_rule": "diagnostic hard filters on high pair/tail/raw score components, with and without front4 skeleton protection",
        "line_roles": line_roles,
        "quantiles": {
            "pair": float(args.pair_quantile),
            "tail": float(args.tail_quantile),
            "raw": float(args.raw_quantile),
        },
        "issue_line_count": len(issue_lines),
        "filter_summary": summarize_filters(issue_lines),
        "issue_lines": issue_lines,
    }


def markdown_report(payload: dict[str, Any]) -> str:
    lines = [
        "# Left-Tail Hard Filter Experiment",
        "",
        f"- created_at: {payload['created_at']}",
        f"- period: {payload['period']['phase']} {payload['period']['start']} ~ {payload['period']['end']}",
        f"- line_roles: {payload['line_roles']}",
        f"- quantiles: {payload['quantiles']}",
        f"- issue_line_count: {payload['issue_line_count']}",
        f"- selection_rule: {payload['selection_rule']}",
        "",
        "## Filter Summary",
        "",
        "| filter | survived | killed | top1000 | top5000 | median_rank | avg_rank | median_improve | killed_share |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for filter_id, row in sorted(payload["filter_summary"].items()):
        lines.append(
            f"| {filter_id} | {row['truth_survived_count']} | {row['truth_killed_count']} | "
            f"{row['top1000_count']} | {row['top5000_count']} | {row['median_filtered_rank']} | "
            f"{row['avg_filtered_rank']} | {row['median_rank_improvement']} | {row['avg_killed_total_share']} |"
        )
    lines.extend(
        [
            "",
            "## Issue Lines",
            "",
            "| issue | role | line | baseline_rank | truth_flags | best_filters |",
            "|---|---|---|---:|---|---|",
        ]
    )
    for line in payload["issue_lines"]:
        safe_results = [
            row for row in line["filter_results"]
            if not row["truth_killed"] and row["filtered_truth_rank"] is not None
        ]
        safe_results.sort(key=lambda row: int(row["filtered_truth_rank"]))
        best_filters = ", ".join(
            f"{row['filter_id']}={row['filtered_truth_rank']}" for row in safe_results[:3]
        )
        lines.append(
            f"| {line['issue_id']} | {line['line_role']} | {line['candidate_id']} | "
            f"{line['baseline_truth_rank']} | {line['truth_component_flags']} | {best_filters} |"
        )
    lines.extend(
        [
            "",
            "## Reading",
            "",
            "- *_anywhere filters are aggressive hard kills and may kill the truth ticket.",
            "- outside_front4_* filters protect tickets sharing at least 4 front-zone numbers with the current near-hit skeleton.",
            "- outside_front4_all is an upper-bound skeleton-only filter, not a production rule by itself.",
            "- A filter is only promotable if it moves truth ranks forward while killing zero right-tail truth tickets in broader history.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment with hard filters against left-tail high-score blockers.")
    parser.add_argument("--source-file", default=None)
    parser.add_argument("--base-report", default=str(DEFAULT_BASE_REPORT))
    parser.add_argument("--phase", default="validation")
    parser.add_argument("--start", default="2026-01-01")
    parser.add_argument("--end", default="2026-12-31")
    parser.add_argument("--back-weight", type=float, default=3.0)
    parser.add_argument("--pair-quantile", type=float, default=0.80)
    parser.add_argument("--tail-quantile", type=float, default=0.80)
    parser.add_argument("--raw-quantile", type=float, default=0.80)
    parser.add_argument("--top-pattern-limit", type=int, default=5000)
    parser.add_argument("--line-roles", default="near,best_truth")
    parser.add_argument("--issues", default="")
    parser.add_argument("--issue-rows", default=str(TOPK_OUTPUT_DIR / "candidate_pool_topk_issue_rows_latest.jsonl"))
    parser.add_argument("--best-rank-rows", default=str(TOPK_OUTPUT_DIR / "candidate_pool_truth_best_rank_rows_latest.jsonl"))
    args = parser.parse_args()

    payload = build_payload(args)
    run_dir = OUTPUT_DIR / ("left_tail_hard_filter_experiment_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
    run_dir.mkdir(parents=True, exist_ok=True)
    json_path = run_dir / "left_tail_hard_filter_experiment.json"
    md_path = run_dir / "left_tail_hard_filter_experiment.md"
    issue_rows_path = run_dir / "left_tail_hard_filter_issue_rows.jsonl"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(markdown_report(payload), encoding="utf-8")
    write_jsonl(issue_rows_path, payload["issue_lines"])

    latest_json = OUTPUT_DIR / "left_tail_hard_filter_experiment_latest.json"
    latest_md = OUTPUT_DIR / "left_tail_hard_filter_experiment_latest.md"
    latest_issue_rows = OUTPUT_DIR / "left_tail_hard_filter_issue_rows_latest.jsonl"
    latest_json.write_text(json_path.read_text(encoding="utf-8"), encoding="utf-8")
    latest_md.write_text(md_path.read_text(encoding="utf-8"), encoding="utf-8")
    latest_issue_rows.write_text(issue_rows_path.read_text(encoding="utf-8"), encoding="utf-8")

    print(
        json.dumps(
            {
                "latest_json": str(latest_json),
                "latest_md": str(latest_md),
                "latest_issue_rows": str(latest_issue_rows),
                "issue_line_count": payload["issue_line_count"],
                "filter_summary": payload["filter_summary"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
