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
from scripts.run_front_swap_underestimate_review import (
    FRONT_COMPONENT_KEYS,
    component_delta,
    front_swap_rows,
    positive_deltas,
    rank_lookup,
)
from scripts.run_right_tail_gap_diagnostics import (
    OUTPUT_DIR,
    build_runtime,
    choose_right_tail_rows,
    list_diff,
    read_jsonl,
    write_jsonl,
)
from scripts.run_strategy_review import DEFAULT_BASE_REPORT, STRATEGY_VARIANTS


def round_float(value: Any, digits: int = 6) -> float | None:
    if value is None:
        return None
    value = float(value)
    if not np.isfinite(value):
        return None
    return round(value, digits)


def label_blocker(
    *,
    blocker: dict[str, Any],
    truth_row: dict[str, Any],
    truth_front: list[int],
    near_front: list[int],
    truth_add_number: int,
    wrong_remove_number: int,
) -> tuple[list[str], dict[str, Any]]:
    truth_set = set(int(value) for value in truth_front)
    near_set = set(int(value) for value in near_front)
    blocker_set = set(int(value) for value in blocker["front"])
    core_numbers = truth_set & near_set
    front_hits = len(blocker_set & truth_set)
    removed = int(blocker["remove_number"])
    added = int(blocker["add_number"])
    delta = component_delta(blocker, truth_row)
    top_reasons = positive_deltas(delta)

    labels: list[str] = []
    if front_hits <= 3:
        labels.append("hindsight_breaks_4hit_core")
    if removed in core_numbers:
        labels.append("hindsight_removes_true_core_number")
    if int(wrong_remove_number) in blocker_set:
        labels.append("hindsight_keeps_wrong_extra_number")
    if added != int(truth_add_number):
        labels.append("hindsight_does_not_add_truth_missing_number")
    if removed != int(wrong_remove_number):
        labels.append("hindsight_does_not_remove_wrong_extra_number")
    if top_reasons:
        top_reason = top_reasons[0][0]
        if top_reason == "front_raw_log":
            labels.append("score_raw_dominant_blocker")
        elif top_reason == "tail_front_mask_bonus":
            labels.append("score_tail_mask_dominant_blocker")
        elif top_reason.startswith("entity_"):
            labels.append("score_entity_dominant_blocker")
        elif top_reason.startswith("tail_"):
            labels.append("score_tail_structure_dominant_blocker")

    return labels, {
        "front_hits_vs_truth": int(front_hits),
        "removed_is_true_core": bool(removed in core_numbers),
        "keeps_wrong_extra_number": bool(int(wrong_remove_number) in blocker_set),
        "adds_truth_missing_number": bool(added == int(truth_add_number)),
        "removes_wrong_extra_number": bool(removed == int(wrong_remove_number)),
        "top_score_reasons": [
            {"component": key, "delta": round(value, 6)}
            for key, value in top_reasons[:3]
        ],
    }


def issue_blocker_review(
    *,
    selected: dict[str, Any],
    runtime: dict[str, Any],
    variant_by_id: dict[str, dict[str, Any]],
    back_weight: float,
) -> dict[str, Any] | None:
    near_row = selected["near_row"]
    truth_front = [int(value) for value in near_row["truth_front"]]
    near_front = [int(value) for value in near_row["ticket_front"]]
    front_missing = list_diff(truth_front, near_front)
    front_extra = list_diff(near_front, truth_front)
    if len(front_missing) != 1 or len(front_extra) != 1:
        return None

    issue_id = str(selected["issue_id"])
    row_index = runtime["issue_index_by_id"][issue_id]
    candidate_id = str(near_row["candidate_id"])
    variant = variant_by_id[candidate_id]
    rows = front_swap_rows(
        near_front=near_front,
        near_pair_index=int(near_row["pair_index"]),
        row_index=row_index,
        variant=variant,
        runtime=runtime,
        back_weight=float(back_weight),
    )
    truth_row = rank_lookup(rows, truth_front)
    if truth_row is None:
        return None

    blockers = [row for row in rows if int(row["rank"]) < int(truth_row["rank"])]
    label_counter: Counter[str] = Counter()
    score_reason_counter: Counter[str] = Counter()
    front_hit_counter: Counter[str] = Counter()
    blocker_rows: list[dict[str, Any]] = []
    component_sum: defaultdict[str, float] = defaultdict(float)
    component_count: Counter[str] = Counter()

    for blocker in blockers:
        labels, stats = label_blocker(
            blocker=blocker,
            truth_row=truth_row,
            truth_front=truth_front,
            near_front=near_front,
            truth_add_number=int(front_missing[0]),
            wrong_remove_number=int(front_extra[0]),
        )
        label_counter.update(labels)
        front_hit_counter.update([str(stats["front_hits_vs_truth"])])
        if stats["top_score_reasons"]:
            score_reason_counter.update([stats["top_score_reasons"][0]["component"]])
        delta = component_delta(blocker, truth_row)
        for key in FRONT_COMPONENT_KEYS:
            value = delta.get(key)
            if value is not None:
                component_sum[key] += float(value)
                component_count[key] += 1
        blocker_rows.append(
            {
                "issue_id": issue_id,
                "candidate_id": candidate_id,
                "blocker_rank": int(blocker["rank"]),
                "truth_swap_rank": int(truth_row["rank"]),
                "front": blocker["front"],
                "add_number": int(blocker["add_number"]),
                "remove_number": int(blocker["remove_number"]),
                "score": blocker["score"],
                "score_minus_truth": round_float(float(blocker["score"]) - float(truth_row["score"])),
                "labels": labels,
                "stats": stats,
            }
        )

    avg_delta = {
        key: round(component_sum[key] / float(component_count[key]), 6)
        for key in component_sum
        if component_count[key] > 0
    }
    avg_delta = dict(sorted(avg_delta.items(), key=lambda item: item[1], reverse=True))

    oracle_same_remove_blockers = [row for row in blockers if int(row["remove_number"]) == int(front_extra[0])]
    oracle_same_remove_rank = None
    local_rows = [row for row in rows if int(row["remove_number"]) == int(front_extra[0])]
    local_rows.sort(key=lambda row: int(row["rank"]))
    for local_rank, row in enumerate(local_rows, start=1):
        if int(row["add_number"]) == int(front_missing[0]):
            oracle_same_remove_rank = local_rank
            break

    return {
        "issue_id": issue_id,
        "draw_date": selected["draw_date"],
        "candidate_id": candidate_id,
        "near_front": near_front,
        "truth_front": truth_front,
        "truth_add_number": int(front_missing[0]),
        "wrong_remove_number": int(front_extra[0]),
        "truth_swap_rank": int(truth_row["rank"]),
        "blocker_count": len(blockers),
        "front_hit_counts_vs_truth": dict(front_hit_counter),
        "label_counts": dict(label_counter.most_common()),
        "score_reason_counts": dict(score_reason_counter.most_common()),
        "avg_component_delta_blocker_minus_truth": avg_delta,
        "oracle_same_remove_blocker_count": len(oracle_same_remove_blockers),
        "oracle_same_remove_rank": oracle_same_remove_rank,
        "sample_blockers": blocker_rows[:20],
    }


def build_payload(args: argparse.Namespace) -> dict[str, Any]:
    runtime = build_runtime(args)
    issue_rows = read_jsonl(Path(args.issue_rows))
    issue_filter = None
    if args.issues:
        issue_filter = {item.strip() for item in str(args.issues).split(",") if item.strip()}
    selected_rows = choose_right_tail_rows(issue_rows, issue_filter)
    variant_by_id = {str(item["candidate_id"]): item for item in STRATEGY_VARIANTS}

    issue_reviews: list[dict[str, Any]] = []
    blocker_rows: list[dict[str, Any]] = []
    total_labels: Counter[str] = Counter()
    total_score_reasons: Counter[str] = Counter()
    total_front_hits: Counter[str] = Counter()
    total_component_sum: defaultdict[str, float] = defaultdict(float)
    total_component_count: Counter[str] = Counter()

    for selected in selected_rows:
        review = issue_blocker_review(
            selected=selected,
            runtime=runtime,
            variant_by_id=variant_by_id,
            back_weight=float(args.back_weight),
        )
        if review is None:
            continue
        issue_reviews.append(review)
        total_labels.update(review["label_counts"])
        total_score_reasons.update(review["score_reason_counts"])
        total_front_hits.update(review["front_hit_counts_vs_truth"])
        for row in review["sample_blockers"]:
            blocker_rows.append(row)
        # Rebuild weighted sums from per-issue blockers by expanding average.
        count = int(review["blocker_count"])
        for key, value in review["avg_component_delta_blocker_minus_truth"].items():
            total_component_sum[key] += float(value) * float(count)
            total_component_count[key] += count

    avg_component_delta = {
        key: round(total_component_sum[key] / float(total_component_count[key]), 6)
        for key in total_component_sum
        if total_component_count[key] > 0
    }
    avg_component_delta = dict(sorted(avg_component_delta.items(), key=lambda item: item[1], reverse=True))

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
        "selection_rule": "left-tail blockers are one-swap alternatives ranked above the exact true one-swap front in current right-tail samples",
        "issue_count": len(issue_reviews),
        "total_blocker_count": sum(int(row["blocker_count"]) for row in issue_reviews),
        "front_hit_counts_vs_truth": dict(total_front_hits),
        "label_counts": dict(total_labels.most_common()),
        "score_reason_counts": dict(total_score_reasons.most_common()),
        "avg_component_delta_blocker_minus_truth": avg_component_delta,
        "issue_reviews": issue_reviews,
        "sample_blocker_rows": blocker_rows,
    }


def markdown_report(payload: dict[str, Any]) -> str:
    lines = [
        "# Left-Tail Blocker Review",
        "",
        f"- created_at: {payload['created_at']}",
        f"- period: {payload['period']['phase']} {payload['period']['start']} ~ {payload['period']['end']}",
        f"- issue_count: {payload['issue_count']}",
        f"- total_blocker_count: {payload['total_blocker_count']}",
        f"- selection_rule: {payload['selection_rule']}",
        "",
        "## Overall",
        "",
        f"- front_hit_counts_vs_truth: {payload['front_hit_counts_vs_truth']}",
        f"- label_counts: {payload['label_counts']}",
        f"- score_reason_counts: {payload['score_reason_counts']}",
        "",
        "## Average Blocker Advantage Over Truth",
        "",
        "| component | avg_delta |",
        "|---|---:|",
    ]
    for key, value in payload["avg_component_delta_blocker_minus_truth"].items():
        lines.append(f"| {key} | {value} |")
    lines.extend(
        [
            "",
            "## Issue Summary",
            "",
            "| issue | blocker_count | truth_rank | hit_counts | top_labels | score_reasons | oracle_same_remove_rank | avg_advantage |",
            "|---|---:|---:|---|---|---|---:|---|",
        ]
    )
    for row in payload["issue_reviews"]:
        top_labels = ", ".join(f"{key}:{value}" for key, value in list(row["label_counts"].items())[:3])
        score_reasons = ", ".join(f"{key}:{value}" for key, value in list(row["score_reason_counts"].items())[:3])
        avg_adv = ", ".join(
            f"{key}={value}" for key, value in list(row["avg_component_delta_blocker_minus_truth"].items())[:3]
        )
        lines.append(
            f"| {row['issue_id']} | {row['blocker_count']} | {row['truth_swap_rank']} | "
            f"{row['front_hit_counts_vs_truth']} | {top_labels} | {score_reasons} | "
            f"{row['oracle_same_remove_rank']} | {avg_adv} |"
        )
    lines.extend(
        [
            "",
            "## Candidate Left-Tail Features",
            "",
            "- Hindsight-only: alternatives that remove a true core number or keep the wrong extra number explain most blockers, but cannot be used directly before开奖.",
            "- Production-candidate: raw-score-dominant blockers, tail-mask-dominant blockers, and entity-dominant blockers are score-visible before开奖 and can become downgrade rules after miss-kill checks.",
            "- Safer first rule: do not let one-swap rescue freely replace every number in a strong skeleton; add a core-protection layer before testing hard kills.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Review obvious left-tail blocker traits in one-swap right-tail rescue pools.")
    parser.add_argument("--source-file", default=None)
    parser.add_argument("--base-report", default=str(DEFAULT_BASE_REPORT))
    parser.add_argument("--phase", default="validation")
    parser.add_argument("--start", default="2026-01-01")
    parser.add_argument("--end", default="2026-12-31")
    parser.add_argument("--back-weight", type=float, default=3.0)
    parser.add_argument("--issues", default="")
    parser.add_argument("--issue-rows", default=str(TOPK_OUTPUT_DIR / "candidate_pool_topk_issue_rows_latest.jsonl"))
    args = parser.parse_args()

    payload = build_payload(args)
    run_dir = OUTPUT_DIR / ("left_tail_blocker_review_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
    run_dir.mkdir(parents=True, exist_ok=True)
    json_path = run_dir / "left_tail_blocker_review.json"
    md_path = run_dir / "left_tail_blocker_review.md"
    sample_rows_path = run_dir / "left_tail_blocker_sample_rows.jsonl"
    issue_rows_path = run_dir / "left_tail_blocker_issue_rows.jsonl"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(markdown_report(payload), encoding="utf-8")
    write_jsonl(sample_rows_path, payload["sample_blocker_rows"])
    write_jsonl(issue_rows_path, payload["issue_reviews"])

    latest_json = OUTPUT_DIR / "left_tail_blocker_review_latest.json"
    latest_md = OUTPUT_DIR / "left_tail_blocker_review_latest.md"
    latest_sample_rows = OUTPUT_DIR / "left_tail_blocker_sample_rows_latest.jsonl"
    latest_issue_rows = OUTPUT_DIR / "left_tail_blocker_issue_rows_latest.jsonl"
    latest_json.write_text(json_path.read_text(encoding="utf-8"), encoding="utf-8")
    latest_md.write_text(md_path.read_text(encoding="utf-8"), encoding="utf-8")
    latest_sample_rows.write_text(sample_rows_path.read_text(encoding="utf-8"), encoding="utf-8")
    latest_issue_rows.write_text(issue_rows_path.read_text(encoding="utf-8"), encoding="utf-8")

    print(
        json.dumps(
            {
                "latest_json": str(latest_json),
                "latest_md": str(latest_md),
                "latest_sample_rows": str(latest_sample_rows),
                "latest_issue_rows": str(latest_issue_rows),
                "issue_count": payload["issue_count"],
                "total_blocker_count": payload["total_blocker_count"],
                "label_counts": payload["label_counts"],
                "score_reason_counts": payload["score_reason_counts"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
