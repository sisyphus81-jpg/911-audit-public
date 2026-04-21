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
from scripts.run_right_tail_gap_diagnostics import (
    OUTPUT_DIR,
    build_runtime,
    choose_right_tail_rows,
    list_diff,
    read_jsonl,
    score_components,
    write_jsonl,
)
from scripts.run_strategy_review import DEFAULT_BASE_REPORT, STRATEGY_VARIANTS


FRONT_COMPONENT_KEYS = [
    "front_raw_log",
    "tail_front_len_bonus",
    "tail_front_mask_bonus",
    "entity_front_len_bonus",
    "entity_front_pattern_bonus",
    "entity_front_group_bonus",
    "clean_front_bonus",
    "repeat_front_bonus",
    "tail_combined_group_bonus",
    "tail_bridge_bonus",
    "entity_combined_len_bonus",
    "entity_combined_group_bonus",
    "entity_bridge_bonus",
]


def round_float(value: Any, digits: int = 6) -> float | None:
    if value is None:
        return None
    value = float(value)
    if not np.isfinite(value):
        return None
    return round(value, digits)


def component_delta(left: dict[str, Any], right: dict[str, Any]) -> dict[str, float | None]:
    output: dict[str, float | None] = {}
    for key in FRONT_COMPONENT_KEYS:
        left_value = left.get("components", {}).get(key)
        right_value = right.get("components", {}).get(key)
        if left_value is None or right_value is None:
            output[key] = None
        else:
            output[key] = round(float(left_value) - float(right_value), 6)
    return output


def positive_deltas(delta: dict[str, float | None]) -> list[tuple[str, float]]:
    values = [(key, float(value)) for key, value in delta.items() if value is not None and float(value) > 0.0]
    values.sort(key=lambda item: item[1], reverse=True)
    return values


def front_swap_rows(
    *,
    near_front: list[int],
    near_pair_index: int,
    row_index: int,
    variant: dict[str, Any],
    runtime: dict[str, Any],
    back_weight: float,
) -> list[dict[str, Any]]:
    near_set = set(int(value) for value in near_front)
    number_scores = np.maximum(runtime["entity_cache"]["front_raw"][row_index], 1.0e-12)
    rows: dict[tuple[int, ...], dict[str, Any]] = {}
    for remove_number in sorted(near_set):
        remaining = sorted(near_set - {remove_number})
        remove_raw_log = float(np.log(float(number_scores[remove_number - 1])))
        for add_number in range(1, 36):
            if add_number in near_set:
                continue
            front = tuple(sorted(remaining + [add_number]))
            front_index = runtime["front_index_by_ticket"].get(front)
            if front_index is None:
                continue
            components = score_components(
                row_index=row_index,
                variant=variant,
                front_index=int(front_index),
                pair_index=int(near_pair_index),
                entity_cache=runtime["entity_cache"],
                entity_selector=runtime["entity_selector"],
                aux_cache=runtime["aux_cache"],
                front_masks=runtime["front_masks"],
                pair_masks=runtime["pair_masks"],
                tail_flags=runtime["tail_flags"],
                entity_flags=runtime["entity_flags"],
                back_weight=float(back_weight),
            )
            add_raw_log = float(np.log(float(number_scores[add_number - 1])))
            rows[front] = {
                "front": list(front),
                "front_index": int(front_index),
                "remove_number": int(remove_number),
                "add_number": int(add_number),
                "score": components["total_score_log"],
                "add_raw_log": round_float(add_raw_log),
                "remove_raw_log": round_float(remove_raw_log),
                "add_minus_remove_raw_log": round_float(add_raw_log - remove_raw_log),
                "components": {
                    key: components["components"].get(key)
                    for key in FRONT_COMPONENT_KEYS
                },
                "structure": components["structure"],
            }
    ordered = list(rows.values())
    ordered.sort(
        key=lambda row: (
            float("-inf") if row["score"] is None else float(row["score"]),
            float("-inf") if row["components"]["front_raw_log"] is None else float(row["components"]["front_raw_log"]),
        ),
        reverse=True,
    )
    for rank, row in enumerate(ordered, start=1):
        row["rank"] = rank
    return ordered


def rank_lookup(rows: list[dict[str, Any]], front: list[int]) -> dict[str, Any] | None:
    target = tuple(int(value) for value in front)
    for row in rows:
        if tuple(int(value) for value in row["front"]) == target:
            return row
    return None


def summarize_above_rows(
    *,
    truth_row: dict[str, Any],
    above_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    if not above_rows:
        return {
            "above_count": 0,
            "avg_above_minus_truth": {},
            "max_above_minus_truth": {},
            "top_component_reason_counts": {},
            "top_added_number_counts": {},
            "top_removed_number_counts": {},
        }

    avg: dict[str, float] = {}
    max_delta: dict[str, float] = {}
    reason_counter: Counter[str] = Counter()
    for row in above_rows:
        delta = component_delta(row, truth_row)
        positives = positive_deltas(delta)
        if positives:
            reason_counter.update([positives[0][0]])
        for key, value in delta.items():
            if value is None:
                continue
            avg[key] = avg.get(key, 0.0) + float(value)
            max_delta[key] = max(max_delta.get(key, float("-inf")), float(value))
    count = float(len(above_rows))
    avg = {key: round(value / count, 6) for key, value in avg.items()}
    max_delta = {key: round(value, 6) for key, value in max_delta.items() if np.isfinite(value)}
    return {
        "above_count": len(above_rows),
        "avg_above_minus_truth": dict(sorted(avg.items(), key=lambda item: item[1], reverse=True)),
        "max_above_minus_truth": dict(sorted(max_delta.items(), key=lambda item: item[1], reverse=True)),
        "top_component_reason_counts": dict(reason_counter.most_common()),
        "top_added_number_counts": dict(Counter(int(row["add_number"]) for row in above_rows).most_common(10)),
        "top_removed_number_counts": dict(Counter(int(row["remove_number"]) for row in above_rows).most_common(10)),
    }


def add_number_rank(rows: list[dict[str, Any]], add_number: int) -> dict[str, Any]:
    best_by_add: dict[int, dict[str, Any]] = {}
    raw_scores: dict[int, float] = {}
    for row in rows:
        number = int(row["add_number"])
        if number not in best_by_add or int(row["rank"]) < int(best_by_add[number]["rank"]):
            best_by_add[number] = row
        raw_scores[number] = float(row["add_raw_log"])
    best_ranked = sorted(best_by_add.values(), key=lambda row: int(row["rank"]))
    raw_ranked = sorted(raw_scores.items(), key=lambda item: item[1], reverse=True)
    best_rank = next((index for index, row in enumerate(best_ranked, start=1) if int(row["add_number"]) == add_number), None)
    raw_rank = next((index for index, item in enumerate(raw_ranked, start=1) if int(item[0]) == add_number), None)
    return {
        "add_number": int(add_number),
        "best_swap_rank_among_add_numbers": best_rank,
        "raw_score_rank_among_add_numbers": raw_rank,
        "best_swap_row_for_add_number": best_by_add.get(int(add_number)),
    }


def same_remove_rank(rows: list[dict[str, Any]], remove_number: int, add_number: int) -> dict[str, Any]:
    filtered = [row for row in rows if int(row["remove_number"]) == int(remove_number)]
    filtered.sort(key=lambda row: int(row["rank"]))
    rank = next((index for index, row in enumerate(filtered, start=1) if int(row["add_number"]) == int(add_number)), None)
    return {
        "remove_number": int(remove_number),
        "add_number": int(add_number),
        "rank_when_removing_same_number": rank,
        "candidate_count": len(filtered),
        "top5_when_removing_same_number": [
            {
                "rank": int(row["rank"]),
                "local_rank": index,
                "add_number": int(row["add_number"]),
                "score": row["score"],
                "front": row["front"],
            }
            for index, row in enumerate(filtered[:5], start=1)
        ],
    }


def issue_underestimate_row(
    *,
    selected: dict[str, Any],
    runtime: dict[str, Any],
    variant_by_id: dict[str, dict[str, Any]],
    back_weight: float,
) -> dict[str, Any] | None:
    near_row = selected["near_row"]
    issue_id = str(selected["issue_id"])
    row_index = runtime["issue_index_by_id"][issue_id]
    candidate_id = str(near_row["candidate_id"])
    variant = variant_by_id[candidate_id]
    truth_front = [int(value) for value in near_row["truth_front"]]
    near_front = [int(value) for value in near_row["ticket_front"]]
    front_missing = list_diff(truth_front, near_front)
    front_extra = list_diff(near_front, truth_front)
    if len(front_missing) != 1 or len(front_extra) != 1:
        return None
    truth_add = int(front_missing[0])
    wrong_remove = int(front_extra[0])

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
    above_rows = [row for row in rows if int(row["rank"]) < int(truth_row["rank"])]
    above_summary = summarize_above_rows(truth_row=truth_row, above_rows=above_rows)
    add_rank = add_number_rank(rows, truth_add)
    same_remove = same_remove_rank(rows, wrong_remove, truth_add)

    top_above_examples: list[dict[str, Any]] = []
    for row in above_rows[:10]:
        delta = component_delta(row, truth_row)
        top_deltas = positive_deltas(delta)[:3]
        top_above_examples.append(
            {
                "rank": int(row["rank"]),
                "front": row["front"],
                "remove_number": int(row["remove_number"]),
                "add_number": int(row["add_number"]),
                "score": row["score"],
                "score_minus_truth": round_float(float(row["score"]) - float(truth_row["score"])),
                "top_advantages_vs_truth": [
                    {"component": key, "delta": round(value, 6)}
                    for key, value in top_deltas
                ],
            }
        )

    labels: list[str] = []
    avg_delta = above_summary["avg_above_minus_truth"]
    if avg_delta.get("tail_front_mask_bonus", 0.0) > 0.5:
        labels.append("tail_mask_penalty")
    if avg_delta.get("front_raw_log", 0.0) > 0.3:
        labels.append("front_raw_score_penalty")
    if avg_delta.get("entity_front_pattern_bonus", 0.0) > 0.2 or avg_delta.get("entity_combined_len_bonus", 0.0) > 0.2:
        labels.append("entity_structure_penalty")
    if int(add_rank["raw_score_rank_among_add_numbers"] or 99) > 15:
        labels.append("truth_add_number_low_raw_rank")
    if int(truth_row["rank"]) > 100:
        labels.append("truth_swap_outside_top100")

    return {
        "issue_id": issue_id,
        "draw_date": selected["draw_date"],
        "candidate_id": candidate_id,
        "near_front": near_front,
        "truth_front": truth_front,
        "truth_add_number": truth_add,
        "wrong_remove_number": wrong_remove,
        "truth_swap_rank": int(truth_row["rank"]),
        "truth_swap_score": truth_row["score"],
        "truth_swap_components": truth_row["components"],
        "truth_swap_structure": truth_row["structure"],
        "truth_add_number_rank": add_rank,
        "same_remove_rank": same_remove,
        "above_summary": above_summary,
        "top_above_examples": top_above_examples,
        "labels": labels,
    }


def build_payload(args: argparse.Namespace) -> dict[str, Any]:
    runtime = build_runtime(args)
    issue_rows = read_jsonl(Path(args.issue_rows))
    issue_filter = None
    if args.issues:
        issue_filter = {item.strip() for item in str(args.issues).split(",") if item.strip()}
    selected_rows = choose_right_tail_rows(issue_rows, issue_filter)
    variant_by_id = {str(item["candidate_id"]): item for item in STRATEGY_VARIANTS}

    rows: list[dict[str, Any]] = []
    for selected in selected_rows:
        item = issue_underestimate_row(
            selected=selected,
            runtime=runtime,
            variant_by_id=variant_by_id,
            back_weight=float(args.back_weight),
        )
        if item is not None:
            rows.append(item)

    label_counter: Counter[str] = Counter()
    component_reason_counter: Counter[str] = Counter()
    for row in rows:
        label_counter.update(row["labels"])
        component_reason_counter.update(row["above_summary"]["top_component_reason_counts"])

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
        "selection_rule": "right-tail rows with exactly one front-number miss; compare true one-swap front against all 150 one-swap alternatives",
        "issue_count": len(rows),
        "label_counts": dict(label_counter.most_common()),
        "component_reason_counts": dict(component_reason_counter.most_common()),
        "rows": rows,
    }


def markdown_report(payload: dict[str, Any]) -> str:
    lines = [
        "# Front Swap Underestimate Review",
        "",
        f"- created_at: {payload['created_at']}",
        f"- period: {payload['period']['phase']} {payload['period']['start']} ~ {payload['period']['end']}",
        f"- issue_count: {payload['issue_count']}",
        f"- selection_rule: {payload['selection_rule']}",
        f"- label_counts: {payload['label_counts']}",
        f"- component_reason_counts: {payload['component_reason_counts']}",
        "",
        "## Issue Summary",
        "",
        "| issue | line | truth_add | remove_wrong | truth_swap_rank | raw_add_rank | same_remove_rank | labels | top_avg_penalty |",
        "|---|---|---:|---:|---:|---:|---:|---|---|",
    ]
    for row in payload["rows"]:
        avg_delta = row["above_summary"]["avg_above_minus_truth"]
        top_avg = ", ".join(f"{key}={value}" for key, value in list(avg_delta.items())[:3])
        lines.append(
            f"| {row['issue_id']} | {row['candidate_id']} | {row['truth_add_number']} | "
            f"{row['wrong_remove_number']} | {row['truth_swap_rank']} | "
            f"{row['truth_add_number_rank']['raw_score_rank_among_add_numbers']} | "
            f"{row['same_remove_rank']['rank_when_removing_same_number']} | "
            f"{','.join(row['labels'])} | {top_avg} |"
        )
    lines.extend(
        [
            "",
            "## Top Alternatives Above Truth",
            "",
        ]
    )
    for row in payload["rows"]:
        lines.append(f"### {row['issue_id']} truth_add={row['truth_add_number']} rank={row['truth_swap_rank']}")
        lines.append("")
        lines.append("| rank | add | remove | score_gap | top_advantages |")
        lines.append("|---:|---:|---:|---:|---|")
        for item in row["top_above_examples"][:5]:
            adv = ", ".join(f"{part['component']}={part['delta']}" for part in item["top_advantages_vs_truth"])
            lines.append(
                f"| {item['rank']} | {item['add_number']} | {item['remove_number']} | "
                f"{item['score_minus_truth']} | {adv} |"
            )
        lines.append("")
    lines.extend(
        [
            "## Reading",
            "",
            "- raw_add_rank is the raw window score rank of the true added number among numbers not already in the near-hit front.",
            "- same_remove_rank asks: if we remove the exact wrong number, how high does the true replacement rank among replacement choices?",
            "- top_avg_penalty shows which scoring components make the alternatives above truth beat the true one-swap ticket.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Explain why true front replacement numbers are underrated in one-swap rescue pools.")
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
    run_dir = OUTPUT_DIR / ("front_swap_underestimate_review_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
    run_dir.mkdir(parents=True, exist_ok=True)
    json_path = run_dir / "front_swap_underestimate_review.json"
    md_path = run_dir / "front_swap_underestimate_review.md"
    rows_path = run_dir / "front_swap_underestimate_review.jsonl"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(markdown_report(payload), encoding="utf-8")
    write_jsonl(rows_path, payload["rows"])

    latest_json = OUTPUT_DIR / "front_swap_underestimate_review_latest.json"
    latest_md = OUTPUT_DIR / "front_swap_underestimate_review_latest.md"
    latest_rows = OUTPUT_DIR / "front_swap_underestimate_review_latest.jsonl"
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
                "label_counts": payload["label_counts"],
                "component_reason_counts": payload["component_reason_counts"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
