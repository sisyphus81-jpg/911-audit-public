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
from scripts.run_front4_skeleton_recall_audit import raw4_scores, round_float, variant_front_scores
from scripts.run_right_tail_gap_diagnostics import (
    OUTPUT_DIR,
    build_runtime,
    choose_right_tail_rows,
    read_jsonl,
    write_jsonl,
)
from scripts.run_strategy_review import DEFAULT_BASE_REPORT, STRATEGY_VARIANTS
from scripts.run_window_combo_feature_top3_exact import EPS


def rank_desc(values: np.ndarray, item_id: int) -> int:
    value = float(values[int(item_id)])
    if not np.isfinite(value):
        return int(np.count_nonzero(np.isfinite(values))) + 1
    return int(np.count_nonzero(values > value)) + 1


def raw5_scores(row_index: int, runtime: dict[str, Any]) -> np.ndarray:
    fronts = runtime["entity_selector"]["fronts"]
    number_scores = np.maximum(runtime["entity_cache"]["front_raw"][row_index], EPS)
    return (
        np.log(number_scores[fronts[:, 0] - 1])
        + np.log(number_scores[fronts[:, 1] - 1])
        + np.log(number_scores[fronts[:, 2] - 1])
        + np.log(number_scores[fronts[:, 3] - 1])
        + np.log(number_scores[fronts[:, 4] - 1])
    ).astype(np.float32)


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    ranks = [int(row["truth_front5_rank"]) for row in rows]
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
        "best_rank": int(np.min(arr)),
        "worst_rank": int(np.max(arr)),
    }


def build_payload(args: argparse.Namespace) -> dict[str, Any]:
    runtime = build_runtime(args)
    variant_by_id = {str(item["candidate_id"]): item for item in STRATEGY_VARIANTS}
    requested = [item.strip() for item in str(args.candidate_ids).split(",") if item.strip()]
    candidate_ids = requested if requested else list(variant_by_id)
    missing = [candidate_id for candidate_id in candidate_ids if candidate_id not in variant_by_id]
    if missing:
        raise SystemExit(f"Unknown candidate_ids: {missing}")

    issue_rows = read_jsonl(Path(args.issue_rows))
    right_tail_rows = choose_right_tail_rows(issue_rows, None)
    right_tail_issue_ids = {str(row["issue_id"]) for row in right_tail_rows}
    near_by_issue = {str(row["issue_id"]): row["near_row"] for row in right_tail_rows}

    fronts = runtime["entity_selector"]["fronts"]
    front_index_by_ticket = runtime["front_index_by_ticket"]
    issue_ids = [str(value) for value in runtime["entity_cache"]["issue_ids"].tolist()]
    draw_dates = [str(value) for value in runtime["entity_cache"]["draw_date_strs"].tolist()]
    truth_fronts = runtime["entity_cache"]["truth_fronts"]

    detail_rows: list[dict[str, Any]] = []
    grouped: defaultdict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    best_by_issue: dict[str, dict[str, Any]] = {}

    for row_index, issue_id in enumerate(issue_ids):
        draw_date = draw_dates[row_index]
        truth_front = [int(value) for value in truth_fronts[row_index].tolist()]
        truth_front_index = front_index_by_ticket.get(tuple(truth_front))
        if truth_front_index is None:
            continue
        raw_scores = raw5_scores(row_index, runtime)
        raw_row = {
            "phase": str(args.phase),
            "issue_id": issue_id,
            "draw_date": draw_date,
            "candidate_id": "raw5_direct",
            "method_id": "front5_score",
            "is_right_tail_sample": issue_id in right_tail_issue_ids,
            "truth_front": truth_front,
            "truth_front5_index": int(truth_front_index),
            "truth_front5_rank": rank_desc(raw_scores, int(truth_front_index)),
            "truth_front5_score": round_float(raw_scores[int(truth_front_index)]),
        }
        detail_rows.append(raw_row)
        grouped[("raw5_direct", "front5_score", "all")].append(raw_row)
        if issue_id in right_tail_issue_ids:
            grouped[("raw5_direct", "front5_score", "right_tail")].append(raw_row)
        issue_best = raw_row

        for candidate_id in candidate_ids:
            scores = variant_front_scores(row_index, variant_by_id[candidate_id], runtime)
            rank = rank_desc(scores, int(truth_front_index))
            row = {
                "phase": str(args.phase),
                "issue_id": issue_id,
                "draw_date": draw_date,
                "candidate_id": candidate_id,
                "method_id": "front5_score",
                "is_right_tail_sample": issue_id in right_tail_issue_ids,
                "truth_front": truth_front,
                "truth_front5_index": int(truth_front_index),
                "truth_front5_rank": int(rank),
                "truth_front5_score": round_float(scores[int(truth_front_index)]),
            }
            if issue_id in near_by_issue:
                near = near_by_issue[issue_id]
                near_front = [int(value) for value in near["ticket_front"]]
                near_front_index = front_index_by_ticket.get(tuple(near_front))
                row["near_front"] = near_front
                row["near_front_hits"] = int(near["front_hits"])
                row["near_candidate_id"] = str(near["candidate_id"])
                if near_front_index is not None:
                    row["near_front5_rank_same_candidate"] = rank_desc(scores, int(near_front_index))
                    row["near_front5_score_same_candidate"] = round_float(scores[int(near_front_index)])
                    row["near_minus_truth_front5_score"] = round_float(
                        float(scores[int(near_front_index)]) - float(scores[int(truth_front_index)])
                    )
            detail_rows.append(row)
            grouped[(candidate_id, "front5_score", "all")].append(row)
            if issue_id in right_tail_issue_ids:
                grouped[(candidate_id, "front5_score", "right_tail")].append(row)
            if int(row["truth_front5_rank"]) < int(issue_best["truth_front5_rank"]):
                issue_best = row
        best_by_issue[issue_id] = dict(issue_best)

    candidate_summary: list[dict[str, Any]] = []
    all_candidate_ids = ["raw5_direct", *candidate_ids]
    for candidate_id in all_candidate_ids:
        all_rows = grouped[(candidate_id, "front5_score", "all")]
        right_rows = grouped[(candidate_id, "front5_score", "right_tail")]
        candidate_summary.append(
            {
                "candidate_id": candidate_id,
                "method_id": "front5_score",
                "all_issues": summarize(all_rows),
                "right_tail_samples": summarize(right_rows),
            }
        )

    best_right_tail_config = max(
        candidate_summary,
        key=lambda row: (
            int(row["right_tail_samples"]["top1000"]),
            int(row["right_tail_samples"]["top5000"]),
            int(row["right_tail_samples"]["top10000"]),
            -float(row["right_tail_samples"]["median_rank"] or 999999999.0),
        ),
    )
    right_tail_best_rows = [best_by_issue[issue_id] for issue_id in sorted(right_tail_issue_ids) if issue_id in best_by_issue]
    right_tail_best_summary = summarize(right_tail_best_rows)

    return {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "source_file": str(runtime["source_file"]),
        "source_hash": runtime["source_hash"],
        "base_report": str(runtime["base_report"]),
        "period": {"phase": str(args.phase), "start": str(args.start), "end": str(args.end)},
        "base_window_keys": runtime["base_window_keys"],
        "base_tail_feature_keys": runtime["base_tail_feature_keys"],
        "base_entity_feature_keys": runtime["base_entity_feature_keys"],
        "candidate_ids": all_candidate_ids,
        "front5_space_count": int(fronts.shape[0]),
        "right_tail_issue_ids": sorted(right_tail_issue_ids),
        "candidate_summary": candidate_summary,
        "best_right_tail_single_config": {
            "candidate_id": str(best_right_tail_config["candidate_id"]),
            "right_tail_samples": best_right_tail_config["right_tail_samples"],
            "all_issues": best_right_tail_config["all_issues"],
        },
        "right_tail_best_across_candidates_summary": right_tail_best_summary,
        "right_tail_best_across_candidates_rows": right_tail_best_rows,
        "issue_detail_rows": detail_rows,
    }


def markdown_report(payload: dict[str, Any]) -> str:
    lines = [
        "# Front5 Core Recall Audit",
        "",
        f"- created_at: {payload['created_at']}",
        f"- period: {payload['period']['phase']} {payload['period']['start']} ~ {payload['period']['end']}",
        f"- front5_space_count: {payload['front5_space_count']}",
        f"- right_tail_issue_ids: {payload['right_tail_issue_ids']}",
        "",
        "## Best Single Candidate",
        "",
        f"- candidate_id: {payload['best_right_tail_single_config']['candidate_id']}",
        f"- right_tail_samples: {payload['best_right_tail_single_config']['right_tail_samples']}",
        f"- all_issues: {payload['best_right_tail_single_config']['all_issues']}",
        "",
        "## Best Across Candidates For Right-Tail Samples",
        "",
        f"- summary: {payload['right_tail_best_across_candidates_summary']}",
        "",
        "| issue | best_candidate | rank | truth_front | near_front | near_rank_same_candidate | near_minus_truth_score |",
        "|---|---|---:|---|---|---:|---:|",
    ]
    for row in payload["right_tail_best_across_candidates_rows"]:
        lines.append(
            f"| {row['issue_id']} | {row['candidate_id']} | {row['truth_front5_rank']} | "
            f"{row['truth_front']} | {row.get('near_front')} | {row.get('near_front5_rank_same_candidate')} | "
            f"{row.get('near_minus_truth_front5_score')} |"
        )
    lines.extend(
        [
            "",
            "## Candidate Summary",
            "",
            "| candidate | all top1000 | all top5000 | all median | right top1000 | right top5000 | right median | right worst |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in sorted(
        payload["candidate_summary"],
        key=lambda item: (
            -int(item["right_tail_samples"]["top1000"]),
            -int(item["right_tail_samples"]["top5000"]),
            float(item["right_tail_samples"]["median_rank"] or 999999.0),
            str(item["candidate_id"]),
        ),
    ):
        all_issues = row["all_issues"]
        right = row["right_tail_samples"]
        lines.append(
            f"| {row['candidate_id']} | {all_issues['top1000']} | {all_issues['top5000']} | "
            f"{all_issues['median_rank']} | {right['top1000']} | {right['top5000']} | "
            f"{right['median_rank']} | {right.get('worst_rank')} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit whether exact true front5 cores are visible before draw.")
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
    run_dir = OUTPUT_DIR / ("front5_core_recall_audit_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
    run_dir.mkdir(parents=True, exist_ok=True)
    json_path = run_dir / "front5_core_recall_audit.json"
    md_path = run_dir / "front5_core_recall_audit.md"
    rows_path = run_dir / "front5_core_recall_issue_rows.jsonl"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(markdown_report(payload), encoding="utf-8")
    write_jsonl(rows_path, payload["issue_detail_rows"])

    latest_json = OUTPUT_DIR / "front5_core_recall_audit_latest.json"
    latest_md = OUTPUT_DIR / "front5_core_recall_audit_latest.md"
    latest_rows = OUTPUT_DIR / "front5_core_recall_issue_rows_latest.jsonl"
    latest_json.write_text(json_path.read_text(encoding="utf-8"), encoding="utf-8")
    latest_md.write_text(md_path.read_text(encoding="utf-8"), encoding="utf-8")
    latest_rows.write_text(rows_path.read_text(encoding="utf-8"), encoding="utf-8")

    print(
        json.dumps(
            {
                "latest_json": str(latest_json),
                "latest_md": str(latest_md),
                "latest_rows": str(latest_rows),
                "best_right_tail_single_config": payload["best_right_tail_single_config"],
                "right_tail_best_across_candidates_summary": payload["right_tail_best_across_candidates_summary"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
