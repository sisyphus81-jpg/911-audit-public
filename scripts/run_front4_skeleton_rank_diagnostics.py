from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from copy import copy
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np


ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.run_front4_skeleton_recall_audit import (  # noqa: E402
    aggregate_front5_to_front4,
    build_front4_index,
    round_float,
    true_skeleton_ids,
    variant_front_scores,
)
from scripts.run_right_tail_gap_diagnostics import OUTPUT_DIR, build_runtime, write_jsonl  # noqa: E402
from scripts.run_strategy_review import DEFAULT_BASE_REPORT, STRATEGY_VARIANTS  # noqa: E402


def parse_periods(value: str) -> list[dict[str, str]]:
    periods: list[dict[str, str]] = []
    for item in str(value).split(","):
        item = item.strip()
        if not item:
            continue
        parts = item.split(":")
        if len(parts) != 3:
            raise SystemExit(f"Bad period spec: {item}. Expected name:start:end")
        periods.append({"phase": parts[0], "start": parts[1], "end": parts[2]})
    if not periods:
        raise SystemExit("No periods provided.")
    return periods


def rank_pair_desc(primary: np.ndarray, secondary: np.ndarray, item_id: int) -> int:
    item_id = int(item_id)
    p = int(primary[item_id])
    s = float(secondary[item_id])
    better = (primary > p) | ((primary == p) & (secondary > s))
    return int(np.count_nonzero(better)) + 1


def order_by_support(support_counts: np.ndarray, max_ext: np.ndarray) -> np.ndarray:
    finite_score = np.where(np.isfinite(max_ext), max_ext, -1.0e9)
    return np.lexsort((-finite_score, -support_counts)).astype(np.int64)


def summarize_rank_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {
            "issue_count": 0,
            "top50": 0,
            "top100": 0,
            "top500": 0,
            "top1000": 0,
            "top2000": 0,
            "top5000": 0,
            "top10000": 0,
            "median_rank": None,
            "avg_rank": None,
            "best_rank": None,
            "worst_rank": None,
        }
    ranks = np.asarray([int(row["best_true_front4_rank"]) for row in rows], dtype=np.int64)
    return {
        "issue_count": int(ranks.size),
        "top50": int(np.count_nonzero(ranks <= 50)),
        "top100": int(np.count_nonzero(ranks <= 100)),
        "top500": int(np.count_nonzero(ranks <= 500)),
        "top1000": int(np.count_nonzero(ranks <= 1000)),
        "top2000": int(np.count_nonzero(ranks <= 2000)),
        "top5000": int(np.count_nonzero(ranks <= 5000)),
        "top10000": int(np.count_nonzero(ranks <= 10000)),
        "median_rank": round_float(float(np.median(ranks)), 3),
        "avg_rank": round_float(float(np.mean(ranks)), 3),
        "best_rank": int(np.min(ranks)),
        "worst_rank": int(np.max(ranks)),
    }


def summarize_reasons(rows: list[dict[str, Any]]) -> dict[str, Any]:
    reasons = Counter(str(row["primary_blocker_reason"]) for row in rows)
    support = np.asarray([int(row["best_true_support_count"]) for row in rows], dtype=np.int64)
    higher = np.asarray([int(row["blockers_higher_support"]) for row in rows], dtype=np.int64)
    same = np.asarray([int(row["blockers_same_support_higher_max_ext"]) for row in rows], dtype=np.int64)
    return {
        "reason_counts": dict(sorted(reasons.items())),
        "avg_true_support_count": round_float(float(np.mean(support)), 3) if support.size else None,
        "median_true_support_count": round_float(float(np.median(support)), 3) if support.size else None,
        "avg_blockers_higher_support": round_float(float(np.mean(higher)), 3) if higher.size else None,
        "median_blockers_higher_support": round_float(float(np.median(higher)), 3) if higher.size else None,
        "avg_blockers_same_support_higher_max_ext": round_float(float(np.mean(same)), 3) if same.size else None,
        "median_blockers_same_support_higher_max_ext": round_float(float(np.median(same)), 3) if same.size else None,
    }


def top_blocker_rows(
    *,
    order: np.ndarray,
    support_counts: np.ndarray,
    max_ext: np.ndarray,
    true_rank: int,
    front4_payload: dict[str, Any],
    limit: int = 5,
) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    top_ids = order[: max(0, min(int(true_rank) - 1, int(limit)))]
    for skeleton_id in top_ids.tolist():
        output.append(
            {
                "skeleton_id": int(skeleton_id),
                "front4": [int(value) for value in front4_payload["skeletons"][int(skeleton_id)].tolist()],
                "support_count": int(support_counts[int(skeleton_id)]),
                "max_ext_score": round_float(max_ext[int(skeleton_id)]),
                "tail_run_len": int(front4_payload["tail_run_len"][int(skeleton_id)]),
                "tail_group_count": int(front4_payload["tail_group_count"][int(skeleton_id)]),
                "entity_run_len": int(front4_payload["entity_run_len"][int(skeleton_id)]),
                "entity_group_count": int(front4_payload["entity_group_count"][int(skeleton_id)]),
            }
        )
    return output


def classify_reason(
    *,
    support_count: int,
    blockers_higher_support: int,
    blockers_same_support_higher_max_ext: int,
) -> str:
    if int(support_count) <= 0:
        return "no_top_support"
    if int(blockers_higher_support) > int(blockers_same_support_higher_max_ext):
        return "weaker_support_density"
    if int(blockers_same_support_higher_max_ext) > 0:
        return "same_support_lower_best_extension"
    return "already_front_ranked"


def build_period_payload(args: argparse.Namespace, period: dict[str, str]) -> dict[str, Any]:
    period_args = copy(args)
    period_args.phase = period["phase"]
    period_args.start = period["start"]
    period_args.end = period["end"]
    runtime = build_runtime(period_args)

    variant_by_id = {str(item["candidate_id"]): item for item in STRATEGY_VARIANTS}
    candidate_id = str(args.candidate_id)
    if candidate_id not in variant_by_id:
        raise SystemExit(f"Unknown candidate_id: {candidate_id}")
    variant = variant_by_id[candidate_id]

    fronts = runtime["entity_selector"]["fronts"]
    front4_payload = build_front4_index(fronts)
    skeleton_count = int(front4_payload["skeletons"].shape[0])
    front_to_skeleton_ids = front4_payload["front_to_skeleton_ids"]
    support_window = int(args.support_window)

    issue_ids = [str(value) for value in runtime["entity_cache"]["issue_ids"].tolist()]
    draw_dates = [str(value) for value in runtime["entity_cache"]["draw_date_strs"].tolist()]
    truth_fronts = runtime["entity_cache"]["truth_fronts"]

    issue_rows: list[dict[str, Any]] = []
    for row_index, issue_id in enumerate(issue_ids):
        truth_front = [int(value) for value in truth_fronts[row_index].tolist()]
        skeleton_ids = true_skeleton_ids(truth_front, front4_payload["skeleton_index"])
        front_scores = variant_front_scores(row_index, variant, runtime)
        agg = aggregate_front5_to_front4(front_scores, front_to_skeleton_ids, skeleton_count)
        support_counts = agg["support_counts"][support_window]
        max_ext = agg["max_ext"]
        order = order_by_support(support_counts, max_ext)

        true_rows: list[dict[str, Any]] = []
        for skeleton_id in skeleton_ids:
            skeleton_id = int(skeleton_id)
            rank = rank_pair_desc(support_counts, max_ext, skeleton_id)
            support_count = int(support_counts[skeleton_id])
            max_score = float(max_ext[skeleton_id])
            blockers_higher_support = int(np.count_nonzero(support_counts > support_count))
            blockers_same_support_higher_max_ext = int(
                np.count_nonzero((support_counts == support_count) & (max_ext > max_score))
            )
            true_rows.append(
                {
                    "skeleton_id": skeleton_id,
                    "rank": int(rank),
                    "support_count": support_count,
                    "max_ext_score": round_float(max_score),
                    "blockers_higher_support": blockers_higher_support,
                    "blockers_same_support_higher_max_ext": blockers_same_support_higher_max_ext,
                    "front4": [int(value) for value in front4_payload["skeletons"][skeleton_id].tolist()],
                    "tail_digit_count": int(front4_payload["tail_digit_count"][skeleton_id]),
                    "tail_run_len": int(front4_payload["tail_run_len"][skeleton_id]),
                    "tail_group_count": int(front4_payload["tail_group_count"][skeleton_id]),
                    "entity_run_len": int(front4_payload["entity_run_len"][skeleton_id]),
                    "entity_group_count": int(front4_payload["entity_group_count"][skeleton_id]),
                }
            )
        best = min(true_rows, key=lambda row: (int(row["rank"]), -float(row["max_ext_score"] or -1.0e9)))
        reason = classify_reason(
            support_count=int(best["support_count"]),
            blockers_higher_support=int(best["blockers_higher_support"]),
            blockers_same_support_higher_max_ext=int(best["blockers_same_support_higher_max_ext"]),
        )
        issue_rows.append(
            {
                "phase": period["phase"],
                "period_start": period["start"],
                "period_end": period["end"],
                "issue_id": issue_id,
                "draw_date": draw_dates[row_index],
                "candidate_id": candidate_id,
                "method_id": f"support_top{support_window}",
                "truth_front": truth_front,
                "true_front4_count": len(true_rows),
                "best_true_front4_rank": int(best["rank"]),
                "best_true_front4": best["front4"],
                "best_true_front4_id": int(best["skeleton_id"]),
                "best_true_support_count": int(best["support_count"]),
                "best_true_max_ext_score": best["max_ext_score"],
                "true_front4_ranks": [int(row["rank"]) for row in sorted(true_rows, key=lambda row: row["rank"])],
                "true_front4_rows": sorted(true_rows, key=lambda row: row["rank"]),
                "blockers_higher_support": int(best["blockers_higher_support"]),
                "blockers_same_support_higher_max_ext": int(best["blockers_same_support_higher_max_ext"]),
                "primary_blocker_reason": reason,
                "top_blockers_before_true": top_blocker_rows(
                    order=order,
                    support_counts=support_counts,
                    max_ext=max_ext,
                    true_rank=int(best["rank"]),
                    front4_payload=front4_payload,
                    limit=5,
                ),
                "tail_digit_count": int(best["tail_digit_count"]),
                "tail_run_len": int(best["tail_run_len"]),
                "tail_group_count": int(best["tail_group_count"]),
                "entity_run_len": int(best["entity_run_len"]),
                "entity_group_count": int(best["entity_group_count"]),
            }
        )

    return {
        "period": period,
        "source_file": str(runtime["source_file"]),
        "source_hash": runtime["source_hash"],
        "base_report": str(runtime["base_report"]),
        "base_window_keys": runtime["base_window_keys"],
        "base_tail_feature_keys": runtime["base_tail_feature_keys"],
        "base_entity_feature_keys": runtime["base_entity_feature_keys"],
        "front4_space_count": skeleton_count,
        "front5_space_count": int(fronts.shape[0]),
        "issue_rows": issue_rows,
        "rank_summary": summarize_rank_rows(issue_rows),
        "reason_summary": summarize_reasons(issue_rows),
    }


def markdown_report(payload: dict[str, Any]) -> str:
    lines = [
        "# Front4 Skeleton Rank Diagnostics",
        "",
        f"- created_at: {payload['created_at']}",
        f"- candidate_id: {payload['candidate_id']}",
        f"- method_id: support_top{payload['support_window']}",
        f"- front4_space_count: {payload['front4_space_count']}",
        f"- front5_space_count: {payload['front5_space_count']}",
        "",
        "## Combined",
        "",
        f"- rank_summary: {payload['combined']['rank_summary']}",
        f"- reason_summary: {payload['combined']['reason_summary']}",
        "",
        "## Period Summary",
        "",
        "| period | issues | top100 | top500 | top1000 | top2000 | top5000 | median | avg | worst | main reasons |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for period in payload["periods"]:
        rank = period["rank_summary"]
        reasons = period["reason_summary"]["reason_counts"]
        lines.append(
            f"| {period['period']['phase']} | {rank['issue_count']} | {rank['top100']} | {rank['top500']} | "
            f"{rank['top1000']} | {rank['top2000']} | {rank['top5000']} | {rank['median_rank']} | "
            f"{rank['avg_rank']} | {rank['worst_rank']} | {reasons} |"
        )

    lines.extend(
        [
            "",
            "## Worst Ranked True Skeletons",
            "",
            "| phase | issue | rank | truth_front | best_front4 | support | higher_support_blockers | same_support_score_blockers | reason | top_blockers |",
            "|---|---|---:|---|---|---:|---:|---:|---|---|",
        ]
    )
    for row in payload["worst_rows"]:
        blockers = [
            {
                "front4": blocker["front4"],
                "support": blocker["support_count"],
                "max_ext": blocker["max_ext_score"],
            }
            for blocker in row["top_blockers_before_true"][:3]
        ]
        lines.append(
            f"| {row['phase']} | {row['issue_id']} | {row['best_true_front4_rank']} | {row['truth_front']} | "
            f"{row['best_true_front4']} | {row['best_true_support_count']} | {row['blockers_higher_support']} | "
            f"{row['blockers_same_support_higher_max_ext']} | {row['primary_blocker_reason']} | {blockers} |"
        )

    lines.extend(
        [
            "",
            "## Best Ranked True Skeletons",
            "",
            "| phase | issue | rank | truth_front | best_front4 | support | max_ext |",
            "|---|---|---:|---|---|---:|---:|",
        ]
    )
    for row in payload["best_rows"]:
        lines.append(
            f"| {row['phase']} | {row['issue_id']} | {row['best_true_front4_rank']} | {row['truth_front']} | "
            f"{row['best_true_front4']} | {row['best_true_support_count']} | {row['best_true_max_ext_score']} |"
        )
    lines.append("")
    return "\n".join(lines)


def build_payload(args: argparse.Namespace) -> dict[str, Any]:
    periods = [build_period_payload(args, period) for period in parse_periods(args.periods)]
    all_rows = [row for period in periods for row in period["issue_rows"]]
    combined = {
        "rank_summary": summarize_rank_rows(all_rows),
        "reason_summary": summarize_reasons(all_rows),
    }
    worst_rows = sorted(all_rows, key=lambda row: int(row["best_true_front4_rank"]), reverse=True)[: int(args.sample_limit)]
    best_rows = sorted(all_rows, key=lambda row: int(row["best_true_front4_rank"]))[: int(args.sample_limit)]
    return {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "candidate_id": str(args.candidate_id),
        "support_window": int(args.support_window),
        "front4_space_count": periods[0]["front4_space_count"] if periods else None,
        "front5_space_count": periods[0]["front5_space_count"] if periods else None,
        "combined": combined,
        "periods": periods,
        "issue_rows": all_rows,
        "worst_rows": worst_rows,
        "best_rows": best_rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Diagnose true front4 skeleton rank and blockers.")
    parser.add_argument("--source-file", default=None)
    parser.add_argument("--base-report", default=str(DEFAULT_BASE_REPORT))
    parser.add_argument("--periods", default="2025:2025-01-01:2025-12-31,2026:2026-01-01:2026-12-31")
    parser.add_argument("--candidate-id", default="clean_release_adjusted")
    parser.add_argument("--support-window", type=int, default=5000)
    parser.add_argument("--back-weight", type=float, default=3.0)
    parser.add_argument("--sample-limit", type=int, default=12)
    args = parser.parse_args()

    payload = build_payload(args)
    run_dir = OUTPUT_DIR / ("front4_skeleton_rank_diagnostics_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
    run_dir.mkdir(parents=True, exist_ok=True)
    json_path = run_dir / "front4_skeleton_rank_diagnostics.json"
    md_path = run_dir / "front4_skeleton_rank_diagnostics.md"
    rows_path = run_dir / "front4_skeleton_rank_diagnostics_rows.jsonl"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(markdown_report(payload), encoding="utf-8")
    write_jsonl(rows_path, payload["issue_rows"])

    latest_json = OUTPUT_DIR / "front4_skeleton_rank_diagnostics_latest.json"
    latest_md = OUTPUT_DIR / "front4_skeleton_rank_diagnostics_latest.md"
    latest_rows = OUTPUT_DIR / "front4_skeleton_rank_diagnostics_rows_latest.jsonl"
    latest_json.write_text(json_path.read_text(encoding="utf-8"), encoding="utf-8")
    latest_md.write_text(md_path.read_text(encoding="utf-8"), encoding="utf-8")
    latest_rows.write_text(rows_path.read_text(encoding="utf-8"), encoding="utf-8")

    print(
        json.dumps(
            {
                "latest_json": str(latest_json),
                "latest_md": str(latest_md),
                "latest_rows": str(latest_rows),
                "combined": payload["combined"],
                "periods": [
                    {
                        "period": period["period"],
                        "rank_summary": period["rank_summary"],
                        "reason_summary": period["reason_summary"],
                    }
                    for period in payload["periods"]
                ],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
