from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np


ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.run_candidate_pool_topk_ceiling_review import (
    OUTPUT_DIR as TOPK_OUTPUT_DIR,
    variant_total_scores,
)
from scripts.run_front4_skeleton_recall_audit import (
    aggregate_front5_to_front4,
    build_front4_index,
    round_float,
    variant_front_scores,
)
from scripts.run_right_tail_gap_diagnostics import (
    OUTPUT_DIR,
    build_runtime,
    choose_right_tail_rows,
    read_jsonl,
    write_jsonl,
)
from scripts.run_strategy_review import DEFAULT_BASE_REPORT, STRATEGY_VARIANTS


def parse_ints(value: str) -> list[int]:
    return [int(item.strip()) for item in str(value).split(",") if item.strip()]


def parse_extension_levels(value: str) -> list[str]:
    output: list[str] = []
    for item in str(value).split(","):
        item = item.strip().lower()
        if not item:
            continue
        if item == "all":
            output.append("all")
        else:
            output.append(str(int(item)))
    return output


def build_skeleton_to_front_indices(front_to_skeleton_ids: np.ndarray, skeleton_count: int) -> list[np.ndarray]:
    buckets: list[list[int]] = [[] for _ in range(int(skeleton_count))]
    for front_index, skeleton_ids in enumerate(front_to_skeleton_ids.tolist()):
        for skeleton_id in skeleton_ids:
            buckets[int(skeleton_id)].append(int(front_index))
    return [np.asarray(bucket, dtype=np.int32) for bucket in buckets]


def rank_desc_flat(scores: np.ndarray, truth_flat_index: int) -> int | None:
    flat = scores.ravel()
    truth_score = float(flat[int(truth_flat_index)])
    if not np.isfinite(truth_score):
        return None
    return int(np.count_nonzero(flat > truth_score)) + 1


def filtered_rank_desc(
    *,
    scores: np.ndarray,
    truth_front_index: int,
    truth_pair_index: int,
    front_keep: np.ndarray,
) -> dict[str, Any]:
    pair_count = int(scores.shape[1])
    truth_flat_index = int(truth_front_index) * pair_count + int(truth_pair_index)
    flat = scores.ravel()
    truth_score = float(flat[truth_flat_index])
    truth_front_kept = bool(front_keep[int(truth_front_index)])
    finite_mask = np.isfinite(scores)
    keep_mask = front_keep[:, None]
    kept_ticket_count = int(np.count_nonzero(finite_mask & keep_mask))
    if (not truth_front_kept) or (not np.isfinite(truth_score)):
        return {
            "truth_front_kept": truth_front_kept,
            "filtered_truth_rank": None,
            "truth_score": round_float(truth_score),
            "kept_ticket_count": kept_ticket_count,
        }
    remaining_above = int(np.count_nonzero((scores > truth_score) & keep_mask))
    return {
        "truth_front_kept": truth_front_kept,
        "filtered_truth_rank": remaining_above + 1,
        "truth_score": round_float(truth_score),
        "kept_ticket_count": kept_ticket_count,
    }


def skeleton_order_by_support(support_counts: np.ndarray, max_ext: np.ndarray) -> np.ndarray:
    finite_score = np.where(np.isfinite(max_ext), max_ext, -1.0e9)
    return np.lexsort((-finite_score, -support_counts)).astype(np.int64)


def build_front_keep_masks(
    *,
    row_index: int,
    skeleton_variant: dict[str, Any],
    runtime: dict[str, Any],
    front4_payload: dict[str, Any],
    skeleton_to_front_indices: list[np.ndarray],
    levels: list[int],
    extension_levels: list[str],
    support_window: int,
) -> dict[tuple[int, str], dict[str, Any]]:
    front_scores = variant_front_scores(row_index, skeleton_variant, runtime)
    agg = aggregate_front5_to_front4(
        front_scores,
        front4_payload["front_to_skeleton_ids"],
        int(front4_payload["skeletons"].shape[0]),
    )
    support_counts = agg["support_counts"][int(support_window)]
    max_ext = agg["max_ext"]
    order = skeleton_order_by_support(support_counts, max_ext)
    front_to_skeleton_ids = front4_payload["front_to_skeleton_ids"]
    output: dict[tuple[int, str], dict[str, Any]] = {}
    for level in levels:
        level = int(level)
        top_ids = order[: min(level, order.size)]
        for extension_level in extension_levels:
            if extension_level == "all":
                keep_skeleton = np.zeros(order.size, dtype=bool)
                keep_skeleton[top_ids] = True
                front_keep = np.any(keep_skeleton[front_to_skeleton_ids], axis=1)
            else:
                per_skeleton = int(extension_level)
                front_keep = np.zeros(front_scores.shape[0], dtype=bool)
                for skeleton_id in top_ids.tolist():
                    front_indices = skeleton_to_front_indices[int(skeleton_id)]
                    if front_indices.size <= 0:
                        continue
                    limit = min(per_skeleton, int(front_indices.size))
                    if limit >= front_indices.size:
                        chosen = front_indices
                    else:
                        local_scores = front_scores[front_indices]
                        chosen = front_indices[np.argpartition(local_scores, -limit)[-limit:]]
                    front_keep[chosen] = True
            output[(level, extension_level)] = {
                "front_keep": front_keep,
                "kept_front_count": int(np.count_nonzero(front_keep)),
                "kept_front_share": round_float(float(np.count_nonzero(front_keep)) / float(front_keep.shape[0]), 9),
                "top_skeleton_ids": top_ids,
                "support_counts": support_counts,
                "max_ext": max_ext,
            }
    return output


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {
            "issue_count": 0,
            "truth_front_kept_count": 0,
            "truth_front_killed_count": 0,
            "avg_kept_front_count": None,
            "avg_kept_front_share": None,
            "avg_kept_ticket_count": None,
            "avg_kept_ticket_share": None,
            "top1000": 0,
            "top5000": 0,
            "top10000": 0,
            "median_rank": None,
            "avg_rank": None,
        }
    ranks = [int(row["filtered_truth_rank"]) for row in rows if row.get("filtered_truth_rank") is not None]
    arr = np.asarray(ranks, dtype=np.int64) if ranks else np.asarray([], dtype=np.int64)
    kept_front_counts = [int(row["kept_front_count"]) for row in rows]
    kept_ticket_counts = [int(row["kept_ticket_count"]) for row in rows]
    total_ticket_counts = [int(row["total_ticket_count"]) for row in rows]
    kept = int(sum(1 for row in rows if bool(row["truth_front_kept"])))
    output = {
        "issue_count": len(rows),
        "truth_front_kept_count": kept,
        "truth_front_killed_count": len(rows) - kept,
        "avg_kept_front_count": round_float(float(np.mean(kept_front_counts)), 3),
        "avg_kept_front_share": round_float(float(np.mean(kept_front_counts)) / float(rows[0]["total_front_count"]), 9),
        "avg_kept_ticket_count": round_float(float(np.mean(kept_ticket_counts)), 3),
        "avg_kept_ticket_share": round_float(
            float(np.mean(kept_ticket_counts)) / float(np.mean(total_ticket_counts)), 9
        ),
        "top1000": int(np.count_nonzero(arr <= 1000)) if arr.size else 0,
        "top5000": int(np.count_nonzero(arr <= 5000)) if arr.size else 0,
        "top10000": int(np.count_nonzero(arr <= 10000)) if arr.size else 0,
        "median_rank": round_float(float(np.median(arr)), 3) if arr.size else None,
        "avg_rank": round_float(float(np.mean(arr)), 3) if arr.size else None,
        "best_rank": int(np.min(arr)) if arr.size else None,
        "worst_rank": int(np.max(arr)) if arr.size else None,
    }
    return output


def build_payload(args: argparse.Namespace) -> dict[str, Any]:
    runtime = build_runtime(args)
    variant_by_id = {str(item["candidate_id"]): item for item in STRATEGY_VARIANTS}
    if str(args.skeleton_candidate_id) not in variant_by_id:
        raise SystemExit(f"Unknown skeleton_candidate_id: {args.skeleton_candidate_id}")
    candidate_ids = [item.strip() for item in str(args.rank_candidate_ids).split(",") if item.strip()]
    if not candidate_ids:
        candidate_ids = list(variant_by_id)
    missing = [candidate_id for candidate_id in candidate_ids if candidate_id not in variant_by_id]
    if missing:
        raise SystemExit(f"Unknown rank_candidate_ids: {missing}")
    levels = parse_ints(args.skeleton_levels)
    extension_levels = parse_extension_levels(args.extension_levels)
    support_window = int(args.support_window)

    issue_rows = read_jsonl(Path(args.issue_rows))
    right_tail_rows = choose_right_tail_rows(issue_rows, None)
    right_tail_issue_ids = {str(row["issue_id"]) for row in right_tail_rows}

    front4_payload = build_front4_index(runtime["entity_selector"]["fronts"])
    skeleton_to_front_indices = build_skeleton_to_front_indices(
        front4_payload["front_to_skeleton_ids"],
        int(front4_payload["skeletons"].shape[0]),
    )
    fronts = runtime["entity_selector"]["fronts"]
    pair_count = int(runtime["pair_masks"].shape[0])
    total_ticket_count = int(fronts.shape[0]) * pair_count
    truth_fronts = runtime["entity_cache"]["truth_fronts"]
    truth_backs = runtime["entity_cache"]["truth_backs"]
    issue_ids = [str(value) for value in runtime["entity_cache"]["issue_ids"].tolist()]
    draw_dates = [str(value) for value in runtime["entity_cache"]["draw_date_strs"].tolist()]

    issue_rows_out: list[dict[str, Any]] = []
    candidate_rows_out: list[dict[str, Any]] = []
    grouped: defaultdict[tuple[int, str, str, str], list[dict[str, Any]]] = defaultdict(list)

    skeleton_variant = variant_by_id[str(args.skeleton_candidate_id)]
    for row_index, issue_id in enumerate(issue_ids):
        draw_date = draw_dates[row_index]
        truth_front = [int(value) for value in truth_fronts[row_index].tolist()]
        truth_back = [int(value) for value in truth_backs[row_index].tolist()]
        truth_front_index = runtime["front_index_by_ticket"].get(tuple(truth_front))
        truth_pair_index = runtime["pair_index_by_ticket"].get(tuple(truth_back))
        if truth_front_index is None or truth_pair_index is None:
            continue

        masks_by_level = build_front_keep_masks(
            row_index=row_index,
            skeleton_variant=skeleton_variant,
            runtime=runtime,
            front4_payload=front4_payload,
            skeleton_to_front_indices=skeleton_to_front_indices,
            levels=levels,
            extension_levels=extension_levels,
            support_window=support_window,
        )

        scores_by_candidate: dict[str, np.ndarray] = {}
        base_rank_by_candidate: dict[str, int | None] = {}
        for candidate_id in candidate_ids:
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
                back_weight=float(args.back_weight),
            )
            scores_by_candidate[candidate_id] = scores
            base_rank_by_candidate[candidate_id] = rank_desc_flat(
                scores,
                int(truth_front_index) * pair_count + int(truth_pair_index),
            )

        for level in levels:
            for extension_level in extension_levels:
                mask_payload = masks_by_level[(int(level), str(extension_level))]
                front_keep = mask_payload["front_keep"]
                level_candidate_rows: list[dict[str, Any]] = []
                for candidate_id in candidate_ids:
                    rank_payload = filtered_rank_desc(
                        scores=scores_by_candidate[candidate_id],
                        truth_front_index=int(truth_front_index),
                        truth_pair_index=int(truth_pair_index),
                        front_keep=front_keep,
                    )
                    row = {
                        "phase": str(args.phase),
                        "issue_id": issue_id,
                        "draw_date": draw_date,
                        "is_right_tail_sample": issue_id in right_tail_issue_ids,
                        "skeleton_candidate_id": str(args.skeleton_candidate_id),
                        "support_window": support_window,
                        "skeleton_level": int(level),
                        "extension_level": str(extension_level),
                        "rank_candidate_id": candidate_id,
                        "truth_front": truth_front,
                        "truth_back": truth_back,
                        "base_truth_rank": base_rank_by_candidate[candidate_id],
                        "base_truth_rank_improved_by": (
                            int(base_rank_by_candidate[candidate_id]) - int(rank_payload["filtered_truth_rank"])
                            if base_rank_by_candidate[candidate_id] is not None
                            and rank_payload["filtered_truth_rank"] is not None
                            else None
                        ),
                        "kept_front_count": int(mask_payload["kept_front_count"]),
                        "kept_front_share": mask_payload["kept_front_share"],
                        "kept_ticket_count": int(rank_payload["kept_ticket_count"]),
                        "total_front_count": int(fronts.shape[0]),
                        "total_ticket_count": total_ticket_count,
                        **rank_payload,
                    }
                    candidate_rows_out.append(row)
                    level_candidate_rows.append(row)

                best_row = min(
                    [row for row in level_candidate_rows if row["filtered_truth_rank"] is not None],
                    key=lambda item: int(item["filtered_truth_rank"]),
                    default=None,
                )
                source_row = next(
                    row for row in level_candidate_rows if row["rank_candidate_id"] == str(args.skeleton_candidate_id)
                )
                for track_id, selected in (
                    ("source_candidate", source_row),
                    ("best_across_rank_candidates", best_row),
                ):
                    if selected is None:
                        selected = dict(source_row)
                        selected["filtered_truth_rank"] = None
                        selected["truth_front_kept"] = False
                    track_row = dict(selected)
                    track_row["track_id"] = track_id
                    issue_rows_out.append(track_row)
                    grouped[(int(level), str(extension_level), track_id, "all")].append(track_row)
                    if issue_id in right_tail_issue_ids:
                        grouped[(int(level), str(extension_level), track_id, "right_tail")].append(track_row)

    summary_rows: list[dict[str, Any]] = []
    for level in levels:
        for extension_level in extension_levels:
            for track_id in ("source_candidate", "best_across_rank_candidates"):
                summary_rows.append(
                    {
                        "skeleton_level": int(level),
                        "extension_level": str(extension_level),
                        "track_id": track_id,
                        "all_issues": summarize(grouped[(int(level), str(extension_level), track_id, "all")]),
                        "right_tail_samples": summarize(
                            grouped[(int(level), str(extension_level), track_id, "right_tail")]
                        ),
                    }
                )

    best_right_tail = max(
        summary_rows,
        key=lambda row: (
            int(row["right_tail_samples"]["truth_front_kept_count"]),
            int(row["right_tail_samples"]["top1000"]),
            int(row["right_tail_samples"]["top5000"]),
            -float(row["right_tail_samples"]["median_rank"] or 999999999.0),
            -float(row["right_tail_samples"]["avg_kept_ticket_share"] or 1.0),
        ),
    )
    best_key = (
        int(best_right_tail["skeleton_level"]),
        str(best_right_tail["extension_level"]),
        str(best_right_tail["track_id"]),
        "right_tail",
    )
    best_right_tail_rows = grouped[best_key]

    return {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "source_file": str(runtime["source_file"]),
        "source_hash": runtime["source_hash"],
        "base_report": str(runtime["base_report"]),
        "period": {"phase": str(args.phase), "start": str(args.start), "end": str(args.end)},
        "base_window_keys": runtime["base_window_keys"],
        "base_tail_feature_keys": runtime["base_tail_feature_keys"],
        "base_entity_feature_keys": runtime["base_entity_feature_keys"],
        "skeleton_rule": {
            "skeleton_candidate_id": str(args.skeleton_candidate_id),
            "support_window": support_window,
            "support_rank_rule": "front4 ranked by support count in top front5 extensions, tie by max extension score",
            "cut_rule": "kill every front5 ticket that does not contain a protected front4 skeleton; optional extension_level keeps only top-M front5 extensions per protected skeleton",
            "back_zone": "not filtered in this experiment",
        },
        "front4_space_count": int(front4_payload["skeletons"].shape[0]),
        "front5_space_count": int(fronts.shape[0]),
        "full_ticket_space_count": total_ticket_count,
        "rank_candidate_ids": candidate_ids,
        "skeleton_levels": levels,
        "extension_levels": extension_levels,
        "right_tail_issue_ids": sorted(right_tail_issue_ids),
        "summary_rows": summary_rows,
        "best_right_tail_config": {
            "skeleton_level": int(best_right_tail["skeleton_level"]),
            "extension_level": str(best_right_tail["extension_level"]),
            "track_id": str(best_right_tail["track_id"]),
            "right_tail_samples": best_right_tail["right_tail_samples"],
            "all_issues": best_right_tail["all_issues"],
        },
        "best_right_tail_issue_rows": best_right_tail_rows,
        "issue_rows": issue_rows_out,
        "candidate_rows": candidate_rows_out,
    }


def markdown_report(payload: dict[str, Any]) -> str:
    lines = [
        "# Front4 Garbage Cut Experiment",
        "",
        f"- created_at: {payload['created_at']}",
        f"- period: {payload['period']['phase']} {payload['period']['start']} ~ {payload['period']['end']}",
        f"- skeleton_rule: {payload['skeleton_rule']}",
        f"- front4_space_count: {payload['front4_space_count']}",
        f"- front5_space_count: {payload['front5_space_count']}",
        f"- full_ticket_space_count: {payload['full_ticket_space_count']}",
        f"- right_tail_issue_ids: {payload['right_tail_issue_ids']}",
        "",
        "## Best Right-Tail Config",
        "",
        f"- skeleton_level: {payload['best_right_tail_config']['skeleton_level']}",
        f"- extension_level: {payload['best_right_tail_config']['extension_level']}",
        f"- track_id: {payload['best_right_tail_config']['track_id']}",
        f"- right_tail_samples: {payload['best_right_tail_config']['right_tail_samples']}",
        f"- all_issues: {payload['best_right_tail_config']['all_issues']}",
        "",
        "## Summary",
        "",
        "| skeleton_level | extension | track | right kept | right killed | right top1000 | right top5000 | right median | kept ticket share | all kept | all killed | all top5000 |",
        "|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in sorted(
        payload["summary_rows"],
        key=lambda item: (
            int(item["skeleton_level"]),
            str(item["extension_level"]),
            str(item["track_id"]),
        ),
    ):
        right = row["right_tail_samples"]
        all_issues = row["all_issues"]
        lines.append(
            f"| {row['skeleton_level']} | {row['extension_level']} | {row['track_id']} | "
            f"{right['truth_front_kept_count']} | "
            f"{right['truth_front_killed_count']} | {right['top1000']} | {right['top5000']} | "
            f"{right['median_rank']} | {right['avg_kept_ticket_share']} | "
            f"{all_issues['truth_front_kept_count']} | {all_issues['truth_front_killed_count']} | {all_issues['top5000']} |"
        )
    lines.extend(
        [
            "",
            "## Best Right-Tail Issue Rows",
            "",
            "| issue | level | extension | track | rank_candidate | base_rank | filtered_rank | improved_by | kept_front | kept_ticket_share | truth_front | truth_back |",
            "|---|---:|---:|---|---|---:|---:|---:|---:|---:|---|---|",
        ]
    )
    for row in payload["best_right_tail_issue_rows"]:
        lines.append(
            f"| {row['issue_id']} | {row['skeleton_level']} | {row['extension_level']} | "
            f"{row['track_id']} | {row['rank_candidate_id']} | "
            f"{row['base_truth_rank']} | {row['filtered_truth_rank']} | {row['base_truth_rank_improved_by']} | "
            f"{row['kept_front_count']} | {round_float(row['kept_ticket_count'] / row['total_ticket_count'], 9)} | "
            f"{row['truth_front']} | {row['truth_back']} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Cut left-tail garbage tickets by pre-draw front4 skeleton protection.")
    parser.add_argument("--source-file", default=None)
    parser.add_argument("--base-report", default=str(DEFAULT_BASE_REPORT))
    parser.add_argument("--phase", default="validation")
    parser.add_argument("--start", default="2026-01-01")
    parser.add_argument("--end", default="2026-12-31")
    parser.add_argument("--back-weight", type=float, default=3.0)
    parser.add_argument("--issue-rows", default=str(TOPK_OUTPUT_DIR / "candidate_pool_topk_issue_rows_latest.jsonl"))
    parser.add_argument("--skeleton-candidate-id", default="clean_release_adjusted")
    parser.add_argument("--support-window", type=int, default=5000)
    parser.add_argument("--skeleton-levels", default="100,200,500,1000,2000,5000")
    parser.add_argument("--extension-levels", default="all,20,10,5,3,1")
    parser.add_argument("--rank-candidate-ids", default=",".join(str(item["candidate_id"]) for item in STRATEGY_VARIANTS))
    args = parser.parse_args()

    payload = build_payload(args)
    run_dir = OUTPUT_DIR / ("front4_garbage_cut_experiment_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
    run_dir.mkdir(parents=True, exist_ok=True)
    json_path = run_dir / "front4_garbage_cut_experiment.json"
    md_path = run_dir / "front4_garbage_cut_experiment.md"
    issue_rows_path = run_dir / "front4_garbage_cut_issue_rows.jsonl"
    candidate_rows_path = run_dir / "front4_garbage_cut_candidate_rows.jsonl"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(markdown_report(payload), encoding="utf-8")
    write_jsonl(issue_rows_path, payload["issue_rows"])
    write_jsonl(candidate_rows_path, payload["candidate_rows"])

    latest_json = OUTPUT_DIR / "front4_garbage_cut_experiment_latest.json"
    latest_md = OUTPUT_DIR / "front4_garbage_cut_experiment_latest.md"
    latest_issue_rows = OUTPUT_DIR / "front4_garbage_cut_issue_rows_latest.jsonl"
    latest_candidate_rows = OUTPUT_DIR / "front4_garbage_cut_candidate_rows_latest.jsonl"
    latest_json.write_text(json_path.read_text(encoding="utf-8"), encoding="utf-8")
    latest_md.write_text(md_path.read_text(encoding="utf-8"), encoding="utf-8")
    latest_issue_rows.write_text(issue_rows_path.read_text(encoding="utf-8"), encoding="utf-8")
    latest_candidate_rows.write_text(candidate_rows_path.read_text(encoding="utf-8"), encoding="utf-8")

    print(
        json.dumps(
            {
                "latest_json": str(latest_json),
                "latest_md": str(latest_md),
                "latest_issue_rows": str(latest_issue_rows),
                "latest_candidate_rows": str(latest_candidate_rows),
                "best_right_tail_config": payload["best_right_tail_config"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
