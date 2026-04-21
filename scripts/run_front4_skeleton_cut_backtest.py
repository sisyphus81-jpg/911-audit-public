from __future__ import annotations

import argparse
import json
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

from scripts.run_candidate_pool_topk_ceiling_review import variant_total_scores
from scripts.run_front4_garbage_cut_experiment import build_front_keep_masks, build_skeleton_to_front_indices
from scripts.run_front4_skeleton_recall_audit import build_front4_index, round_float
from scripts.run_right_tail_gap_diagnostics import OUTPUT_DIR, build_runtime, write_jsonl
from scripts.run_strategy_review import (
    DEFAULT_BASE_REPORT,
    STRATEGY_VARIANTS,
    is_close,
    is_high_grade,
    priority_score,
)
from scripts.run_window_combo_feature_top3_exact import PAIR_ARRAY


def parse_periods(value: str) -> list[dict[str, str]]:
    periods: list[dict[str, str]] = []
    for item in str(value).split(","):
        item = item.strip()
        if not item:
            continue
        parts = item.split(":")
        if len(parts) != 3:
            raise SystemExit(f"Bad period spec: {item}; expected label:start:end")
        periods.append({"label": parts[0], "start": parts[1], "end": parts[2]})
    return periods


def select_top(scores: np.ndarray, front_keep: np.ndarray | None = None) -> tuple[int, int, float] | None:
    if front_keep is None:
        flat = scores.ravel()
        finite = np.isfinite(flat)
        if not bool(np.any(finite)):
            return None
        flat_index = int(np.argmax(flat))
    else:
        keep_scores = np.where(front_keep[:, None], scores, -np.inf)
        flat = keep_scores.ravel()
        finite = np.isfinite(flat)
        if not bool(np.any(finite)):
            return None
        flat_index = int(np.argmax(flat))
    pair_count = int(scores.shape[1])
    front_index = int(flat_index // pair_count)
    pair_index = int(flat_index % pair_count)
    return front_index, pair_index, float(flat[flat_index])


def select_front4_priority(scores: np.ndarray, front_priority_rank: np.ndarray) -> tuple[int, int, float, int] | None:
    valid_front = front_priority_rank < np.iinfo(np.int32).max
    if not bool(np.any(valid_front)):
        return None
    finite_by_front = np.any(np.isfinite(scores), axis=1)
    valid_front = valid_front & finite_by_front
    if not bool(np.any(valid_front)):
        return None
    best_front4_rank = int(np.min(front_priority_rank[valid_front]))
    front_mask = front_priority_rank == best_front4_rank
    keep_scores = np.where(front_mask[:, None], scores, -np.inf)
    flat = keep_scores.ravel()
    if not bool(np.any(np.isfinite(flat))):
        return None
    flat_index = int(np.argmax(flat))
    pair_count = int(scores.shape[1])
    front_index = int(flat_index // pair_count)
    pair_index = int(flat_index % pair_count)
    return front_index, pair_index, float(flat[flat_index]), best_front4_rank + 1


def front_priority_rank_from_top_skeletons(
    *,
    front_to_skeleton_ids: np.ndarray,
    top_skeleton_ids: np.ndarray,
    skeleton_count: int,
) -> np.ndarray:
    missing = np.iinfo(np.int32).max
    skeleton_rank = np.full(int(skeleton_count), missing, dtype=np.int32)
    skeleton_rank[top_skeleton_ids.astype(np.int32)] = np.arange(int(top_skeleton_ids.size), dtype=np.int32)
    return np.min(skeleton_rank[front_to_skeleton_ids], axis=1).astype(np.int32)


def evaluate_ticket(
    *,
    phase: str,
    issue_id: str,
    draw_date: str,
    track_id: str,
    candidate_id: str,
    filter_id: str,
    score: float,
    front_index: int,
    pair_index: int,
    fronts: np.ndarray,
    truth_front: tuple[int, ...],
    truth_back: tuple[int, ...],
    payout_table: np.ndarray,
    prize_level_table: np.ndarray,
    kept_front_count: int | None,
    kept_front_share: float | None,
    selected_front4_rank: int | None = None,
) -> dict[str, Any]:
    ticket_front = tuple(int(value) for value in fronts[int(front_index)].tolist())
    ticket_back = tuple(int(value) for value in PAIR_ARRAY[int(pair_index)].tolist())
    front_hits = int(len(set(ticket_front) & set(truth_front)))
    back_hits = int(len(set(ticket_back) & set(truth_back)))
    prize_level = int(prize_level_table[front_hits, back_hits])
    revenue = float(payout_table[front_hits, back_hits])
    profit = revenue - 2.0
    return {
        "phase": phase,
        "issue_id": issue_id,
        "draw_date": draw_date,
        "track_id": track_id,
        "candidate_id": candidate_id,
        "filter_id": filter_id,
        "ticket_front": list(ticket_front),
        "ticket_back": list(ticket_back),
        "ticket_key": f"{','.join(str(v) for v in ticket_front)}|{','.join(str(v) for v in ticket_back)}",
        "selection_score_log": round_float(score),
        "front_index": int(front_index),
        "pair_index": int(pair_index),
        "truth_front": list(truth_front),
        "truth_back": list(truth_back),
        "front_hits": front_hits,
        "back_hits": back_hits,
        "hit_pattern": f"{front_hits}+{back_hits}",
        "prize_level": prize_level,
        "ticket_revenue": round_float(revenue),
        "ticket_profit": round_float(profit),
        "priority_score": priority_score(front_hits, back_hits, prize_level, revenue),
        "is_win": bool(prize_level > 0),
        "is_high_grade": is_high_grade(front_hits, back_hits),
        "is_close": is_close(front_hits, back_hits),
        "kept_front_count": kept_front_count,
        "kept_front_share": kept_front_share,
        "selected_front4_rank": selected_front4_rank,
    }


def summarize_track(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {
            "issue_count": 0,
            "total_cost": 0.0,
            "total_revenue": 0.0,
            "total_profit": 0.0,
            "winning_ticket_count": 0,
        }
    total_cost = 2.0 * len(rows)
    total_revenue = sum(float(row["ticket_revenue"]) for row in rows)
    total_profit = sum(float(row["ticket_profit"]) for row in rows)
    prize_counts = Counter(str(row["prize_level"]) for row in rows if int(row["prize_level"]) > 0)
    hit_counts = Counter(str(row["hit_pattern"]) for row in rows)
    return {
        "issue_count": len(rows),
        "total_cost": round_float(total_cost),
        "total_revenue": round_float(total_revenue),
        "total_profit": round_float(total_profit),
        "winning_ticket_count": int(sum(1 for row in rows if bool(row["is_win"]))),
        "high_grade_hit_count": int(sum(1 for row in rows if bool(row["is_high_grade"]))),
        "close_count": int(sum(1 for row in rows if bool(row["is_close"]))),
        "front4_plus_count": int(sum(1 for row in rows if int(row["front_hits"]) >= 4)),
        "front5_count": int(sum(1 for row in rows if int(row["front_hits"]) == 5)),
        "back_full_count": int(sum(1 for row in rows if int(row["back_hits"]) == 2)),
        "avg_front_hits": round_float(float(np.mean([int(row["front_hits"]) for row in rows])), 6),
        "avg_back_hits": round_float(float(np.mean([int(row["back_hits"]) for row in rows])), 6),
        "prize_level_counts": dict(sorted(prize_counts.items(), key=lambda item: int(item[0]))),
        "hit_pattern_counts": dict(hit_counts.most_common()),
        "avg_kept_front_count": round_float(
            float(np.mean([int(row["kept_front_count"]) for row in rows if row["kept_front_count"] is not None])), 3
        )
        if any(row["kept_front_count"] is not None for row in rows)
        else None,
        "avg_kept_front_share": round_float(
            float(np.mean([float(row["kept_front_share"]) for row in rows if row["kept_front_share"] is not None])), 9
        )
        if any(row["kept_front_share"] is not None for row in rows)
        else None,
    }


def build_period_payload(
    *,
    args: argparse.Namespace,
    period: dict[str, str],
) -> dict[str, Any]:
    runtime_args = SimpleNamespace(
        source_file=args.source_file,
        base_report=args.base_report,
        phase=period["label"],
        start=period["start"],
        end=period["end"],
    )
    runtime = build_runtime(runtime_args)
    variant_by_id = {str(item["candidate_id"]): item for item in STRATEGY_VARIANTS}
    candidate_ids = [item.strip() for item in str(args.candidate_ids).split(",") if item.strip()]
    if not candidate_ids:
        candidate_ids = list(variant_by_id)
    missing = [candidate_id for candidate_id in candidate_ids if candidate_id not in variant_by_id]
    if missing:
        raise SystemExit(f"Unknown candidate_ids: {missing}")
    if str(args.skeleton_candidate_id) not in variant_by_id:
        raise SystemExit(f"Unknown skeleton_candidate_id: {args.skeleton_candidate_id}")

    skeleton_level = int(args.skeleton_level)
    support_window = int(args.support_window)
    extension_level = str(args.extension_level).strip().lower()
    if extension_level != "all":
        extension_level = str(int(extension_level))

    fronts = runtime["entity_selector"]["fronts"]
    front4_payload = build_front4_index(fronts)
    skeleton_to_front_indices = build_skeleton_to_front_indices(
        front4_payload["front_to_skeleton_ids"],
        int(front4_payload["skeletons"].shape[0]),
    )
    issue_ids = [str(value) for value in runtime["entity_cache"]["issue_ids"].tolist()]
    draw_dates = [str(value) for value in runtime["entity_cache"]["draw_date_strs"].tolist()]
    truth_fronts = runtime["entity_cache"]["truth_fronts"]
    truth_backs = runtime["entity_cache"]["truth_backs"]

    rows: list[dict[str, Any]] = []
    rows_by_track: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    skeleton_variant = variant_by_id[str(args.skeleton_candidate_id)]

    for row_index, issue_id in enumerate(issue_ids):
        draw_date = draw_dates[row_index]
        keep_payload = build_front_keep_masks(
            row_index=row_index,
            skeleton_variant=skeleton_variant,
            runtime=runtime,
            front4_payload=front4_payload,
            skeleton_to_front_indices=skeleton_to_front_indices,
            levels=[skeleton_level],
            extension_levels=[extension_level],
            support_window=support_window,
        )[(skeleton_level, extension_level)]
        front_keep = keep_payload["front_keep"]
        front_priority_rank = front_priority_rank_from_top_skeletons(
            front_to_skeleton_ids=front4_payload["front_to_skeleton_ids"],
            top_skeleton_ids=keep_payload["top_skeleton_ids"],
            skeleton_count=int(front4_payload["skeletons"].shape[0]),
        )
        kept_front_count = int(keep_payload["kept_front_count"])
        kept_front_share = float(keep_payload["kept_front_share"])
        truth_front = tuple(int(value) for value in truth_fronts[row_index].tolist())
        truth_back = tuple(int(value) for value in truth_backs[row_index].tolist())

        best_no_cut: dict[str, Any] | None = None
        best_cut: dict[str, Any] | None = None
        best_priority: dict[str, Any] | None = None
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
            no_cut_selection = select_top(scores, None)
            cut_selection = select_top(scores, front_keep)
            priority_selection = select_front4_priority(scores, front_priority_rank)
            if no_cut_selection is not None:
                front_index, pair_index, score = no_cut_selection
                row = evaluate_ticket(
                    phase=period["label"],
                    issue_id=issue_id,
                    draw_date=draw_date,
                    track_id=f"{candidate_id}::no_cut",
                    candidate_id=candidate_id,
                    filter_id="no_cut",
                    score=score,
                    front_index=front_index,
                    pair_index=pair_index,
                    fronts=fronts,
                    truth_front=truth_front,
                    truth_back=truth_back,
                    payout_table=runtime["entity_cache"]["payout_tables"][row_index],
                    prize_level_table=runtime["entity_cache"]["prize_level_tables"][row_index],
                    kept_front_count=None,
                    kept_front_share=None,
                    selected_front4_rank=None,
                )
                rows.append(row)
                rows_by_track[row["track_id"]].append(row)
                if best_no_cut is None or float(row["selection_score_log"]) > float(best_no_cut["selection_score_log"]):
                    best_no_cut = dict(row)
            if cut_selection is not None:
                front_index, pair_index, score = cut_selection
                row = evaluate_ticket(
                    phase=period["label"],
                    issue_id=issue_id,
                    draw_date=draw_date,
                    track_id=f"{candidate_id}::front4_cut",
                    candidate_id=candidate_id,
                    filter_id=f"front4_top{skeleton_level}_support{support_window}_ext{extension_level}",
                    score=score,
                    front_index=front_index,
                    pair_index=pair_index,
                    fronts=fronts,
                    truth_front=truth_front,
                    truth_back=truth_back,
                    payout_table=runtime["entity_cache"]["payout_tables"][row_index],
                    prize_level_table=runtime["entity_cache"]["prize_level_tables"][row_index],
                    kept_front_count=kept_front_count,
                    kept_front_share=kept_front_share,
                    selected_front4_rank=None,
                )
                rows.append(row)
                rows_by_track[row["track_id"]].append(row)
                if best_cut is None or float(row["selection_score_log"]) > float(best_cut["selection_score_log"]):
                    best_cut = dict(row)
            if priority_selection is not None:
                front_index, pair_index, score, selected_front4_rank = priority_selection
                row = evaluate_ticket(
                    phase=period["label"],
                    issue_id=issue_id,
                    draw_date=draw_date,
                    track_id=f"{candidate_id}::front4_priority",
                    candidate_id=candidate_id,
                    filter_id=f"front4_priority_top{skeleton_level}_support{support_window}_ext{extension_level}",
                    score=score,
                    front_index=front_index,
                    pair_index=pair_index,
                    fronts=fronts,
                    truth_front=truth_front,
                    truth_back=truth_back,
                    payout_table=runtime["entity_cache"]["payout_tables"][row_index],
                    prize_level_table=runtime["entity_cache"]["prize_level_tables"][row_index],
                    kept_front_count=kept_front_count,
                    kept_front_share=kept_front_share,
                    selected_front4_rank=int(selected_front4_rank),
                )
                rows.append(row)
                rows_by_track[row["track_id"]].append(row)
                if best_priority is None or (
                    int(row["selected_front4_rank"] or 999999) < int(best_priority["selected_front4_rank"] or 999999)
                    or (
                        int(row["selected_front4_rank"] or 999999)
                        == int(best_priority["selected_front4_rank"] or 999999)
                        and float(row["selection_score_log"]) > float(best_priority["selection_score_log"])
                    )
                ):
                    best_priority = dict(row)

        if best_no_cut is not None:
            best_no_cut["track_id"] = "best_score_across_candidates::no_cut"
            rows.append(best_no_cut)
            rows_by_track[best_no_cut["track_id"]].append(best_no_cut)
        if best_cut is not None:
            best_cut["track_id"] = "best_score_across_candidates::front4_cut"
            rows.append(best_cut)
            rows_by_track[best_cut["track_id"]].append(best_cut)
        if best_priority is not None:
            best_priority["track_id"] = "best_front4_priority_across_candidates::front4_priority"
            rows.append(best_priority)
            rows_by_track[best_priority["track_id"]].append(best_priority)

    summaries = {
        track_id: summarize_track(track_rows)
        for track_id, track_rows in sorted(rows_by_track.items(), key=lambda item: item[0])
    }
    comparison_rows: list[dict[str, Any]] = []
    for candidate_id in [*candidate_ids, "best_score_across_candidates"]:
        before = summaries.get(f"{candidate_id}::no_cut")
        after = summaries.get(f"{candidate_id}::front4_cut")
        if before is None or after is None:
            continue
        comparison_rows.append(
            {
                "candidate_id": candidate_id,
                "no_cut_profit": before["total_profit"],
                "front4_cut_profit": after["total_profit"],
                "profit_delta": round_float(float(after["total_profit"]) - float(before["total_profit"])),
                "no_cut_wins": before["winning_ticket_count"],
                "front4_cut_wins": after["winning_ticket_count"],
                "win_delta": int(after["winning_ticket_count"]) - int(before["winning_ticket_count"]),
                "no_cut_high_grade": before["high_grade_hit_count"],
                "front4_cut_high_grade": after["high_grade_hit_count"],
                "high_grade_delta": int(after["high_grade_hit_count"]) - int(before["high_grade_hit_count"]),
                "no_cut_close": before["close_count"],
                "front4_cut_close": after["close_count"],
                "close_delta": int(after["close_count"]) - int(before["close_count"]),
            }
        )
    for candidate_id in [*candidate_ids, "best_front4_priority_across_candidates"]:
        before = summaries.get(f"{candidate_id}::no_cut")
        if before is None and candidate_id == "best_front4_priority_across_candidates":
            before = summaries.get("best_score_across_candidates::no_cut")
        after = summaries.get(f"{candidate_id}::front4_priority")
        if before is None or after is None:
            continue
        comparison_rows.append(
            {
                "candidate_id": f"{candidate_id}::priority",
                "no_cut_profit": before["total_profit"],
                "front4_cut_profit": after["total_profit"],
                "profit_delta": round_float(float(after["total_profit"]) - float(before["total_profit"])),
                "no_cut_wins": before["winning_ticket_count"],
                "front4_cut_wins": after["winning_ticket_count"],
                "win_delta": int(after["winning_ticket_count"]) - int(before["winning_ticket_count"]),
                "no_cut_high_grade": before["high_grade_hit_count"],
                "front4_cut_high_grade": after["high_grade_hit_count"],
                "high_grade_delta": int(after["high_grade_hit_count"]) - int(before["high_grade_hit_count"]),
                "no_cut_close": before["close_count"],
                "front4_cut_close": after["close_count"],
                "close_delta": int(after["close_count"]) - int(before["close_count"]),
            }
        )

    return {
        "phase": period["label"],
        "period_start": period["start"],
        "period_end": period["end"],
        "actual_issue_count": len(issue_ids),
        "actual_start_issue": issue_ids[0] if issue_ids else None,
        "actual_end_issue": issue_ids[-1] if issue_ids else None,
        "actual_start_date": draw_dates[0] if draw_dates else None,
        "actual_end_date": draw_dates[-1] if draw_dates else None,
        "skeleton_rule": {
            "skeleton_candidate_id": str(args.skeleton_candidate_id),
            "skeleton_level": skeleton_level,
            "support_window": support_window,
            "extension_level": extension_level,
            "cut_rule": "only keep tickets whose front5 contains at least one protected front4 skeleton",
        },
        "candidate_ids": candidate_ids,
        "track_summaries": summaries,
        "comparison_rows": comparison_rows,
        "ticket_rows": rows,
    }


def markdown_report(payload: dict[str, Any]) -> str:
    lines = [
        "# Front4 Skeleton Cut Backtest",
        "",
        f"- created_at: {payload['created_at']}",
        f"- source_file: {payload['source_file']}",
        f"- source_latest_issue: {payload['source_latest_issue']}",
        f"- source_latest_draw_date: {payload['source_latest_draw_date']}",
        f"- skeleton_rule: {payload['skeleton_rule']}",
        "",
    ]
    for period in payload["periods"]:
        lines.extend(
            [
                f"## {period['phase']}",
                "",
                f"- requested: {period['period_start']} ~ {period['period_end']}",
                f"- actual: {period['actual_start_issue']} {period['actual_start_date']} ~ {period['actual_end_issue']} {period['actual_end_date']}",
                f"- issue_count: {period['actual_issue_count']}",
                "",
                "| candidate | no_cut profit | cut profit | delta | no_cut wins | cut wins | win delta | no_cut high | cut high | no_cut close | cut close |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for row in period["comparison_rows"]:
            lines.append(
                f"| {row['candidate_id']} | {row['no_cut_profit']} | {row['front4_cut_profit']} | "
                f"{row['profit_delta']} | {row['no_cut_wins']} | {row['front4_cut_wins']} | "
                f"{row['win_delta']} | {row['no_cut_high_grade']} | {row['front4_cut_high_grade']} | "
                f"{row['no_cut_close']} | {row['front4_cut_close']} |"
            )
        lines.extend(["", "### Track Details", ""])
        lines.append(
            "| track | cost | revenue | profit | wins | high | close | front4+ | front5 | back2 | prize_counts | hit_counts |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|")
        for track_id, summary in period["track_summaries"].items():
            lines.append(
                f"| {track_id} | {summary['total_cost']} | {summary['total_revenue']} | "
                f"{summary['total_profit']} | {summary['winning_ticket_count']} | "
                f"{summary['high_grade_hit_count']} | {summary['close_count']} | "
                f"{summary['front4_plus_count']} | {summary['front5_count']} | {summary['back_full_count']} | "
                f"{summary['prize_level_counts']} | {summary['hit_pattern_counts']} |"
            )
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Strict backtest for front4 skeleton cut integration.")
    parser.add_argument("--source-file", default=None)
    parser.add_argument("--base-report", default=str(DEFAULT_BASE_REPORT))
    parser.add_argument(
        "--periods",
        default="2025:2025-01-01:2025-12-31,2026:2026-01-01:2026-12-31",
    )
    parser.add_argument("--candidate-ids", default=",".join(str(item["candidate_id"]) for item in STRATEGY_VARIANTS))
    parser.add_argument("--skeleton-candidate-id", default="clean_release_adjusted")
    parser.add_argument("--support-window", type=int, default=5000)
    parser.add_argument("--skeleton-level", type=int, default=2000)
    parser.add_argument("--extension-level", default="all")
    parser.add_argument("--back-weight", type=float, default=3.0)
    args = parser.parse_args()

    started = time.perf_counter()
    periods = parse_periods(args.periods)
    period_payloads = [build_period_payload(args=args, period=period) for period in periods]
    first_runtime = build_runtime(
        SimpleNamespace(
            source_file=args.source_file,
            base_report=args.base_report,
            phase=periods[-1]["label"],
            start=periods[-1]["start"],
            end=periods[-1]["end"],
        )
    )
    payload = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "runtime_sec": round_float(time.perf_counter() - started, 3),
        "source_file": str(first_runtime["source_file"]),
        "source_hash": first_runtime["source_hash"],
        "source_latest_issue": str(first_runtime["entity_cache"]["issue_ids"][-1]) if len(first_runtime["entity_cache"]["issue_ids"]) else None,
        "source_latest_draw_date": str(first_runtime["entity_cache"]["draw_date_strs"][-1]) if len(first_runtime["entity_cache"]["draw_date_strs"]) else None,
        "base_report": str(first_runtime["base_report"]),
        "base_window_keys": first_runtime["base_window_keys"],
        "base_tail_feature_keys": first_runtime["base_tail_feature_keys"],
        "base_entity_feature_keys": first_runtime["base_entity_feature_keys"],
        "skeleton_rule": period_payloads[0]["skeleton_rule"] if period_payloads else {},
        "periods": period_payloads,
    }

    run_dir = OUTPUT_DIR / ("front4_skeleton_cut_backtest_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
    run_dir.mkdir(parents=True, exist_ok=True)
    json_path = run_dir / "front4_skeleton_cut_backtest.json"
    md_path = run_dir / "front4_skeleton_cut_backtest.md"
    rows_path = run_dir / "front4_skeleton_cut_backtest_rows.jsonl"
    all_rows = [row for period in period_payloads for row in period["ticket_rows"]]
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(markdown_report(payload), encoding="utf-8")
    write_jsonl(rows_path, all_rows)

    latest_json = OUTPUT_DIR / "front4_skeleton_cut_backtest_latest.json"
    latest_md = OUTPUT_DIR / "front4_skeleton_cut_backtest_latest.md"
    latest_rows = OUTPUT_DIR / "front4_skeleton_cut_backtest_rows_latest.jsonl"
    latest_json.write_text(json_path.read_text(encoding="utf-8"), encoding="utf-8")
    latest_md.write_text(md_path.read_text(encoding="utf-8"), encoding="utf-8")
    latest_rows.write_text(rows_path.read_text(encoding="utf-8"), encoding="utf-8")

    print(
        json.dumps(
            {
                "latest_json": str(latest_json),
                "latest_md": str(latest_md),
                "latest_rows": str(latest_rows),
                "runtime_sec": payload["runtime_sec"],
                "periods": [
                    {
                        "phase": period["phase"],
                        "actual_issue_count": period["actual_issue_count"],
                        "comparison_rows": period["comparison_rows"],
                    }
                    for period in period_payloads
                ],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
