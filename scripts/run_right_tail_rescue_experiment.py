from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime
from itertools import combinations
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
from scripts.run_window_combo_feature_top3_exact import EPS, PAIR_ARRAY


def parse_int_levels(raw: str) -> list[int]:
    values = sorted({int(item.strip()) for item in str(raw).split(",") if item.strip()})
    if not values:
        raise ValueError("at least one level is required")
    if any(value < 1 for value in values):
        raise ValueError("levels must be positive integers")
    return values


def round_float(value: Any, digits: int = 6) -> float | None:
    if value is None:
        return None
    value = float(value)
    if not np.isfinite(value):
        return None
    return round(value, digits)


def pair_indices_by_singleton() -> dict[int, list[int]]:
    output: dict[int, list[int]] = {number: [] for number in range(1, 13)}
    for index, pair in enumerate(PAIR_ARRAY.tolist()):
        a, b = int(pair[0]), int(pair[1])
        output[a].append(int(index))
        output[b].append(int(index))
    return output


PAIR_INDICES_BY_SINGLETON = pair_indices_by_singleton()
PAIR_INDEX_BY_TICKET = {
    tuple(int(value) for value in pair.tolist()): int(index)
    for index, pair in enumerate(PAIR_ARRAY)
}


def back_singleton_score_rows(
    *,
    row_index: int,
    entity_cache: dict[str, np.ndarray],
    aux_cache: dict[str, np.ndarray],
) -> list[dict[str, Any]]:
    pair_raw = np.maximum(entity_cache["pair_raw"][row_index], EPS)
    pair_logs = np.log(pair_raw)
    singleton_bonus = aux_cache["back_singleton_bonus"][row_index]
    rows: list[dict[str, Any]] = []
    for number in range(1, 13):
        indices = PAIR_INDICES_BY_SINGLETON[number]
        logs = np.asarray([float(pair_logs[index]) for index in indices], dtype=np.float64)
        sorted_logs = np.sort(logs)[::-1]
        top3 = float(np.mean(sorted_logs[:3]))
        mean = float(np.mean(logs))
        max_log = float(sorted_logs[0])
        aux = float(singleton_bonus[number - 1])
        rows.append(
            {
                "number": number,
                "pair_top3_log": round_float(top3),
                "pair_mean_log": round_float(mean),
                "pair_max_log": round_float(max_log),
                "aux_singleton": round_float(aux),
                "blend_top3_aux": round_float(top3 + aux),
                "blend_max_aux": round_float(max_log + aux),
            }
        )
    return rows


def rank_singletons(score_rows: list[dict[str, Any]], mode: str) -> list[dict[str, Any]]:
    ranked = sorted(
        score_rows,
        key=lambda row: (float(row[mode]), int(row["number"])),
        reverse=True,
    )
    output: list[dict[str, Any]] = []
    for rank, row in enumerate(ranked, start=1):
        item = dict(row)
        item["rank"] = rank
        item["score_mode"] = mode
        item["score"] = row[mode]
        output.append(item)
    return output


def pair_rows_from_singletons(
    *,
    ranked_singletons: list[dict[str, Any]],
    top_k: int,
    row_index: int,
    entity_cache: dict[str, np.ndarray],
    mode: str,
    pair_alpha: float,
) -> list[dict[str, Any]]:
    top_numbers = [int(row["number"]) for row in ranked_singletons[:top_k]]
    score_by_number = {int(row["number"]): float(row["score"]) for row in ranked_singletons}
    pair_raw = np.maximum(entity_cache["pair_raw"][row_index], EPS)
    rows: list[dict[str, Any]] = []
    for a, b in combinations(sorted(top_numbers), 2):
        pair_index = PAIR_INDEX_BY_TICKET[(a, b)]
        pair_log = float(np.log(float(pair_raw[pair_index])))
        score = float(score_by_number[a] + score_by_number[b] + pair_alpha * pair_log)
        rows.append(
            {
                "pair": [a, b],
                "pair_index": int(pair_index),
                "score_mode": mode,
                "pair_alpha": float(pair_alpha),
                "score": round_float(score),
                "pair_log": round_float(pair_log),
            }
        )
    rows.sort(key=lambda row: (float(row["score"]), -int(row["pair_index"])), reverse=True)
    for rank, row in enumerate(rows, start=1):
        row["rank"] = rank
    return rows


def front_swap_candidates(
    *,
    near_front: list[int],
    near_pair_index: int,
    row_index: int,
    variant: dict[str, Any],
    runtime: dict[str, Any],
    back_weight: float,
) -> list[dict[str, Any]]:
    near_set = set(int(value) for value in near_front)
    candidates: dict[tuple[int, ...], dict[str, Any]] = {}
    for remove_number in sorted(near_set):
        remaining = sorted(near_set - {remove_number})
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
            candidates[front] = {
                "front": list(front),
                "front_index": int(front_index),
                "remove_number": int(remove_number),
                "add_number": int(add_number),
                "score": components["total_score_log"],
                "front_raw_log": components["components"]["front_raw_log"],
                "tail_front_mask_bonus": components["components"]["tail_front_mask_bonus"],
                "entity_front_pattern_bonus": components["components"]["entity_front_pattern_bonus"],
                "structure": components["structure"],
            }
    rows = list(candidates.values())
    rows.sort(
        key=lambda row: (
            float("-inf") if row["score"] is None else float(row["score"]),
            float("-inf") if row["front_raw_log"] is None else float(row["front_raw_log"]),
        ),
        reverse=True,
    )
    for rank, row in enumerate(rows, start=1):
        row["rank"] = rank
    return rows


def rank_lookup(rows: list[dict[str, Any]], key: str, target: Any) -> dict[str, Any] | None:
    target_key = tuple(target) if isinstance(target, list) else target
    for row in rows:
        value = row[key]
        value_key = tuple(value) if isinstance(value, list) else value
        if value_key == target_key:
            return row
    return None


def summarize_back_modes(rows: list[dict[str, Any]], modes: list[str], topk_levels: list[int]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for mode in modes:
        mode_rows = [row for row in rows if row["singleton_mode"] == mode]
        ranks_by_issue: dict[str, list[int]] = defaultdict(list)
        for row in mode_rows:
            ranks_by_issue[str(row["issue_id"])].append(int(row["truth_singleton_rank"]))
        issue_rank_rows = list(ranks_by_issue.values())
        item: dict[str, Any] = {
            "issue_count": len(issue_rank_rows),
            "avg_true_singleton_rank": round_float(
                np.mean([rank for ranks in issue_rank_rows for rank in ranks])
            ) if issue_rank_rows
            else None,
            "max_true_singleton_rank": max([rank for ranks in issue_rank_rows for rank in ranks], default=None),
        }
        for level in topk_levels:
            item[f"both_truth_in_top{level}_count"] = sum(
                1 for ranks in issue_rank_rows if max(ranks) <= level
            )
            item[f"any_truth_in_top{level}_count"] = sum(
                1 for ranks in issue_rank_rows if min(ranks) <= level
            )
        summary[mode] = item
    return summary


def combined_inclusion_grid(
    *,
    front_rank: int | None,
    pair_rank_by_topk: dict[int, int | None],
    front_levels: list[int],
    back_levels: list[int],
) -> dict[str, Any]:
    grid: dict[str, Any] = {}
    best: dict[str, Any] | None = None
    for front_level in front_levels:
        for back_level in back_levels:
            pair_rank = pair_rank_by_topk.get(back_level)
            pair_count = back_level * (back_level - 1) // 2
            included = front_rank is not None and pair_rank is not None and front_rank <= front_level
            ticket_count = front_level * pair_count
            local_order_rank = None
            if included:
                local_order_rank = (int(front_rank) - 1) * pair_count + int(pair_rank)
                candidate = {
                    "front_topm": int(front_level),
                    "back_topk": int(back_level),
                    "ticket_count": int(ticket_count),
                    "local_order_rank": int(local_order_rank),
                }
                if best is None or (candidate["ticket_count"], candidate["local_order_rank"]) < (
                    best["ticket_count"],
                    best["local_order_rank"],
                ):
                    best = candidate
            grid[f"front{front_level}_back{back_level}"] = {
                "included": bool(included),
                "ticket_count": int(ticket_count),
                "local_order_rank": local_order_rank,
            }
    return {"grid": grid, "minimum_inclusion": best}


def build_experiment(args: argparse.Namespace) -> dict[str, Any]:
    runtime = build_runtime(args)
    issue_rows = read_jsonl(Path(args.issue_rows))
    issue_filter = None
    if args.issues:
        issue_filter = {item.strip() for item in str(args.issues).split(",") if item.strip()}
    selected_rows = choose_right_tail_rows(issue_rows, issue_filter)
    variant_by_id = {str(item["candidate_id"]): item for item in STRATEGY_VARIANTS}
    back_levels = parse_int_levels(args.back_topk_levels)
    front_levels = parse_int_levels(args.front_topm_levels)
    singleton_modes = [item.strip() for item in str(args.singleton_modes).split(",") if item.strip()]
    combined_mode = str(args.combined_singleton_mode)
    if combined_mode not in singleton_modes:
        singleton_modes.append(combined_mode)

    back_mode_rows: list[dict[str, Any]] = []
    issue_details: list[dict[str, Any]] = []
    minimum_counter: Counter[str] = Counter()
    included_under_1000 = 0

    for selected in selected_rows:
        near_row = selected["near_row"]
        issue_id = str(selected["issue_id"])
        row_index = runtime["issue_index_by_id"][issue_id]
        truth_front = [int(value) for value in near_row["truth_front"]]
        truth_back = [int(value) for value in near_row["truth_back"]]
        candidate_id = str(near_row["candidate_id"])
        variant = variant_by_id[candidate_id]

        singleton_scores = back_singleton_score_rows(
            row_index=row_index,
            entity_cache=runtime["entity_cache"],
            aux_cache=runtime["aux_cache"],
        )
        mode_rank_payloads: dict[str, Any] = {}
        for mode in singleton_modes:
            ranked = rank_singletons(singleton_scores, mode)
            rank_by_number = {int(row["number"]): int(row["rank"]) for row in ranked}
            truth_ranks = [rank_by_number[number] for number in truth_back]
            for number in truth_back:
                number_row = next(row for row in ranked if int(row["number"]) == int(number))
                back_mode_rows.append(
                    {
                        "issue_id": issue_id,
                        "draw_date": selected["draw_date"],
                        "singleton_mode": mode,
                        "truth_back_number": int(number),
                        "truth_singleton_rank": int(number_row["rank"]),
                        "truth_singleton_score": number_row["score"],
                    }
                )
            pair_rank_by_topk: dict[int, int | None] = {}
            pair_detail_by_topk: dict[int, dict[str, Any] | None] = {}
            for top_k in back_levels:
                pair_rows = pair_rows_from_singletons(
                    ranked_singletons=ranked,
                    top_k=top_k,
                    row_index=row_index,
                    entity_cache=runtime["entity_cache"],
                    mode=mode,
                    pair_alpha=float(args.pair_alpha),
                )
                pair_row = rank_lookup(pair_rows, "pair", truth_back)
                pair_rank_by_topk[top_k] = int(pair_row["rank"]) if pair_row else None
                pair_detail_by_topk[top_k] = pair_row
            mode_rank_payloads[mode] = {
                "truth_singleton_ranks": truth_ranks,
                "top_numbers_by_level": {
                    str(top_k): [int(row["number"]) for row in ranked[:top_k]]
                    for top_k in back_levels
                },
                "truth_pair_rank_by_topk": pair_rank_by_topk,
                "truth_pair_detail_by_topk": pair_detail_by_topk,
            }

        front_rows = front_swap_candidates(
            near_front=[int(value) for value in near_row["ticket_front"]],
            near_pair_index=int(near_row["pair_index"]),
            row_index=row_index,
            variant=variant,
            runtime=runtime,
            back_weight=float(args.back_weight),
        )
        truth_front_row = rank_lookup(front_rows, "front", truth_front)
        front_rank = int(truth_front_row["rank"]) if truth_front_row else None

        combined_payload = combined_inclusion_grid(
            front_rank=front_rank,
            pair_rank_by_topk=mode_rank_payloads[combined_mode]["truth_pair_rank_by_topk"],
            front_levels=front_levels,
            back_levels=back_levels,
        )
        minimum = combined_payload["minimum_inclusion"]
        if minimum:
            minimum_counter[f"front{minimum['front_topm']}_back{minimum['back_topk']}"] += 1
            if int(minimum["ticket_count"]) <= 1000:
                included_under_1000 += 1
        else:
            minimum_counter["not_included"] += 1

        issue_details.append(
            {
                "issue_id": issue_id,
                "draw_date": selected["draw_date"],
                "candidate_id": candidate_id,
                "hit_pattern": f"{int(near_row['front_hits'])}+{int(near_row['back_hits'])}",
                "near_front": near_row["ticket_front"],
                "near_back": near_row["ticket_back"],
                "truth_front": truth_front,
                "truth_back": truth_back,
                "front_missing_from_near": list_diff(truth_front, near_row["ticket_front"]),
                "front_extra_in_near": list_diff(near_row["ticket_front"], truth_front),
                "back_missing_from_near": list_diff(truth_back, near_row["ticket_back"]),
                "back_extra_in_near": list_diff(near_row["ticket_back"], truth_back),
                "original_near_rank": int(near_row["variant_rank"]),
                "front_one_swap_pool_size": len(front_rows),
                "truth_front_one_swap_rank": front_rank,
                "truth_front_one_swap_row": truth_front_row,
                "back_singleton_modes": mode_rank_payloads,
                "combined_mode": combined_mode,
                "combined_rescue": combined_payload,
            }
        )

    compressed_counts: dict[str, int] = {}
    for front_level in front_levels:
        for back_level in back_levels:
            key = f"front{front_level}_back{back_level}"
            compressed_counts[key] = sum(
                1
                for row in issue_details
                if row["combined_rescue"]["grid"][key]["included"]
            )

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
        "selection_rule": "diagnostic only: current right-tail near-hit rows from candidate_pool_topk_issue_rows_latest",
        "issue_count": len(issue_details),
        "front_topm_levels": front_levels,
        "back_topk_levels": back_levels,
        "singleton_modes": singleton_modes,
        "combined_singleton_mode": combined_mode,
        "pair_alpha": float(args.pair_alpha),
        "back_mode_summary": summarize_back_modes(back_mode_rows, singleton_modes, back_levels),
        "combined_inclusion_counts": compressed_counts,
        "minimum_inclusion_counts": dict(minimum_counter),
        "included_under_1000_count": included_under_1000,
        "issue_details": issue_details,
        "back_singleton_rows": back_mode_rows,
    }


def markdown_report(payload: dict[str, Any]) -> str:
    lines = [
        "# Right-Tail Rescue Experiment",
        "",
        f"- created_at: {payload['created_at']}",
        f"- period: {payload['period']['phase']} {payload['period']['start']} ~ {payload['period']['end']}",
        f"- issue_count: {payload['issue_count']}",
        f"- selection_rule: {payload['selection_rule']}",
        f"- combined_singleton_mode: {payload['combined_singleton_mode']}",
        f"- pair_alpha: {payload['pair_alpha']}",
        f"- included_under_1000_count: {payload['included_under_1000_count']}",
        f"- minimum_inclusion_counts: {payload['minimum_inclusion_counts']}",
        "",
        "## Back Singleton Recall",
        "",
        "| mode | avg_true_rank | max_true_rank | top4_both | top5_both | top6_both | top8_both |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for mode, row in payload["back_mode_summary"].items():
        lines.append(
            f"| {mode} | {row['avg_true_singleton_rank']} | {row['max_true_singleton_rank']} | "
            f"{row.get('both_truth_in_top4_count')} | {row.get('both_truth_in_top5_count')} | "
            f"{row.get('both_truth_in_top6_count')} | {row.get('both_truth_in_top8_count')} |"
        )
    lines.extend(
        [
            "",
            "## Combined Inclusion Counts",
            "",
            "| pool | included_issue_count |",
            "|---|---:|",
        ]
    )
    for key, value in sorted(payload["combined_inclusion_counts"].items()):
        lines.append(f"| {key} | {value} |")
    lines.extend(
        [
            "",
            "## Issue Detail",
            "",
            "| issue | hit | line | front_rank_in_150_swaps | truth_back_ranks | min_rescue | front_missing | front_extra | back_missing | back_extra |",
            "|---|---:|---|---:|---|---|---|---|---|---|",
        ]
    )
    combined_mode = payload["combined_singleton_mode"]
    for row in payload["issue_details"]:
        mode_payload = row["back_singleton_modes"][combined_mode]
        min_payload = row["combined_rescue"]["minimum_inclusion"]
        min_text = "not_included"
        if min_payload:
            min_text = (
                f"front{min_payload['front_topm']}_back{min_payload['back_topk']}"
                f" cost={min_payload['ticket_count']} local_rank={min_payload['local_order_rank']}"
            )
        lines.append(
            f"| {row['issue_id']} | {row['hit_pattern']} | {row['candidate_id']} | "
            f"{row['truth_front_one_swap_rank']} | {mode_payload['truth_singleton_ranks']} | {min_text} | "
            f"{row['front_missing_from_near']} | {row['front_extra_in_near']} | "
            f"{row['back_missing_from_near']} | {row['back_extra_in_near']} |"
        )
    lines.extend(
        [
            "",
            "## Reading",
            "",
            "- This is a diagnostic ceiling around known right-tail near-hit tickets, not a production selector.",
            "- front_rank_in_150_swaps asks whether the exact front can be recovered by replacing one number in the near-hit front.",
            "- truth_back_ranks are ranks of the two true back-zone singletons under the chosen singleton mode.",
            "- min_rescue shows the smallest configured front-swap x back-singleton pool that contains the exact 5+2 ticket.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one-swap and back-singleton rescue diagnostics for right-tail samples.")
    parser.add_argument("--source-file", default=None)
    parser.add_argument("--base-report", default=str(DEFAULT_BASE_REPORT))
    parser.add_argument("--phase", default="validation")
    parser.add_argument("--start", default="2026-01-01")
    parser.add_argument("--end", default="2026-12-31")
    parser.add_argument("--back-weight", type=float, default=3.0)
    parser.add_argument("--pair-alpha", type=float, default=0.25)
    parser.add_argument("--issues", default="")
    parser.add_argument("--front-topm-levels", default="5,10,20,50,100,150")
    parser.add_argument("--back-topk-levels", default="4,5,6,8,12")
    parser.add_argument(
        "--singleton-modes",
        default="pair_top3_log,pair_max_log,pair_mean_log,aux_singleton,blend_top3_aux,blend_max_aux",
    )
    parser.add_argument("--combined-singleton-mode", default="blend_top3_aux")
    parser.add_argument("--issue-rows", default=str(TOPK_OUTPUT_DIR / "candidate_pool_topk_issue_rows_latest.jsonl"))
    args = parser.parse_args()

    payload = build_experiment(args)
    run_dir = OUTPUT_DIR / ("right_tail_rescue_experiment_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
    run_dir.mkdir(parents=True, exist_ok=True)
    json_path = run_dir / "right_tail_rescue_experiment.json"
    md_path = run_dir / "right_tail_rescue_experiment.md"
    issue_rows_path = run_dir / "right_tail_rescue_issue_rows.jsonl"
    back_rows_path = run_dir / "right_tail_rescue_back_singleton_rows.jsonl"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(markdown_report(payload), encoding="utf-8")
    write_jsonl(issue_rows_path, payload["issue_details"])
    write_jsonl(back_rows_path, payload["back_singleton_rows"])

    latest_json = OUTPUT_DIR / "right_tail_rescue_experiment_latest.json"
    latest_md = OUTPUT_DIR / "right_tail_rescue_experiment_latest.md"
    latest_issue_rows = OUTPUT_DIR / "right_tail_rescue_issue_rows_latest.jsonl"
    latest_back_rows = OUTPUT_DIR / "right_tail_rescue_back_singleton_rows_latest.jsonl"
    latest_json.write_text(json_path.read_text(encoding="utf-8"), encoding="utf-8")
    latest_md.write_text(md_path.read_text(encoding="utf-8"), encoding="utf-8")
    latest_issue_rows.write_text(issue_rows_path.read_text(encoding="utf-8"), encoding="utf-8")
    latest_back_rows.write_text(back_rows_path.read_text(encoding="utf-8"), encoding="utf-8")

    print(
        json.dumps(
            {
                "latest_json": str(latest_json),
                "latest_md": str(latest_md),
                "latest_issue_rows": str(latest_issue_rows),
                "latest_back_rows": str(latest_back_rows),
                "issue_count": payload["issue_count"],
                "included_under_1000_count": payload["included_under_1000_count"],
                "minimum_inclusion_counts": payload["minimum_inclusion_counts"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
