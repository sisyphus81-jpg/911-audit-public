from __future__ import annotations

import argparse
import heapq
import itertools
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np


ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.run_front4_true_vs_fake_cut_experiment import (  # noqa: E402
    RIGHT_TAIL_2026,
    build_period_rows,
    rank_after_cut,
    summarize_ranks,
)
from scripts.run_right_tail_gap_diagnostics import OUTPUT_DIR, write_jsonl  # noqa: E402
from scripts.run_strategy_review import DEFAULT_BASE_REPORT  # noqa: E402


def bool_array_to_int(mask: np.ndarray) -> int:
    packed = np.packbits(np.asarray(mask, dtype=np.bool_), bitorder="little")
    return int.from_bytes(packed.tobytes(), byteorder="little", signed=False)


def int_to_bool_array(mask: int, size: int) -> np.ndarray:
    byte_len = (int(size) + 7) // 8
    raw = int(mask).to_bytes(byte_len, byteorder="little", signed=False)
    return np.unpackbits(np.frombuffer(raw, dtype=np.uint8), bitorder="little")[:size].astype(bool)


def parse_period(value: str) -> dict[str, str]:
    parts = str(value).split(":")
    if len(parts) != 3:
        raise SystemExit("period must be phase:start:end")
    return {"phase": parts[0], "start": parts[1], "end": parts[2]}


def build_focus_rows(args: argparse.Namespace) -> list[dict[str, Any]]:
    period = parse_period(str(args.period))
    payload = build_period_rows(args=args, period=period, right_tail_ids=RIGHT_TAIL_2026)
    rows = [row for row in payload["rows"] if str(row["issue_id"]) in RIGHT_TAIL_2026]
    order = {issue_id: idx for idx, issue_id in enumerate(sorted(RIGHT_TAIL_2026))}
    return sorted(rows, key=lambda row: order[str(row["issue_id"])])


def rule_combos(atom_names: list[str], max_atoms: int) -> list[tuple[str, ...]]:
    output: list[tuple[str, ...]] = []
    for size in range(1, int(max_atoms) + 1):
        output.extend(tuple(combo) for combo in itertools.combinations(atom_names, size))
    return output


def row_rule_mask(row_bits: dict[str, int], rule: tuple[str, ...]) -> int:
    mask: int | None = None
    for atom in rule:
        mask = row_bits[atom] if mask is None else (mask & row_bits[atom])
    return int(mask or 0)


def exact_ranks(rows: list[dict[str, Any]], kill_bits: list[int]) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for row, kill in zip(rows, kill_bits):
        kill_bool = int_to_bool_array(kill, int(row["_score_count"]))
        result = rank_after_cut(row["_scores"], row["_true_ids"], kill_bool)
        top1_id = int(np.argmax(row["_scores"]))
        best_true_after = None
        if result["best_true_id"] is not None and "_skeletons" in row:
            best_true_after = [int(value) for value in row["_skeletons"][int(result["best_true_id"])].tolist()]
        output.append(
            {
                "issue_id": str(row["issue_id"]),
                "truth_front": list(row["truth_front"]),
                "best_true_front4": list(row["best_true_front4"]),
                "best_true_front4_after": best_true_after,
                "before_rank": int(row["best_true_front4_rank"]),
                "after_rank": result["rank"],
                "best_true_id_after": result["best_true_id"],
                "truth_survives": bool(result["truth_survives"]),
                "fake_top1_killed": bool((kill >> top1_id) & 1),
            }
        )
    return output


def score_state(rows: list[dict[str, Any]], kill_bits: list[int]) -> dict[str, Any]:
    rank_rows = exact_ranks(rows, kill_bits)
    ranks = [int(row["after_rank"]) for row in rank_rows if row["after_rank"] is not None]
    summary = summarize_ranks(ranks)
    killed = [row["issue_id"] for row in rank_rows if not bool(row["truth_survives"])]
    fake_top1_killed = sum(1 for row in rank_rows if bool(row["fake_top1_killed"]))
    return {
        "summary": summary,
        "rank_rows": rank_rows,
        "truth_killed_issue_ids": killed,
        "fake_top1_killed_count": int(fake_top1_killed),
        "state_key": (
            int(summary["top1"]),
            int(summary["top10"]),
            int(summary["top50"]),
            int(summary["top100"]),
            int(summary["top500"]),
            -int(summary["worst_rank"] or 999999),
            -float(summary["median_rank"] or 999999.0),
            -sum(ranks),
        ),
    }


def blocker_bits_for_state(rows: list[dict[str, Any]], kill_bits: list[int]) -> list[int]:
    blockers: list[int] = []
    for row, kill in zip(rows, kill_bits):
        kill_bool = int_to_bool_array(kill, int(row["_score_count"]))
        result = rank_after_cut(row["_scores"], row["_true_ids"], kill_bool)
        if not result["truth_survives"] or result["best_true_id"] is None:
            blockers.append(0)
            continue
        threshold = float(row["_scores"][int(result["best_true_id"])])
        blockers.append(bool_array_to_int((row["_scores"] > threshold) & (~kill_bool)))
    return blockers


def true_bits_for_rows(rows: list[dict[str, Any]]) -> list[int]:
    output: list[int] = []
    for row in rows:
        mask = 0
        for true_id in row["_true_ids"]:
            mask |= 1 << int(true_id)
        output.append(mask)
    return output


def prepare_atom_bits(rows: list[dict[str, Any]]) -> tuple[list[str], list[dict[str, int]]]:
    atom_names = sorted(rows[0]["_predicate_masks"])
    all_bits: list[dict[str, int]] = []
    for row in rows:
        all_bits.append({name: bool_array_to_int(row["_predicate_masks"][name]) for name in atom_names})
    return atom_names, all_bits


def top_quick_candidates(
    *,
    rules: list[tuple[str, ...]],
    atom_bits: list[dict[str, int]],
    current_kill: list[int],
    blockers: list[int],
    true_bits: list[int],
    top_n: int,
) -> list[tuple[str, ...]]:
    heap: list[tuple[tuple[int, int, int, int], tuple[str, ...]]] = []
    for rule in rules:
        hit_total = 0
        hit_rows = 0
        fake_top1_like_rows = 0
        true_all_kill = False
        for idx, row_bits in enumerate(atom_bits):
            mask = row_rule_mask(row_bits, rule)
            if mask == 0:
                continue
            new_kill = current_kill[idx] | mask
            if (true_bits[idx] & ~new_kill) == 0:
                true_all_kill = True
                break
            hits = (mask & blockers[idx]).bit_count()
            if hits > 0:
                hit_rows += 1
                hit_total += int(hits)
            if hits > 0 and len(rule) <= 2:
                fake_top1_like_rows += 1
        if true_all_kill or hit_total <= 0:
            continue
        key = (hit_rows, hit_total, fake_top1_like_rows, -len(rule))
        if len(heap) < int(top_n):
            heapq.heappush(heap, (key, rule))
        elif key > heap[0][0]:
            heapq.heapreplace(heap, (key, rule))
    return [rule for _, rule in sorted(heap, reverse=True)]


def best_exact_candidate(
    *,
    rows: list[dict[str, Any]],
    atom_bits: list[dict[str, int]],
    current_kill: list[int],
    rules: list[tuple[str, ...]],
    seen_rules: set[tuple[str, ...]],
    step_no: int,
) -> dict[str, Any] | None:
    best: dict[str, Any] | None = None
    for rule in rules:
        if rule in seen_rules:
            continue
        trial_kill = [
            current_kill[idx] | row_rule_mask(atom_bits[idx], rule)
            for idx in range(len(rows))
        ]
        state = score_state(rows, trial_kill)
        if state["truth_killed_issue_ids"]:
            continue
        candidate = {
            "step": step_no,
            "rule": list(rule),
            "state": state,
            "kill_bits": trial_kill,
        }
        if best is None or tuple(state["state_key"]) > tuple(best["state"]["state_key"]):
            best = candidate
    return best


def sweep(args: argparse.Namespace) -> dict[str, Any]:
    rows = build_focus_rows(args)
    atom_names, atom_bits = prepare_atom_bits(rows)
    rules = rule_combos(atom_names, int(args.max_atoms))
    true_bits = true_bits_for_rows(rows)
    current_kill = [0 for _ in rows]
    baseline = score_state(rows, current_kill)
    steps: list[dict[str, Any]] = []
    seen_rules: set[tuple[str, ...]] = set()
    current_state = baseline
    stopped_reason = "max_steps_reached"

    for step_no in range(1, int(args.max_steps) + 1):
        if int(current_state["summary"]["top1"]) == len(rows):
            stopped_reason = "all_top1"
            break
        blockers = blocker_bits_for_state(rows, current_kill)
        if sum(bitset.bit_count() for bitset in blockers) <= 0:
            stopped_reason = "no_blockers_left"
            break
        candidates = top_quick_candidates(
            rules=rules,
            atom_bits=atom_bits,
            current_kill=current_kill,
            blockers=blockers,
            true_bits=true_bits,
            top_n=int(args.quick_top_n),
        )
        best = best_exact_candidate(
            rows=rows,
            atom_bits=atom_bits,
            current_kill=current_kill,
            rules=candidates,
            seen_rules=seen_rules,
            step_no=step_no,
        )
        if best is None or tuple(best["state"]["state_key"]) <= tuple(current_state["state_key"]):
            full_best = best_exact_candidate(
                rows=rows,
                atom_bits=atom_bits,
                current_kill=current_kill,
                rules=rules,
                seen_rules=seen_rules,
                step_no=step_no,
            )
            if full_best is not None:
                best = full_best
        if best is None:
            stopped_reason = "no_candidate_rule_found"
            break
        if tuple(best["state"]["state_key"]) <= tuple(current_state["state_key"]):
            stopped_reason = "no_improving_rule_found"
            break
        rule_tuple = tuple(best["rule"])
        seen_rules.add(rule_tuple)
        current_kill = list(best["kill_bits"])
        current_state = best["state"]
        steps.append(
            {
                "step": step_no,
                "rule": best["rule"],
                "summary": current_state["summary"],
                "fake_top1_killed_count": current_state["fake_top1_killed_count"],
                "rank_rows": current_state["rank_rows"],
            }
        )

    return {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "period": parse_period(str(args.period)),
        "candidate_id": str(args.candidate_id),
        "score_mode": str(args.score_mode),
        "max_atoms": int(args.max_atoms),
        "rule_count": len(rules),
        "atom_count": len(atom_names),
        "issue_count": len(rows),
        "baseline": {
            "summary": baseline["summary"],
            "fake_top1_killed_count": baseline["fake_top1_killed_count"],
            "rank_rows": baseline["rank_rows"],
        },
        "steps": steps,
        "final": {
            "summary": current_state["summary"],
            "fake_top1_killed_count": current_state["fake_top1_killed_count"],
            "rank_rows": current_state["rank_rows"],
        },
        "stopped_reason": stopped_reason,
    }


def markdown_report(payload: dict[str, Any]) -> str:
    lines = [
        "# Front4 Iterative Blocker Sweeper",
        "",
        f"- created_at: {payload['created_at']}",
        f"- candidate_id: {payload['candidate_id']}",
        f"- score_mode: {payload['score_mode']}",
        f"- atom_count: {payload['atom_count']}",
        f"- rule_count: {payload['rule_count']}",
        f"- stopped_reason: {payload['stopped_reason']}",
        f"- baseline: {payload['baseline']['summary']}",
        f"- final: {payload['final']['summary']}",
        "",
        "## Steps",
        "",
        "| step | rule | top1 | top10 | top50 | top100 | top500 | median | worst | fake_top1_killed |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for step in payload["steps"]:
        summary = step["summary"]
        lines.append(
            f"| {step['step']} | {step['rule']} | {summary['top1']} | {summary['top10']} | "
            f"{summary['top50']} | {summary['top100']} | {summary['top500']} | "
            f"{summary['median_rank']} | {summary['worst_rank']} | {step['fake_top1_killed_count']} |"
        )
    lines.extend(
        [
            "",
            "## Final Issue Ranks",
            "",
            "| issue | before | after | truth_front | original_best_true_front4 | after_best_true_front4 | fake_top1_killed |",
            "|---|---:|---:|---|---|---|---:|",
        ]
    )
    for row in payload["final"]["rank_rows"]:
        lines.append(
            f"| {row['issue_id']} | {row['before_rank']} | {row['after_rank']} | "
            f"{row['truth_front']} | {row['best_true_front4']} | "
            f"{row.get('best_true_front4_after')} | {row['fake_top1_killed']} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Iteratively sweep front4 blockers until top1 or no progress.")
    parser.add_argument("--source-file", default=None)
    parser.add_argument("--base-report", default=str(DEFAULT_BASE_REPORT))
    parser.add_argument("--period", default="2026:2026-01-01:2026-12-31")
    parser.add_argument("--candidate-id", default="clean_release_adjusted")
    parser.add_argument("--score-mode", choices=("raw4_only", "direct_front4"), default="direct_front4")
    parser.add_argument("--back-weight", type=float, default=3.0)
    parser.add_argument("--blocker-sample-limit", type=int, default=10)
    parser.add_argument("--max-atoms", type=int, default=3)
    parser.add_argument("--max-steps", type=int, default=25)
    parser.add_argument("--quick-top-n", type=int, default=400)
    args = parser.parse_args()

    payload = sweep(args)
    run_dir = OUTPUT_DIR / ("front4_iterative_blocker_sweeper_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
    run_dir.mkdir(parents=True, exist_ok=True)
    json_path = run_dir / "front4_iterative_blocker_sweeper.json"
    md_path = run_dir / "front4_iterative_blocker_sweeper.md"
    rows_path = run_dir / "front4_iterative_blocker_sweeper_final_rows.jsonl"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(markdown_report(payload), encoding="utf-8")
    write_jsonl(rows_path, payload["final"]["rank_rows"])

    latest_json = OUTPUT_DIR / "front4_iterative_blocker_sweeper_latest.json"
    latest_md = OUTPUT_DIR / "front4_iterative_blocker_sweeper_latest.md"
    latest_rows = OUTPUT_DIR / "front4_iterative_blocker_sweeper_final_rows_latest.jsonl"
    latest_json.write_text(json_path.read_text(encoding="utf-8"), encoding="utf-8")
    latest_md.write_text(md_path.read_text(encoding="utf-8"), encoding="utf-8")
    latest_rows.write_text(rows_path.read_text(encoding="utf-8"), encoding="utf-8")

    print(
        json.dumps(
            {
                "latest_json": str(latest_json),
                "latest_md": str(latest_md),
                "latest_rows": str(latest_rows),
                "baseline": payload["baseline"]["summary"],
                "final": payload["final"]["summary"],
                "stopped_reason": payload["stopped_reason"],
                "steps": [
                    {
                        "step": step["step"],
                        "rule": step["rule"],
                        "summary": step["summary"],
                        "fake_top1_killed_count": step["fake_top1_killed_count"],
                    }
                    for step in payload["steps"]
                ],
                "final_rows": payload["final"]["rank_rows"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
