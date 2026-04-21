from __future__ import annotations

import argparse
import itertools
import json
import sys
from copy import copy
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
    round_float,
    summarize_ranks,
)
from scripts.run_right_tail_gap_diagnostics import OUTPUT_DIR, write_jsonl  # noqa: E402
from scripts.run_strategy_review import DEFAULT_BASE_REPORT  # noqa: E402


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


def sanitize_row(row: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in row.items() if not key.startswith("_")}


def rule_mask_for_row(row: dict[str, Any], rule: tuple[str, ...]) -> np.ndarray:
    masks = row["_predicate_masks"]
    output = np.ones(int(row["_score_count"]), dtype=bool)
    for name in rule:
        output &= masks[name]
    return output


def rule_hits_id(row: dict[str, Any], rule: tuple[str, ...], skeleton_id: int) -> bool:
    masks = row["_predicate_masks"]
    skeleton_id = int(skeleton_id)
    for name in rule:
        if not bool(masks[name][skeleton_id]):
            return False
    return True


def rule_quick_metrics(rule: tuple[str, ...], rows: list[dict[str, Any]]) -> dict[str, Any]:
    fake_top1_before = 0
    fake_top1_killed = 0
    all_true_killed = 0
    best_true_killed = 0
    for row in rows:
        top1_id = int(np.argmax(row["_scores"]))
        true_ids = [int(item) for item in row["_true_ids"]]
        if top1_id not in set(true_ids):
            fake_top1_before += 1
            if rule_hits_id(row, rule, top1_id):
                fake_top1_killed += 1
        true_hits = [rule_hits_id(row, rule, true_id) for true_id in true_ids]
        if all(true_hits):
            all_true_killed += 1
        if rule_hits_id(row, rule, int(row["best_true_front4_id"])):
            best_true_killed += 1
    return {
        "issue_count": len(rows),
        "fake_top1_before_count": fake_top1_before,
        "fake_top1_killed_count": fake_top1_killed,
        "fake_top1_kill_rate": round_float(float(fake_top1_killed) / float(fake_top1_before), 6)
        if fake_top1_before
        else None,
        "all_true_skeletons_killed_count": all_true_killed,
        "best_true_before_killed_count": best_true_killed,
    }


def exact_evaluate_rule(rule: tuple[str, ...], rows: list[dict[str, Any]]) -> dict[str, Any]:
    before_ranks: list[int] = []
    after_ranks: list[int] = []
    all_true_killed = 0
    best_true_killed = 0
    fake_top1_before = 0
    fake_top1_killed = 0
    total_blockers = 0
    killed_blockers = 0
    killed_issue_ids: list[str] = []
    for row in rows:
        kill_mask = rule_mask_for_row(row, rule)
        before_rank = int(row["best_true_front4_rank"])
        before_ranks.append(before_rank)
        top1_id = int(np.argmax(row["_scores"]))
        true_ids = [int(item) for item in row["_true_ids"]]
        if top1_id not in set(true_ids):
            fake_top1_before += 1
            if bool(kill_mask[top1_id]):
                fake_top1_killed += 1
        true_survives = [not bool(kill_mask[true_id]) for true_id in true_ids]
        if not any(true_survives):
            all_true_killed += 1
            killed_issue_ids.append(str(row["issue_id"]))
        if bool(kill_mask[int(row["best_true_front4_id"])]):
            best_true_killed += 1
        above = np.flatnonzero(row["_scores"] > float(row["_scores"][int(row["best_true_front4_id"])]))
        total_blockers += int(above.size)
        killed_blockers += int(np.count_nonzero(kill_mask[above]))
        result = rank_after_cut(row["_scores"], true_ids, kill_mask)
        after_rank = result["rank"]
        if after_rank is not None:
            after_ranks.append(int(after_rank))
    before = summarize_ranks(before_ranks)
    after = summarize_ranks(after_ranks)
    return {
        "rule": list(rule),
        "issue_count": len(rows),
        "all_true_skeletons_killed_count": all_true_killed,
        "truth_killed_issue_ids": killed_issue_ids[:30],
        "best_true_before_killed_count": best_true_killed,
        "fake_top1_before_count": fake_top1_before,
        "fake_top1_killed_count": fake_top1_killed,
        "fake_top1_kill_rate": round_float(float(fake_top1_killed) / float(fake_top1_before), 6)
        if fake_top1_before
        else None,
        "blocker_killed_count": killed_blockers,
        "blocker_count": total_blockers,
        "blocker_kill_rate": round_float(float(killed_blockers) / float(total_blockers), 6)
        if total_blockers
        else None,
        "surviving_issue_count": len(after_ranks),
        "before": before,
        "after": after,
        "top1_gain": int(after["top1"]) - int(before["top1"]),
        "top10_gain": int(after["top10"]) - int(before["top10"]),
        "top100_gain": int(after["top100"]) - int(before["top100"]),
        "rank_gain_sum": int(sum(before_ranks) - sum(after_ranks)) if len(before_ranks) == len(after_ranks) else None,
    }


def or_mask_for_row(row: dict[str, Any], rules: list[tuple[str, ...]]) -> np.ndarray:
    output = np.zeros(int(row["_score_count"]), dtype=bool)
    for rule in rules:
        output |= rule_mask_for_row(row, rule)
    return output


def exact_evaluate_or_rules(rules: list[tuple[str, ...]], rows: list[dict[str, Any]]) -> dict[str, Any]:
    before_ranks: list[int] = []
    after_ranks: list[int] = []
    all_true_killed = 0
    fake_top1_before = 0
    fake_top1_killed = 0
    killed_issue_ids: list[str] = []
    for row in rows:
        kill_mask = or_mask_for_row(row, rules)
        before_ranks.append(int(row["best_true_front4_rank"]))
        top1_id = int(np.argmax(row["_scores"]))
        true_ids = [int(item) for item in row["_true_ids"]]
        if top1_id not in set(true_ids):
            fake_top1_before += 1
            if bool(kill_mask[top1_id]):
                fake_top1_killed += 1
        if all(bool(kill_mask[true_id]) for true_id in true_ids):
            all_true_killed += 1
            killed_issue_ids.append(str(row["issue_id"]))
            continue
        result = rank_after_cut(row["_scores"], true_ids, kill_mask)
        if result["rank"] is not None:
            after_ranks.append(int(result["rank"]))
    before = summarize_ranks(before_ranks)
    after = summarize_ranks(after_ranks)
    return {
        "rules": [list(rule) for rule in rules],
        "issue_count": len(rows),
        "all_true_skeletons_killed_count": all_true_killed,
        "truth_killed_issue_ids": killed_issue_ids[:30],
        "fake_top1_before_count": fake_top1_before,
        "fake_top1_killed_count": fake_top1_killed,
        "fake_top1_kill_rate": round_float(float(fake_top1_killed) / float(fake_top1_before), 6)
        if fake_top1_before
        else None,
        "before": before,
        "after": after,
        "rank_gain_sum": int(sum(before_ranks) - sum(after_ranks)) if len(before_ranks) == len(after_ranks) else None,
    }


def candidate_rule_space(atom_names: list[str], max_atoms: int) -> list[tuple[str, ...]]:
    rules: list[tuple[str, ...]] = []
    for size in range(1, int(max_atoms) + 1):
        rules.extend(tuple(combo) for combo in itertools.combinations(atom_names, size))
    return rules


def build_rows(args: argparse.Namespace) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for period in parse_periods(args.periods):
        period_args = copy(args)
        period_args.phase = period["phase"]
        period_args.start = period["start"]
        period_args.end = period["end"]
        payload = build_period_rows(args=period_args, period=period, right_tail_ids=RIGHT_TAIL_2026)
        rows.extend(payload["rows"])
    return rows


def select_exact_rules(
    quick_rows: list[dict[str, Any]],
    limit: int,
) -> list[tuple[str, ...]]:
    selected: list[tuple[str, ...]] = []
    seen: set[tuple[str, ...]] = set()
    rankers = [
        lambda item: (
            -int(item["focus"]["all_true_skeletons_killed_count"]),
            int(item["focus"]["fake_top1_killed_count"]),
            -int(item["validation"]["all_true_skeletons_killed_count"]),
            int(item["validation"]["fake_top1_killed_count"]),
            int(item["train"]["fake_top1_killed_count"]),
        ),
        lambda item: (
            -int(item["validation"]["all_true_skeletons_killed_count"]),
            int(item["validation"]["fake_top1_killed_count"]),
            -int(item["train"]["all_true_skeletons_killed_count"]),
            int(item["train"]["fake_top1_killed_count"]),
            int(item["focus"]["fake_top1_killed_count"]),
        ),
        lambda item: (
            -int(item["all"]["all_true_skeletons_killed_count"]),
            int(item["all"]["fake_top1_killed_count"]),
            int(item["focus"]["fake_top1_killed_count"]),
            int(item["validation"]["fake_top1_killed_count"]),
        ),
    ]
    for ranker in rankers:
        for row in sorted(quick_rows, key=ranker, reverse=True)[:limit]:
            rule = tuple(row["rule"])
            if rule not in seen:
                selected.append(rule)
                seen.add(rule)
    return selected


def build_payload(args: argparse.Namespace) -> dict[str, Any]:
    rows = build_rows(args)
    train_rows = [row for row in rows if str(row["phase"]) == str(args.train_phase)]
    validation_rows = [row for row in rows if str(row["phase"]) == str(args.validation_phase)]
    focus_rows = [row for row in rows if str(row["issue_id"]) in RIGHT_TAIL_2026]
    atom_names = sorted(rows[0]["_predicate_masks"]) if rows else []
    rules = candidate_rule_space(atom_names, int(args.max_atoms))

    quick_rows: list[dict[str, Any]] = []
    for rule in rules:
        quick_rows.append(
            {
                "rule": list(rule),
                "all": rule_quick_metrics(rule, rows),
                "train": rule_quick_metrics(rule, train_rows),
                "validation": rule_quick_metrics(rule, validation_rows),
                "focus": rule_quick_metrics(rule, focus_rows),
            }
        )

    exact_rules = select_exact_rules(quick_rows, int(args.exact_candidate_limit))
    exact_rows: list[dict[str, Any]] = []
    for rule in exact_rules:
        exact_rows.append(
            {
                "rule": list(rule),
                "all": exact_evaluate_rule(rule, rows),
                "train": exact_evaluate_rule(rule, train_rows),
                "validation": exact_evaluate_rule(rule, validation_rows),
                "focus": exact_evaluate_rule(rule, focus_rows),
            }
        )

    focus_best = sorted(
        [
            row
            for row in exact_rows
            if int(row["focus"]["all_true_skeletons_killed_count"]) == 0
        ],
        key=lambda row: (
            int(row["focus"]["fake_top1_killed_count"]),
            int(row["focus"]["after"]["top100"]),
            int(row["focus"]["after"]["top500"]),
            -float(row["focus"]["after"]["median_rank"] or 999999),
            -int(row["validation"]["all_true_skeletons_killed_count"]),
            int(row["validation"]["fake_top1_killed_count"]),
        ),
        reverse=True,
    )[:30]
    validation_safe_best = sorted(
        [
            row
            for row in exact_rows
            if int(row["validation"]["all_true_skeletons_killed_count"]) == 0
        ],
        key=lambda row: (
            int(row["validation"]["fake_top1_killed_count"]),
            int(row["focus"]["fake_top1_killed_count"]),
            int(row["validation"]["after"]["top500"]),
            -float(row["validation"]["after"]["median_rank"] or 999999),
        ),
        reverse=True,
    )[:30]

    greedy_steps: list[dict[str, Any]] = []
    candidate_pool = [tuple(row["rule"]) for row in focus_best[:20]]
    chosen: list[tuple[str, ...]] = []
    current = exact_evaluate_or_rules(chosen, focus_rows)
    for _ in range(int(args.greedy_steps)):
        best: dict[str, Any] | None = None
        for rule in candidate_pool:
            if rule in chosen:
                continue
            trial_rules = [*chosen, rule]
            focus_eval = exact_evaluate_or_rules(trial_rules, focus_rows)
            if int(focus_eval["all_true_skeletons_killed_count"]) > 0:
                continue
            validation_eval = exact_evaluate_or_rules(trial_rules, validation_rows)
            all_eval = exact_evaluate_or_rules(trial_rules, rows)
            candidate = {
                "rules": [list(item) for item in trial_rules],
                "focus": focus_eval,
                "validation": validation_eval,
                "all": all_eval,
            }
            if best is None or (
                int(candidate["focus"]["fake_top1_killed_count"]),
                int(candidate["focus"]["after"]["top100"]),
                int(candidate["focus"]["after"]["top500"]),
                -float(candidate["focus"]["after"]["median_rank"] or 999999),
                -int(candidate["validation"]["all_true_skeletons_killed_count"]),
            ) > (
                int(best["focus"]["fake_top1_killed_count"]),
                int(best["focus"]["after"]["top100"]),
                int(best["focus"]["after"]["top500"]),
                -float(best["focus"]["after"]["median_rank"] or 999999),
                -int(best["validation"]["all_true_skeletons_killed_count"]),
            ):
                best = candidate
        if best is None:
            break
        if (
            int(best["focus"]["fake_top1_killed_count"]),
            int(best["focus"]["after"]["top100"]),
            int(best["focus"]["after"]["top500"]),
            -float(best["focus"]["after"]["median_rank"] or 999999),
        ) <= (
            int(current["fake_top1_killed_count"]),
            int(current["after"]["top100"]),
            int(current["after"]["top500"]),
            -float(current["after"]["median_rank"] or 999999),
        ):
            break
        chosen = [tuple(item) for item in best["rules"]]
        current = best["focus"]
        greedy_steps.append(best)

    return {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "candidate_id": str(args.candidate_id),
        "score_mode": str(args.score_mode),
        "periods": parse_periods(args.periods),
        "train_phase": str(args.train_phase),
        "validation_phase": str(args.validation_phase),
        "atom_count": len(atom_names),
        "rule_count": len(rules),
        "exact_rule_count": len(exact_rows),
        "baseline": {
            "all": summarize_ranks([int(row["best_true_front4_rank"]) for row in rows]),
            "train": summarize_ranks([int(row["best_true_front4_rank"]) for row in train_rows]),
            "validation": summarize_ranks([int(row["best_true_front4_rank"]) for row in validation_rows]),
            "focus": summarize_ranks([int(row["best_true_front4_rank"]) for row in focus_rows]),
        },
        "focus_best_rules": focus_best,
        "validation_safe_best_rules": validation_safe_best,
        "greedy_focus_steps": greedy_steps,
        "quick_rows_top": sorted(
            quick_rows,
            key=lambda row: (
                int(row["focus"]["fake_top1_killed_count"]),
                -int(row["focus"]["all_true_skeletons_killed_count"]),
                int(row["validation"]["fake_top1_killed_count"]),
                -int(row["validation"]["all_true_skeletons_killed_count"]),
            ),
            reverse=True,
        )[:200],
        "focus_issue_rows": [sanitize_row(row) for row in focus_rows],
    }


def compact_rule_row(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "rule": row["rule"],
        "focus": {
            "truth_killed": row["focus"]["all_true_skeletons_killed_count"],
            "fake_top1": row["focus"]["fake_top1_killed_count"],
            "after": row["focus"]["after"],
        },
        "validation": {
            "truth_killed": row["validation"]["all_true_skeletons_killed_count"],
            "fake_top1": row["validation"]["fake_top1_killed_count"],
            "after": row["validation"]["after"],
        },
        "train": {
            "truth_killed": row["train"]["all_true_skeletons_killed_count"],
            "fake_top1": row["train"]["fake_top1_killed_count"],
            "after": row["train"]["after"],
        },
    }


def markdown_report(payload: dict[str, Any]) -> str:
    lines = [
        "# Front4 Exhaustive Rule Miner",
        "",
        f"- created_at: {payload['created_at']}",
        f"- candidate_id: {payload['candidate_id']}",
        f"- score_mode: {payload['score_mode']}",
        f"- atom_count: {payload['atom_count']}",
        f"- rule_count: {payload['rule_count']}",
        f"- exact_rule_count: {payload['exact_rule_count']}",
        f"- baseline_focus: {payload['baseline']['focus']}",
        f"- baseline_validation: {payload['baseline']['validation']}",
        "",
        "## Focus Best Rules",
        "",
        "| rule | focus fake top1 | focus killed | focus top100 | focus top500 | focus median | validation fake top1 | validation killed | validation median |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in payload["focus_best_rules"][:20]:
        focus = row["focus"]
        validation = row["validation"]
        lines.append(
            f"| {row['rule']} | {focus['fake_top1_killed_count']} | "
            f"{focus['all_true_skeletons_killed_count']} | {focus['after']['top100']} | "
            f"{focus['after']['top500']} | {focus['after']['median_rank']} | "
            f"{validation['fake_top1_killed_count']} | {validation['all_true_skeletons_killed_count']} | "
            f"{validation['after']['median_rank']} |"
        )
    lines.extend(
        [
            "",
            "## Validation-Safe Best Rules",
            "",
            "| rule | validation fake top1 | validation killed | validation top500 | validation median | focus fake top1 | focus median |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in payload["validation_safe_best_rules"][:20]:
        focus = row["focus"]
        validation = row["validation"]
        lines.append(
            f"| {row['rule']} | {validation['fake_top1_killed_count']} | "
            f"{validation['all_true_skeletons_killed_count']} | {validation['after']['top500']} | "
            f"{validation['after']['median_rank']} | {focus['fake_top1_killed_count']} | "
            f"{focus['after']['median_rank']} |"
        )
    lines.extend(
        [
            "",
            "## Greedy Focus Steps",
            "",
            "| step | rules | focus fake top1 | focus killed | focus top500 | focus median | validation killed | validation median |",
            "|---:|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for index, row in enumerate(payload["greedy_focus_steps"], start=1):
        focus = row["focus"]
        validation = row["validation"]
        lines.append(
            f"| {index} | {row['rules']} | {focus['fake_top1_killed_count']} | "
            f"{focus['all_true_skeletons_killed_count']} | {focus['after']['top500']} | "
            f"{focus['after']['median_rank']} | {validation['all_true_skeletons_killed_count']} | "
            f"{validation['after']['median_rank']} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Exhaustively mine front4 true-vs-fake cut rules.")
    parser.add_argument("--source-file", default=None)
    parser.add_argument("--base-report", default=str(DEFAULT_BASE_REPORT))
    parser.add_argument("--periods", default="2025:2025-01-01:2025-12-31,2026:2026-01-01:2026-12-31")
    parser.add_argument("--train-phase", default="2025")
    parser.add_argument("--validation-phase", default="2026")
    parser.add_argument("--candidate-id", default="clean_release_adjusted")
    parser.add_argument("--score-mode", choices=("raw4_only", "direct_front4"), default="direct_front4")
    parser.add_argument("--back-weight", type=float, default=3.0)
    parser.add_argument("--blocker-sample-limit", type=int, default=10)
    parser.add_argument("--max-atoms", type=int, default=3)
    parser.add_argument("--exact-candidate-limit", type=int, default=180)
    parser.add_argument("--greedy-steps", type=int, default=6)
    args = parser.parse_args()

    payload = build_payload(args)
    run_dir = OUTPUT_DIR / ("front4_exhaustive_rule_miner_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
    run_dir.mkdir(parents=True, exist_ok=True)
    json_path = run_dir / "front4_exhaustive_rule_miner.json"
    md_path = run_dir / "front4_exhaustive_rule_miner.md"
    rows_path = run_dir / "front4_exhaustive_rule_miner_focus_rows.jsonl"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(markdown_report(payload), encoding="utf-8")
    write_jsonl(rows_path, payload["focus_issue_rows"])

    latest_json = OUTPUT_DIR / "front4_exhaustive_rule_miner_latest.json"
    latest_md = OUTPUT_DIR / "front4_exhaustive_rule_miner_latest.md"
    latest_rows = OUTPUT_DIR / "front4_exhaustive_rule_miner_focus_rows_latest.jsonl"
    latest_json.write_text(json_path.read_text(encoding="utf-8"), encoding="utf-8")
    latest_md.write_text(md_path.read_text(encoding="utf-8"), encoding="utf-8")
    latest_rows.write_text(rows_path.read_text(encoding="utf-8"), encoding="utf-8")

    print(
        json.dumps(
            {
                "latest_json": str(latest_json),
                "latest_md": str(latest_md),
                "latest_rows": str(latest_rows),
                "baseline": payload["baseline"],
                "atom_count": payload["atom_count"],
                "rule_count": payload["rule_count"],
                "focus_best_rules": [compact_rule_row(row) for row in payload["focus_best_rules"][:8]],
                "validation_safe_best_rules": [
                    compact_rule_row(row) for row in payload["validation_safe_best_rules"][:8]
                ],
                "greedy_focus_steps": payload["greedy_focus_steps"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
