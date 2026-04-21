from __future__ import annotations

import json
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from statistics import mean, median
from typing import Any


ROOT_DIR = Path(__file__).resolve().parents[1]
STRATEGY_REVIEW_DIR = ROOT_DIR / "data" / "reports" / "strategy_review"
OUTPUT_DIR = ROOT_DIR / "data" / "reports" / "candidate_pool_ceiling"

STRATEGY_REVIEW_PATH = STRATEGY_REVIEW_DIR / "strategy_review_latest.json"
ISSUE_SCORES_PATH = STRATEGY_REVIEW_DIR / "issue_scores_latest.jsonl"
CANDIDATE_ROWS_PATH = STRATEGY_REVIEW_DIR / "candidate_rows_latest.jsonl"


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False, sort_keys=True) for row in rows) + ("\n" if rows else ""),
        encoding="utf-8",
    )


def segment(value: int) -> str:
    if value <= 9:
        return "01-09"
    if value <= 19:
        return "10-19"
    if value <= 29:
        return "20-29"
    return "30-35"


def avg_pair_metric(sets: list[set[int]], metric: str) -> float:
    if len(sets) < 2:
        return 0.0
    values: list[float] = []
    for left, right in combinations(sets, 2):
        if metric == "diff":
            values.append(float(len(left ^ right)))
        elif metric == "overlap":
            values.append(float(len(left & right)))
        elif metric == "jaccard":
            union = left | right
            values.append(float(len(left & right)) / float(len(union)) if union else 0.0)
        else:
            raise ValueError(f"unknown metric: {metric}")
    return round(mean(values), 6)


def distribution(values: list[Any]) -> dict[str, int]:
    counter = Counter(str(value) for value in values)
    return dict(sorted(counter.items(), key=lambda item: item[0]))


def summarize_track(track: dict[str, Any]) -> dict[str, Any]:
    right_tail = track.get("right_tail_metrics", {})
    return {
        "total_profit": track.get("total_profit"),
        "profit_without_best_issue": right_tail.get("profit_without_best_issue"),
        "profit_without_top3_issues": right_tail.get("profit_without_top3_issues"),
        "winning_ticket_count": track.get("winning_ticket_count"),
        "high_grade_hit_count": track.get("high_grade_hit_count"),
        "close_count": track.get("close_count"),
        "avg_priority_score": track.get("avg_priority_score"),
        "best_issue": track.get("best_issue"),
    }


def issue_candidate_analysis(
    score: dict[str, Any],
    candidate_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    front_sets = [set(int(v) for v in row["ticket_front"]) for row in candidate_rows]
    back_sets = [set(int(v) for v in row["ticket_back"]) for row in candidate_rows]
    union_front = sorted(set().union(*front_sets)) if front_sets else []
    union_back = sorted(set().union(*back_sets)) if back_sets else []
    truth_front = set(int(v) for v in score["oracle_profit_best"]["ticket_front"])
    truth_back = set(int(v) for v in score["oracle_profit_best"]["ticket_back"])
    # The oracle ticket carries the candidate ticket, not the draw truth. Use candidate rows for truth.
    if candidate_rows:
        truth_front = set(int(v) for v in candidate_rows[0]["truth_front"])
        truth_back = set(int(v) for v in candidate_rows[0]["truth_back"])

    front_missing = sorted(truth_front - set(union_front))
    back_missing = sorted(truth_back - set(union_back))
    front_covered = sorted(truth_front & set(union_front))
    back_covered = sorted(truth_back & set(union_back))

    candidate_count = len(candidate_rows)
    unique_tickets = {
        (
            tuple(int(v) for v in row["ticket_front"]),
            tuple(int(v) for v in row["ticket_back"]),
        )
        for row in candidate_rows
    }
    front_frequency = Counter()
    back_frequency = Counter()
    for row in candidate_rows:
        front_frequency.update(int(v) for v in row["ticket_front"])
        back_frequency.update(int(v) for v in row["ticket_back"])
    consensus_front = sorted(value for value, count in front_frequency.items() if count >= max(4, candidate_count - 2))
    consensus_back = sorted(value for value, count in back_frequency.items() if count >= max(4, candidate_count - 2))

    best_front_hits = max(int(row["front_hits"]) for row in candidate_rows) if candidate_rows else 0
    best_back_hits = max(int(row["back_hits"]) for row in candidate_rows) if candidate_rows else 0
    best_priority = max(float(row["priority_score"]) for row in candidate_rows) if candidate_rows else 0.0
    best_profit = max(float(row["ticket_profit"]) for row in candidate_rows) if candidate_rows else -2.0
    oracle_profit_candidate = score["oracle_profit_best"]["candidate_id"]
    oracle_priority_candidate = score["oracle_priority_best"]["candidate_id"]

    front_avg_diff = avg_pair_metric(front_sets, "diff")
    front_avg_overlap = avg_pair_metric(front_sets, "overlap")
    front_avg_jaccard = avg_pair_metric(front_sets, "jaccard")
    back_avg_diff = avg_pair_metric(back_sets, "diff")
    back_avg_overlap = avg_pair_metric(back_sets, "overlap")
    back_avg_jaccard = avg_pair_metric(back_sets, "jaccard")

    flags: list[str] = []
    if len(union_front) <= 11:
        flags.append("front_low_diversity")
    if front_avg_jaccard >= 0.5:
        flags.append("front_high_similarity")
    if len(union_back) <= 4:
        flags.append("back_low_diversity")
    if len(front_missing) >= 3:
        flags.append("front_coverage_gap_big")
    elif len(front_missing) >= 2:
        flags.append("front_coverage_gap_mid")
    if len(back_missing) >= 2:
        flags.append("back_coverage_gap_full")
    elif len(back_missing) == 1:
        flags.append("back_coverage_gap_single")
    if best_front_hits <= 1:
        flags.append("no_candidate_front_2plus")
    if best_front_hits <= 2:
        flags.append("no_candidate_front_3plus")
    if best_back_hits < 2:
        flags.append("no_candidate_back_full")
    if len(consensus_front) >= 3 and best_front_hits <= 2:
        flags.append("over_consensus_front_core")
    if len(unique_tickets) <= max(3, candidate_count // 2):
        flags.append("ticket_duplicate_or_near_duplicate")

    cash_opportunity = best_profit > -2.0
    front3_opportunity = best_front_hits >= 3
    back_full_opportunity = best_back_hits >= 2
    hard_ceiling_failure = (not cash_opportunity) and best_front_hits <= 1 and best_back_hits < 2
    weak_ceiling_failure = (not cash_opportunity) and best_front_hits < 3 and best_back_hits < 2

    anti_consensus_reason: list[str] = []
    if "front_low_diversity" in flags and len(front_missing) >= 2:
        anti_consensus_reason.append("front pool is narrow while true front misses are outside the 7-candidate union")
    if "over_consensus_front_core" in flags:
        anti_consensus_reason.append("too many candidates keep the same front core while best front hit stays low")
    if "back_low_diversity" in flags and back_missing:
        anti_consensus_reason.append("back candidates are narrow and miss at least one true back singleton")
    anti_consensus_needed = bool(anti_consensus_reason)

    missing_segments = [segment(value) for value in front_missing]
    union_segments = [segment(value) for value in union_front]
    truth_segments = [segment(value) for value in sorted(truth_front)]

    return {
        "phase": score["phase"],
        "issue_id": score["issue_id"],
        "draw_date": score["draw_date"],
        "failure_type": score["failure_type"],
        "chosen_candidate_id": score["chosen_candidate_id"],
        "oracle_profit_candidate_id": oracle_profit_candidate,
        "oracle_priority_candidate_id": oracle_priority_candidate,
        "chosen_ticket_profit": score["chosen_ticket_profit"],
        "oracle_profit_gap": score["oracle_profit_gap"],
        "oracle_priority_gap": score["oracle_priority_gap"],
        "candidate_count": candidate_count,
        "unique_ticket_count": len(unique_tickets),
        "union_front_count": len(union_front),
        "union_back_count": len(union_back),
        "truth_front": sorted(truth_front),
        "truth_back": sorted(truth_back),
        "front_covered_truth": front_covered,
        "front_missing_truth": front_missing,
        "back_covered_truth": back_covered,
        "back_missing_truth": back_missing,
        "front_missing_count": len(front_missing),
        "back_missing_count": len(back_missing),
        "best_front_hits": best_front_hits,
        "best_back_hits": best_back_hits,
        "best_priority_score": best_priority,
        "best_ticket_profit": best_profit,
        "cash_opportunity": cash_opportunity,
        "front3_opportunity": front3_opportunity,
        "back_full_opportunity": back_full_opportunity,
        "hard_ceiling_failure": hard_ceiling_failure,
        "weak_ceiling_failure": weak_ceiling_failure,
        "front_avg_pair_diff": front_avg_diff,
        "front_avg_pair_overlap": front_avg_overlap,
        "front_avg_pair_jaccard": front_avg_jaccard,
        "back_avg_pair_diff": back_avg_diff,
        "back_avg_pair_overlap": back_avg_overlap,
        "back_avg_pair_jaccard": back_avg_jaccard,
        "consensus_front_numbers": consensus_front,
        "consensus_back_numbers": consensus_back,
        "front_missing_segment_distribution": distribution(missing_segments),
        "front_union_segment_distribution": distribution(union_segments),
        "front_truth_segment_distribution": distribution(truth_segments),
        "flags": flags,
        "anti_consensus_needed": anti_consensus_needed,
        "anti_consensus_reason": anti_consensus_reason,
    }


def aggregate_phase(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {}
    flag_counter = Counter(flag for row in rows for flag in row["flags"])
    segment_counter = Counter(
        segment
        for row in rows
        for segment, count in row["front_missing_segment_distribution"].items()
        for _ in range(count)
    )
    return {
        "issue_count": len(rows),
        "failure_type_counts": dict(Counter(row["failure_type"] for row in rows)),
        "avg_union_front_count": round(mean(row["union_front_count"] for row in rows), 6),
        "avg_union_back_count": round(mean(row["union_back_count"] for row in rows), 6),
        "avg_unique_ticket_count": round(mean(row["unique_ticket_count"] for row in rows), 6),
        "avg_front_missing_count": round(mean(row["front_missing_count"] for row in rows), 6),
        "avg_back_missing_count": round(mean(row["back_missing_count"] for row in rows), 6),
        "median_front_missing_count": median(row["front_missing_count"] for row in rows),
        "best_front_ge2_count": sum(1 for row in rows if row["best_front_hits"] >= 2),
        "best_front_ge3_count": sum(1 for row in rows if row["best_front_hits"] >= 3),
        "best_front_ge4_count": sum(1 for row in rows if row["best_front_hits"] >= 4),
        "best_back_full_count": sum(1 for row in rows if row["best_back_hits"] >= 2),
        "front_truth_fully_covered_count": sum(1 for row in rows if row["front_missing_count"] == 0),
        "back_truth_fully_covered_count": sum(1 for row in rows if row["back_missing_count"] == 0),
        "cash_opportunity_count": sum(1 for row in rows if row["cash_opportunity"]),
        "no_cash_opportunity_count": sum(1 for row in rows if not row["cash_opportunity"]),
        "hard_ceiling_failure_count": sum(1 for row in rows if row["hard_ceiling_failure"]),
        "weak_ceiling_failure_count": sum(1 for row in rows if row["weak_ceiling_failure"]),
        "anti_consensus_needed_count": sum(1 for row in rows if row["anti_consensus_needed"]),
        "top_flags": flag_counter.most_common(12),
        "missing_front_segments": segment_counter.most_common(),
    }


def build_payload() -> dict[str, Any]:
    review = load_json(STRATEGY_REVIEW_PATH)
    issue_scores = load_jsonl(ISSUE_SCORES_PATH)
    candidate_rows = load_jsonl(CANDIDATE_ROWS_PATH)

    rows_by_phase_issue: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in candidate_rows:
        rows_by_phase_issue[(str(row["phase"]), str(row["issue_id"]))].append(row)

    score_by_phase_issue = {
        (str(row["phase"]), str(row["issue_id"])): row
        for row in issue_scores
    }

    issue_rows: list[dict[str, Any]] = []
    for key, score in sorted(score_by_phase_issue.items()):
        phase, _issue_id = key
        if phase not in {"selection", "validation"}:
            continue
        grouped = rows_by_phase_issue.get(key, [])
        if not grouped:
            continue
        issue_rows.append(issue_candidate_analysis(score, grouped))

    validation_rows = [row for row in issue_rows if row["phase"] == "validation"]
    selection_rows = [row for row in issue_rows if row["phase"] == "selection"]
    validation_signal_rows = [row for row in validation_rows if row["failure_type"] == "signal_layer_failure"]
    validation_profit_miss_rows = [
        row
        for row in validation_rows
        if row["failure_type"] == "prediction_layer_failure_profit_improving"
    ]
    validation_hard_ceiling_rows = [row for row in validation_rows if row["hard_ceiling_failure"]]
    validation_no_cash_rows = [row for row in validation_rows if not row["cash_opportunity"]]

    validation = review["validation"]
    selection = review["selection"]
    payload = {
        "created_from": str(STRATEGY_REVIEW_PATH),
        "workflow_mode": review.get("workflow_mode"),
        "selector_mode": review.get("meta_selector_interface", {}).get("selector_mode"),
        "policy_check": review.get("policy_check"),
        "candidate_ids": review.get("candidate_ids"),
        "selection_summary": {
            "period": [selection["period_start"], selection["period_end"]],
            "chosen_track": summarize_track(selection["period_summary"]["chosen_track"]),
            "oracle_profit_best": summarize_track(selection["synthetic_summary"]["oracle_profit_best"]),
            "failure_counts": selection["period_summary"]["failure_counts"],
            "candidate_choice_counts": selection["period_summary"]["chosen_candidate_counts"],
            "ceiling": aggregate_phase(selection_rows),
        },
        "validation_summary": {
            "period": [validation["period_start"], validation["period_end"]],
            "chosen_track": summarize_track(validation["period_summary"]["chosen_track"]),
            "oracle_profit_best": summarize_track(validation["synthetic_summary"]["oracle_profit_best"]),
            "failure_counts": validation["period_summary"]["failure_counts"],
            "candidate_choice_counts": validation["period_summary"]["chosen_candidate_counts"],
            "ceiling": aggregate_phase(validation_rows),
            "no_selector_improvement_subset": aggregate_phase(validation_signal_rows),
            "hard_ceiling_failure_subset": aggregate_phase(validation_hard_ceiling_rows),
            "no_cash_opportunity_subset": aggregate_phase(validation_no_cash_rows),
            "profit_improving_miss_ceiling": aggregate_phase(validation_profit_miss_rows),
        },
        "validation_signal_layer_failure_issue_ids": [row["issue_id"] for row in validation_signal_rows],
        "validation_hard_ceiling_failure_issue_ids": [row["issue_id"] for row in validation_hard_ceiling_rows],
        "validation_no_cash_opportunity_issue_ids": [row["issue_id"] for row in validation_no_cash_rows],
        "validation_profit_improving_miss_issue_ids": [row["issue_id"] for row in validation_profit_miss_rows],
        "validation_anti_consensus_issue_ids": [
            row["issue_id"]
            for row in validation_hard_ceiling_rows
            if row["anti_consensus_needed"]
        ],
        "top_validation_hard_ceiling_failures": sorted(
            validation_hard_ceiling_rows,
            key=lambda row: (
                -row["front_missing_count"],
                -row["back_missing_count"],
                row["union_front_count"],
                row["issue_id"],
            ),
        )[:12],
        "top_validation_low_diversity_issues": sorted(
            validation_rows,
            key=lambda row: (
                row["union_front_count"],
                -row["front_avg_pair_jaccard"],
                row["issue_id"],
            ),
        )[:12],
        "recommendations": [
            "Stop tuning selector selection rules until candidate-pool ceiling improves.",
            "Focus on hard ceiling failures and no-cash-opportunity issues: these are candidate-generation limits, not selector limits.",
            "Measure any new candidate by oracle ceiling lift first: high_grade/close, front>=3, back_full, and profit_without_top3.",
            "Consider one anti-consensus or tail-rescue candidate only if it increases validation oracle ceiling without collapsing profit_without_top3.",
        ],
    }
    return payload


def build_markdown(payload: dict[str, Any]) -> str:
    validation = payload["validation_summary"]
    hard = validation["hard_ceiling_failure_subset"]
    no_selector = validation["no_selector_improvement_subset"]
    ceiling = validation["ceiling"]
    lines = [
        "# Candidate Pool Ceiling Review",
        "",
        f"- workflow_mode: {payload['workflow_mode']}",
        f"- selector_mode: {payload['selector_mode']}",
        f"- report_status: {payload.get('policy_check', {}).get('report_status')}",
        f"- validation_period: {validation['period'][0]} -> {validation['period'][1]}",
        "",
        "## Core Readout",
        "",
        f"- chosen_total_profit: {validation['chosen_track']['total_profit']}",
        f"- oracle_profit_best_total_profit: {validation['oracle_profit_best']['total_profit']}",
        f"- oracle_high_grade_count: {validation['oracle_profit_best']['high_grade_hit_count']}",
        f"- oracle_close_count: {validation['oracle_profit_best']['close_count']}",
        f"- failure_counts: {validation['failure_counts']}",
        "",
        "## Validation Ceiling Metrics",
        "",
        f"- avg_union_front_count: {ceiling['avg_union_front_count']}",
        f"- avg_unique_ticket_count: {ceiling['avg_unique_ticket_count']}",
        f"- avg_front_missing_count: {ceiling['avg_front_missing_count']}",
        f"- cash_opportunity_count: {ceiling['cash_opportunity_count']}",
        f"- no_cash_opportunity_count: {ceiling['no_cash_opportunity_count']}",
        f"- hard_ceiling_failure_count: {ceiling['hard_ceiling_failure_count']}",
        f"- best_front_ge3_count: {ceiling['best_front_ge3_count']}",
        f"- best_front_ge4_count: {ceiling['best_front_ge4_count']}",
        f"- best_back_full_count: {ceiling['best_back_full_count']}",
        f"- anti_consensus_needed_count: {ceiling['anti_consensus_needed_count']}",
        "",
        "## Hard Candidate-Pool Failure Subset",
        "",
        f"- hard_ceiling_failure_count: {hard['issue_count']}",
        f"- avg_union_front_count: {hard['avg_union_front_count']}",
        f"- avg_front_missing_count: {hard['avg_front_missing_count']}",
        f"- best_front_ge3_count: {hard['best_front_ge3_count']}",
        f"- best_back_full_count: {hard['best_back_full_count']}",
        f"- anti_consensus_needed_count: {hard['anti_consensus_needed_count']}",
        f"- top_flags: {hard['top_flags']}",
        f"- missing_front_segments: {hard['missing_front_segments']}",
        "",
        "## No-Selector-Improvement Subset",
        "",
        f"- failure_type=signal_layer_failure count: {no_selector['issue_count']}",
        f"- cash_opportunity_count: {no_selector['cash_opportunity_count']}",
        f"- hard_ceiling_failure_count: {no_selector['hard_ceiling_failure_count']}",
        f"- note: this bucket means oracle did not beat chosen; it is not the same as candidate-pool failure.",
        "",
        "## Hard Candidate-Pool Failure Issues",
        "",
        "| issue | best_hit | missing_front | missing_back | union_front | flags | anti_consensus |",
        "|---|---:|---|---|---:|---|---|",
    ]
    for row in payload["top_validation_hard_ceiling_failures"]:
        lines.append(
            f"| {row['issue_id']} | {row['best_front_hits']}+{row['best_back_hits']} | "
            f"{row['front_missing_truth']} | {row['back_missing_truth']} | {row['union_front_count']} | "
            f"{', '.join(row['flags'])} | {row['anti_consensus_needed']} |"
        )

    lines.extend(
        [
            "",
            "## Low Diversity Issues",
            "",
            "| issue | failure_type | union_front | avg_jaccard | best_hit | missing_front | consensus_front |",
            "|---|---|---:|---:|---:|---|---|",
        ]
    )
    for row in payload["top_validation_low_diversity_issues"]:
        lines.append(
            f"| {row['issue_id']} | {row['failure_type']} | {row['union_front_count']} | "
            f"{row['front_avg_pair_jaccard']} | {row['best_front_hits']}+{row['best_back_hits']} | "
            f"{row['front_missing_truth']} | {row['consensus_front_numbers']} |"
        )

    lines.extend(["", "## Recommendations", ""])
    for item in payload["recommendations"]:
        lines.append(f"- {item}")
    return "\n".join(lines) + "\n"


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = build_payload()
    # Rebuild full issue rows for durable JSONL outputs.
    issue_scores = load_jsonl(ISSUE_SCORES_PATH)
    candidate_rows = load_jsonl(CANDIDATE_ROWS_PATH)
    rows_by_phase_issue: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in candidate_rows:
        rows_by_phase_issue[(str(row["phase"]), str(row["issue_id"]))].append(row)
    full_issue_rows = [
        issue_candidate_analysis(score, rows_by_phase_issue[(str(score["phase"]), str(score["issue_id"]))])
        for score in issue_scores
        if (str(score["phase"]), str(score["issue_id"])) in rows_by_phase_issue
    ]
    validation_signal_rows = [
        row
        for row in full_issue_rows
        if row["phase"] == "validation" and row["failure_type"] == "signal_layer_failure"
    ]
    validation_hard_rows = [
        row
        for row in full_issue_rows
        if row["phase"] == "validation" and row["hard_ceiling_failure"]
    ]

    json_path = OUTPUT_DIR / "candidate_pool_ceiling_latest.json"
    md_path = OUTPUT_DIR / "candidate_pool_ceiling_latest.md"
    issue_rows_path = OUTPUT_DIR / "candidate_pool_issue_rows_latest.jsonl"
    signal_rows_path = OUTPUT_DIR / "signal_layer_failure_issues_latest.jsonl"
    hard_rows_path = OUTPUT_DIR / "hard_ceiling_failure_issues_latest.jsonl"

    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(build_markdown(payload), encoding="utf-8")
    write_jsonl(issue_rows_path, full_issue_rows)
    write_jsonl(signal_rows_path, validation_signal_rows)
    write_jsonl(hard_rows_path, validation_hard_rows)
    print(
        json.dumps(
            {
                "report": str(md_path),
                "json": str(json_path),
                "issue_rows": str(issue_rows_path),
                "signal_layer_failure_rows": str(signal_rows_path),
                "hard_ceiling_failure_rows": str(hard_rows_path),
                "validation_signal_layer_failure_count": len(validation_signal_rows),
                "validation_hard_ceiling_failure_count": len(validation_hard_rows),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
