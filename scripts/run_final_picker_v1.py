from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.run_strategy_review import (  # noqa: E402
    FOCUS_VALIDATION_ISSUES,
    apply_trained_meta_selector_v1,
    build_rows_by_issue,
    clean_release_conflict_review_signal,
    is_high_grade,
)


STRATEGY_REVIEW_DIR = ROOT_DIR / "data" / "reports" / "strategy_review"
FINAL_PICKER_DIR = ROOT_DIR / "data" / "reports" / "final_picker"


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def summarize_final_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    profits = np.array([float(row.get("ticket_profit", 0.0)) for row in rows], dtype=np.float64)
    sorted_desc = np.sort(profits)[::-1] if profits.size else np.array([], dtype=np.float64)
    total_profit = float(profits.sum()) if profits.size else 0.0
    return {
        "issue_count": len(rows),
        "total_profit": round(total_profit, 6),
        "winning_ticket_count": int(sum(1 for row in rows if int(row.get("prize_level", 0)) > 0)),
        "high_grade_hit_count": int(
            sum(1 for row in rows if is_high_grade(int(row.get("front_hits", 0)), int(row.get("back_hits", 0))))
        ),
        "choice_counts": dict(Counter(str(row["final_candidate_id"]) for row in rows)),
        "needs_review_count": int(sum(1 for row in rows if bool(row["needs_review"]))),
        "review_reason_counts": dict(Counter(reason for row in rows for reason in row["review_reasons"])),
        "right_tail_metrics": {
            "total_profit": round(total_profit, 6),
            "profit_without_best_issue": round(total_profit - (float(sorted_desc[0]) if sorted_desc.size else 0.0), 6),
            "profit_without_top3_issues": round(total_profit - float(sorted_desc[:3].sum() if sorted_desc.size else 0.0), 6),
            "median_profit_per_issue": round(float(np.median(profits)) if profits.size else 0.0, 6),
        },
    }


def build_final_picker_rows(
    *,
    candidate_rows: list[dict[str, Any]],
    selector_baseline_rules: list[dict[str, Any]],
    fixed_share_traces: list[dict[str, Any]],
    phase: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows_by_issue = build_rows_by_issue(candidate_rows)
    baseline_choice_map, baseline_traces, _ = apply_trained_meta_selector_v1(
        candidate_rows=candidate_rows,
        selected_rules=selector_baseline_rules,
        selector_mode="selector_baseline_v1",
    )
    fixed_share_trace_by_issue = {
        f"{row['phase']}::{row['issue_id']}": row
        for row in fixed_share_traces
    }

    final_rows: list[dict[str, Any]] = []
    for issue_key, rows in sorted(rows_by_issue.items(), key=lambda item: item[0]):
        row_map = {str(row["candidate_id"]): row for row in rows}
        issue_phase, issue_id = issue_key.split("::", 1)
        if str(issue_phase) != str(phase):
            continue
        baseline_candidate_id = str(baseline_choice_map[issue_key])
        baseline_candidate = row_map[baseline_candidate_id]
        fixed_share_trace = dict(fixed_share_trace_by_issue.get(issue_key, {}))
        fixed_share_candidate_id = str(fixed_share_trace.get("selected_candidate_id") or "")
        baseline_trace = dict(baseline_traces.get(issue_key, {}))
        final_candidate_id = fixed_share_candidate_id or baseline_candidate_id
        final_candidate = row_map[final_candidate_id]
        final_source = "fixed_share_selector_v1" if fixed_share_candidate_id else "selector_baseline_v1"

        review_reasons: list[str] = []
        advisory_notes: list[str] = []
        if not fixed_share_candidate_id:
            review_reasons.append("missing_right_tail_challenger")
        if bool(fixed_share_trace.get("needs_review")):
            review_reasons.extend(str(reason) for reason in fixed_share_trace.get("review_reasons", []) or ["right_tail_trace_needs_review"])
        if fixed_share_candidate_id and fixed_share_candidate_id != baseline_candidate_id:
            advisory_notes.append("baseline_disagrees_with_right_tail_plan")

        clean_conflict = clean_release_conflict_review_signal(
            selected_candidate_id=final_candidate_id,
            rows_by_candidate=row_map,
        )
        if bool(clean_conflict["triggered"]):
            review_reasons.append("final_clean_release_conflict")

        review_reasons = sorted(set(review_reasons))
        advisory_notes = sorted(set(advisory_notes))
        needs_review = bool(review_reasons)
        if needs_review:
            confidence = "low"
        else:
            confidence = "normal"

        if not fixed_share_candidate_id:
            reason = (
                "fixed_share_selector_v1 trace missing, fallback to selector_baseline_v1; "
                f"baseline={baseline_candidate_id}"
            )
        elif "final_clean_release_conflict" in review_reasons:
            details = clean_conflict.get("details", {})
            reason = (
                "right-tail candidate kept, but clean_release challenger has strong conflict; "
                f"front_swap={details.get('front_swap')}, clean_delta={details.get('clean_release_count_delta')}"
            )
        elif fixed_share_candidate_id != baseline_candidate_id:
            reason = (
                "right-tail challenger overrides selector_baseline_v1; "
                f"baseline={baseline_candidate_id}, right_tail={fixed_share_candidate_id}"
            )
        else:
            reason = "right-tail challenger and selector_baseline_v1 agree"

        final_rows.append(
            {
                "phase": str(issue_phase),
                "issue_id": str(issue_id),
                "draw_date": str(final_candidate["draw_date"]),
                "final_candidate_id": final_candidate_id,
                "final_source": final_source,
                "front": list(final_candidate["ticket_front"]),
                "back": list(final_candidate["ticket_back"]),
                "selector_baseline_candidate_id": baseline_candidate_id,
                "selector_baseline_ticket_profit": round(float(baseline_candidate.get("ticket_profit", 0.0)), 6),
                "fixed_share_candidate_id": fixed_share_candidate_id,
                "needs_review": needs_review,
                "review_reasons": review_reasons,
                "advisory_notes": advisory_notes,
                "confidence": confidence,
                "reason": reason,
                "selector_baseline_trace": {
                    "selected_rule_id": baseline_trace.get("selected_rule_id"),
                    "selector_rules_triggered": list(baseline_trace.get("selector_rules_triggered", [])),
                },
                "fixed_share_trace": {
                    "needs_review": bool(fixed_share_trace.get("needs_review")),
                    "review_reasons": list(fixed_share_trace.get("review_reasons", [])),
                    "soft_review_reasons": list(fixed_share_trace.get("soft_review_reasons", [])),
                    "pre_scores": dict(fixed_share_trace.get("pre_scores", {})),
                },
                "clean_release_vs_baseline_conflict": clean_conflict,
                "ticket_profit": round(float(final_candidate.get("ticket_profit", 0.0)), 6),
                "ticket_revenue": round(float(final_candidate.get("ticket_revenue", 0.0)), 6),
                "front_hits": int(final_candidate.get("front_hits", 0)),
                "back_hits": int(final_candidate.get("back_hits", 0)),
                "prize_level": int(final_candidate.get("prize_level", 0)),
            }
        )

    focus = {
        issue_id: next((row for row in final_rows if str(row["issue_id"]) == str(issue_id)), None)
        for issue_id in FOCUS_VALIDATION_ISSUES
    }
    return final_rows, focus


def build_payload(
    *,
    strategy_payload: dict[str, Any],
    final_rows: list[dict[str, Any]],
    focus: dict[str, Any],
    phase: str,
) -> dict[str, Any]:
    summary = summarize_final_rows(final_rows)
    baseline_profit = float(sum(float(row.get("selector_baseline_ticket_profit", 0.0)) for row in final_rows))
    final_profit = float(summary["total_profit"])
    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "final_picker_version": "final_picker_v1",
        "phase": str(phase),
        "positioning": "收束层：默认采用 fixed_share_selector_v1 的右尾保护候选，只在缺失时回退 selector_baseline_v1，并输出 review flag。",
        "rules": [
            "default_use_fixed_share_selector_v1_candidate",
            "if_fixed_share_missing_fallback_to_selector_baseline_v1",
            "if_fixed_share_trace_needs_review_inherit",
            "if_final_clean_release_conflict_needs_review",
            "never_generate_8th_candidate",
        ],
        "source_strategy_review": {
            "created_at": strategy_payload.get("created_at"),
            "selector_mode": strategy_payload.get("meta_selector_interface", {}).get("selector_mode"),
            "primary_objective": strategy_payload.get("meta_selector_interface", {}).get("primary_objective"),
            "base_window_keys": strategy_payload.get("base_window_keys"),
            "candidate_ids": strategy_payload.get("candidate_ids"),
        },
        "summary": summary,
        "baseline_consistency_check": {
            "final_profit": round(final_profit, 6),
            "selector_baseline_profit": round(baseline_profit, 6),
            "delta_vs_selector_baseline": round(final_profit - baseline_profit, 6),
            "note": "final_picker_v1 now follows the right-tail challenger by default, so delta_vs_selector_baseline is a real execution delta.",
        },
        "focus_issues": focus,
        "issue_rows": final_rows,
    }


def build_markdown(payload: dict[str, Any]) -> str:
    summary = payload["summary"]
    lines = [
        "# final_picker_v1",
        "",
        f"- 生成时间：{payload['generated_at']}",
        f"- 阶段：{payload['phase']}",
        f"- 定位：{payload['positioning']}",
        f"- 总期数：{summary['issue_count']}",
        f"- 总盈亏：{summary['total_profit']}",
        f"- 中奖期数：{summary['winning_ticket_count']}",
        f"- needs_review_count：{summary['needs_review_count']}",
        f"- review_reason_counts：{summary['review_reason_counts']}",
        f"- delta_vs_selector_baseline：{payload['baseline_consistency_check']['delta_vs_selector_baseline']}",
        "",
        "## Focus Issues",
        "",
    ]
    for issue_id in FOCUS_VALIDATION_ISSUES:
        row = payload["focus_issues"].get(issue_id)
        if not row:
            lines.append(f"- {issue_id}: not_available")
            continue
        lines.append(
            f"- {issue_id}: final={row['final_candidate_id']} ({row['final_source']}) | "
            f"baseline={row['selector_baseline_candidate_id']} | fixed_share={row['fixed_share_candidate_id']} | "
            f"needs_review={row['needs_review']} | reasons={row['review_reasons']} | profit={row['ticket_profit']}"
        )
    lines.extend(
        [
            "",
            "## Issue Rows",
            "",
            "| issue | final | source | baseline | fixed_share | needs_review | confidence | reasons | ticket | profit |",
            "|---|---|---|---|---|---|---|---|---|---:|",
        ]
    )
    for row in payload["issue_rows"]:
        ticket = " ".join(f"{int(n):02d}" for n in row["front"]) + " + " + " ".join(
            f"{int(n):02d}" for n in row["back"]
        )
        lines.append(
            f"| {row['issue_id']} | {row['final_candidate_id']} | {row['final_source']} | "
            f"{row['selector_baseline_candidate_id']} | {row['fixed_share_candidate_id']} | "
            f"{row['needs_review']} | {row['confidence']} | {','.join(row['review_reasons']) or 'none'} | "
            f"{ticket} | {row['ticket_profit']} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Collapse existing selector outputs into one final candidate per issue.")
    parser.add_argument("--strategy-review-json", default=str(STRATEGY_REVIEW_DIR / "strategy_review_latest.json"))
    parser.add_argument("--candidate-rows", default=str(STRATEGY_REVIEW_DIR / "candidate_rows_latest.jsonl"))
    parser.add_argument("--selector-baseline-json", default=str(STRATEGY_REVIEW_DIR / "selector_baseline_v1.json"))
    parser.add_argument("--fixed-share-trace", default=str(STRATEGY_REVIEW_DIR / "selector_weight_trace_latest.jsonl"))
    parser.add_argument("--phase", default="validation")
    args = parser.parse_args()

    strategy_payload = json.loads(Path(args.strategy_review_json).read_text(encoding="utf-8"))
    candidate_rows = load_jsonl(Path(args.candidate_rows))
    selector_baseline = json.loads(Path(args.selector_baseline_json).read_text(encoding="utf-8"))
    fixed_share_traces = load_jsonl(Path(args.fixed_share_trace))
    final_rows, focus = build_final_picker_rows(
        candidate_rows=candidate_rows,
        selector_baseline_rules=list(selector_baseline["selected_rules"]),
        fixed_share_traces=fixed_share_traces,
        phase=str(args.phase),
    )
    payload = build_payload(
        strategy_payload=strategy_payload,
        final_rows=final_rows,
        focus=focus,
        phase=str(args.phase),
    )

    FINAL_PICKER_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = FINAL_PICKER_DIR / f"final_picker_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    json_path = run_dir / "final_picker.json"
    md_path = run_dir / "final_picker.md"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    markdown = build_markdown(payload)
    md_path.write_text(markdown, encoding="utf-8")
    latest_json = FINAL_PICKER_DIR / "final_picker_latest.json"
    latest_md = FINAL_PICKER_DIR / "final_picker_latest.md"
    latest_json.write_text(json_path.read_text(encoding="utf-8"), encoding="utf-8")
    latest_md.write_text(markdown, encoding="utf-8")

    print(
        json.dumps(
            {
                "run_dir": str(run_dir),
                "summary": payload["summary"],
                "baseline_consistency_check": payload["baseline_consistency_check"],
                "focus_issues": payload["focus_issues"],
                "outputs": {"json": str(latest_json), "md": str(latest_md)},
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
