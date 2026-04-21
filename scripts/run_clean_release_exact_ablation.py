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

from scripts.run_strategy_review import (  # noqa: E402
    FOCUS_VALIDATION_ISSUES,
    STRATEGY_CANDIDATE_IDS,
    apply_trained_meta_selector_v1,
    better_by_priority,
    build_rows_by_issue,
    clean_release_conflict_review_signal,
    is_high_grade,
    prize_quality,
    profit_rank_tuple,
    strictly_better_prize,
    strictly_better_profit,
    ticket_swap_count,
)


REPORT_DIR = ROOT_DIR / "data" / "reports" / "clean_release_exact_ablation"
STRATEGY_REVIEW_DIR = ROOT_DIR / "data" / "reports" / "strategy_review"


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def right_tail_metrics(values: list[float], issue_ids: list[str] | None = None) -> dict[str, Any]:
    arr = np.array([float(value) for value in values], dtype=np.float64)
    total = float(arr.sum()) if arr.size else 0.0
    sorted_desc = np.sort(arr)[::-1] if arr.size else np.array([], dtype=np.float64)
    best = float(sorted_desc[0]) if sorted_desc.size else 0.0
    top3 = float(sorted_desc[:3].sum()) if sorted_desc.size else 0.0
    best_issue = None
    if issue_ids and values:
        best_issue = str(issue_ids[int(np.argmax(arr))])
    return {
        "total_profit_delta": round(total, 6),
        "profit_without_best_issue": round(total - best, 6),
        "profit_without_top3_issues": round(total - top3, 6),
        "median_profit_delta": round(float(np.median(arr)) if arr.size else 0.0, 6),
        "best_issue": best_issue,
        "best_issue_contribution_ratio": None if total <= 0.0 else round(best / total, 6),
    }


def bucket_clean_count(value: int) -> str:
    if int(value) <= 0:
        return "0"
    if int(value) == 1:
        return "1"
    if int(value) == 2:
        return "2"
    return "3+"


def bucket_repeat_count(value: int) -> str:
    if int(value) <= 1:
        return "0-1"
    if int(value) == 2:
        return "2"
    return "3+"


def bucket_swap_count(value: int) -> str:
    if int(value) <= 1:
        return "0-1"
    if int(value) == 2:
        return "2"
    return "3+"


def bucket_entity_groups(value: int) -> str:
    if int(value) <= 4:
        return "<=4"
    if int(value) == 5:
        return "5"
    return ">=6"


def singleton_bucket(value: float, low_cut: float, high_cut: float) -> str:
    if float(value) <= float(low_cut):
        return "low"
    if float(value) <= float(high_cut):
        return "mid"
    return "high"


def row_delta_payload(clean_row: dict[str, Any], other_row: dict[str, Any], prefix: str) -> dict[str, Any]:
    clean_prize_quality = prize_quality(int(clean_row["prize_level"]))
    other_prize_quality = prize_quality(int(other_row["prize_level"]))
    return {
        f"profit_delta_vs_{prefix}": round(float(clean_row["ticket_profit"]) - float(other_row["ticket_profit"]), 6),
        f"priority_delta_vs_{prefix}": round(float(clean_row["priority_score"]) - float(other_row["priority_score"]), 6),
        f"prize_delta_vs_{prefix}": int(clean_prize_quality - other_prize_quality),
        f"front_swap_vs_{prefix}": int(ticket_swap_count(clean_row["ticket_front"], other_row["ticket_front"])),
        f"back_swap_vs_{prefix}": int(ticket_swap_count(clean_row["ticket_back"], other_row["ticket_back"])),
        f"clean_profit_better_than_{prefix}": bool(strictly_better_profit(clean_row, other_row)),
        f"clean_priority_better_than_{prefix}": bool(better_by_priority(clean_row, other_row)),
        f"clean_prize_better_than_{prefix}": bool(strictly_better_prize(clean_row, other_row)),
    }


def classify_delta(row: dict[str, Any], prefix: str) -> str:
    if float(row[f"profit_delta_vs_{prefix}"]) > 0.0:
        return "profit_improving"
    if float(row[f"priority_delta_vs_{prefix}"]) > 0.0 and int(row[f"prize_delta_vs_{prefix}"]) <= 0:
        return "priority_only"
    return "signal_layer_failure"


def summarize_rows(rows: list[dict[str, Any]], *, delta_key: str, class_key: str) -> dict[str, Any]:
    values = [float(row[delta_key]) for row in rows]
    issue_ids = [str(row["issue_id"]) for row in rows]
    validation_values = [float(row[delta_key]) for row in rows if str(row["phase"]) == "validation"]
    return {
        "issue_count": len(rows),
        "profit_improving_count": int(sum(1 for row in rows if str(row[class_key]) == "profit_improving")),
        "priority_only_count": int(sum(1 for row in rows if str(row[class_key]) == "priority_only")),
        "signal_layer_failure_count": int(sum(1 for row in rows if str(row[class_key]) == "signal_layer_failure")),
        "avg_profit_delta": round(float(np.mean(values)) if values else 0.0, 6),
        "total_profit_delta": round(float(sum(values)), 6),
        "validation_profit_delta": round(float(sum(validation_values)), 6),
        "right_tail_metrics": right_tail_metrics(values, issue_ids),
    }


def summarize_by_bucket(rows: list[dict[str, Any]], *, bucket_key: str, delta_key: str, class_key: str) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row[bucket_key])].append(row)
    return {
        bucket: summarize_rows(bucket_rows, delta_key=delta_key, class_key=class_key)
        for bucket, bucket_rows in sorted(grouped.items(), key=lambda item: item[0])
    }


def build_conflict_summary(rows: list[dict[str, Any]], *, prefix: str) -> dict[str, Any]:
    conflict_rows = [row for row in rows if int(row[f"front_swap_vs_{prefix}"]) > 0 or int(row[f"back_swap_vs_{prefix}"]) > 0]
    clean_profit_wins = [row for row in conflict_rows if float(row[f"profit_delta_vs_{prefix}"]) > 0.0]
    other_profit_wins = [row for row in conflict_rows if float(row[f"profit_delta_vs_{prefix}"]) < 0.0]
    ties = [row for row in conflict_rows if float(row[f"profit_delta_vs_{prefix}"]) == 0.0]
    return {
        "conflict_issue_count": len(conflict_rows),
        "clean_profit_win_count": len(clean_profit_wins),
        "other_profit_win_count": len(other_profit_wins),
        "profit_tie_count": len(ties),
        "total_profit_delta_clean_minus_other": round(
            float(sum(float(row[f"profit_delta_vs_{prefix}"]) for row in conflict_rows)),
            6,
        ),
        "validation_profit_delta_clean_minus_other": round(
            float(sum(float(row[f"profit_delta_vs_{prefix}"]) for row in conflict_rows if str(row["phase"]) == "validation")),
            6,
        ),
        "right_tail_metrics": right_tail_metrics(
            [float(row[f"profit_delta_vs_{prefix}"]) for row in conflict_rows],
            [str(row["issue_id"]) for row in conflict_rows],
        ),
    }


def build_issue_rows(
    *,
    candidate_rows: list[dict[str, Any]],
    issue_scores: list[dict[str, Any]],
    selector_baseline_rules: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows_by_issue = build_rows_by_issue(candidate_rows)
    issue_score_by_key = {
        f"{item['phase']}::{item['issue_id']}": item
        for item in issue_scores
    }
    baseline_choice_map, baseline_traces, _ = apply_trained_meta_selector_v1(
        candidate_rows=candidate_rows,
        selected_rules=selector_baseline_rules,
        selector_mode="selector_baseline_v1",
    )
    selection_singletons = [
        float(rows["clean_release_adjusted"]["back_singleton_score_summary"]["mean"])
        for issue_key, rows in rows_by_issue.items()
        if issue_key.startswith("selection::")
    ]
    low_cut = float(np.quantile(selection_singletons, 1.0 / 3.0)) if selection_singletons else 0.0
    high_cut = float(np.quantile(selection_singletons, 2.0 / 3.0)) if selection_singletons else 0.0

    issue_rows: list[dict[str, Any]] = []
    for issue_key, row_map in sorted(rows_by_issue.items(), key=lambda item: item[0]):
        phase, issue_id = issue_key.split("::", 1)
        clean = row_map["clean_release_adjusted"]
        baseline = row_map["baseline_window"]
        entity = row_map["entity_structure_first"]
        tail = row_map["tail_structure_first"]
        issue_score = issue_score_by_key.get(issue_key, {})
        baseline_trace = baseline_traces.get(issue_key, {})
        clean_singleton_mean = float(clean["back_singleton_score_summary"]["mean"])
        row: dict[str, Any] = {
            "phase": phase,
            "issue_id": issue_id,
            "draw_date": str(clean["draw_date"]),
            "current_selector_candidate_id": str(issue_score.get("chosen_candidate_id", "")),
            "oracle_profit_best_candidate_id": str(issue_score.get("oracle_profit_best", {}).get("candidate_id", "")),
            "oracle_priority_best_candidate_id": str(issue_score.get("oracle_priority_best", {}).get("candidate_id", "")),
            "failure_type": str(issue_score.get("failure_type", "")),
            "clean_ticket_front": list(clean["ticket_front"]),
            "clean_ticket_back": list(clean["ticket_back"]),
            "baseline_ticket_front": list(baseline["ticket_front"]),
            "baseline_ticket_back": list(baseline["ticket_back"]),
            "entity_ticket_front": list(entity["ticket_front"]),
            "entity_ticket_back": list(entity["ticket_back"]),
            "tail_ticket_front": list(tail["ticket_front"]),
            "tail_ticket_back": list(tail["ticket_back"]),
            "truth_front": list(clean["truth_front"]),
            "truth_back": list(clean["truth_back"]),
            "clean_front_hits": int(clean["front_hits"]),
            "clean_back_hits": int(clean["back_hits"]),
            "clean_prize_level": int(clean["prize_level"]),
            "clean_ticket_profit": round(float(clean["ticket_profit"]), 6),
            "clean_priority_score": round(float(clean["priority_score"]), 6),
            "clean_release_count": int(clean["front_clean_release_count"]),
            "front_repeat_count": int(clean["front_repeat_count"]),
            "entity_groups": int(clean["entity_structure_state"]["combined_entity_group_count"]),
            "entity_bridge": int(clean["entity_structure_state"]["cross_zone_entity_bridge"]),
            "back_singleton_mean": round(clean_singleton_mean, 6),
            "baseline_rule_triggered": bool(str(baseline_choice_map.get(issue_key)) == "baseline_window"),
            "tail_rule_triggered": bool(str(baseline_choice_map.get(issue_key)) == "tail_structure_first"),
            "clean_rule_triggered": bool(str(baseline_choice_map.get(issue_key)) == "clean_release_adjusted"),
            "selector_baseline_selected_candidate_id": str(baseline_choice_map.get(issue_key, "")),
            "selector_baseline_selected_rule_id": baseline_trace.get("selected_rule_id"),
            "baseline_vs_clean_conflict_signal": clean_release_conflict_review_signal(
                selected_candidate_id="baseline_window",
                rows_by_candidate=row_map,
            ),
        }
        row.update(row_delta_payload(clean, entity, "entity"))
        row.update(row_delta_payload(clean, baseline, "baseline"))
        row.update(row_delta_payload(clean, tail, "tail"))
        row["class_vs_entity"] = classify_delta(row, "entity")
        row["class_vs_baseline"] = classify_delta(row, "baseline")
        row["class_vs_tail"] = classify_delta(row, "tail")
        row["clean_release_count_bucket"] = bucket_clean_count(int(row["clean_release_count"]))
        row["front_repeat_count_bucket"] = bucket_repeat_count(int(row["front_repeat_count"]))
        row["front_swap_count_bucket"] = bucket_swap_count(int(row["front_swap_vs_entity"]))
        row["front_swap_vs_baseline_bucket"] = bucket_swap_count(int(row["front_swap_vs_baseline"]))
        row["entity_groups_bucket"] = bucket_entity_groups(int(row["entity_groups"]))
        row["entity_bridge_bucket"] = str(int(row["entity_bridge"]))
        row["back_singleton_bucket"] = singleton_bucket(clean_singleton_mean, low_cut, high_cut)
        row["replacement_tags_vs_baseline"] = []
        if int(baseline["front_repeat_count"]) >= 3 and int(clean["front_repeat_count"]) < int(baseline["front_repeat_count"]):
            row["replacement_tags_vs_baseline"].append("replaces_high_repeat")
        if int(clean["entity_structure_state"]["combined_entity_group_count"]) != int(
            baseline["entity_structure_state"]["combined_entity_group_count"]
        ):
            row["replacement_tags_vs_baseline"].append("changes_entity_structure")
        if int(clean["tail_structure_state"]["combined_tail_group_count"]) != int(
            baseline["tail_structure_state"]["combined_tail_group_count"]
        ):
            row["replacement_tags_vs_baseline"].append("changes_tail_structure")
        if float(clean["selection_score_log"]) > float(baseline["selection_score_log"]):
            row["replacement_tags_vs_baseline"].append("clean_pre_score_higher")
        issue_rows.append(row)

    threshold_payload = {
        "back_singleton_low_cut": round(low_cut, 6),
        "back_singleton_high_cut": round(high_cut, 6),
    }
    return issue_rows, threshold_payload


def build_26029_diagnostic(issue_rows: list[dict[str, Any]], issue_scores: list[dict[str, Any]]) -> dict[str, Any]:
    row = next(item for item in issue_rows if str(item["phase"]) == "validation" and str(item["issue_id"]) == "26029")
    issue_score = next(
        item for item in issue_scores if str(item["phase"]) == "validation" and str(item["issue_id"]) == "26029"
    )
    trace = dict(issue_score.get("selector_trace", {}))
    conflict_signal = dict(row["baseline_vs_clean_conflict_signal"])
    return {
        "issue_id": "26029",
        "current_selector_selected_candidate_id": str(issue_score["chosen_candidate_id"]),
        "oracle_profit_best_candidate_id": str(issue_score["oracle_profit_best"]["candidate_id"]),
        "baseline_rule_triggered": bool(row["baseline_rule_triggered"]),
        "baseline_selected_rule_id": row["selector_baseline_selected_rule_id"],
        "baseline_trigger_reason": (
            "selector_baseline_v1 selected baseline_window"
            if bool(row["baseline_rule_triggered"])
            else "baseline_window was selected by fixed_share weight/prior, not by baseline rule trace"
        ),
        "clean_release_why_better": {
            "profit_delta_vs_baseline": row["profit_delta_vs_baseline"],
            "priority_delta_vs_baseline": row["priority_delta_vs_baseline"],
            "front_swap_vs_baseline": row["front_swap_vs_baseline"],
            "clean_release_count_delta": conflict_signal.get("details", {}).get("clean_release_count_delta"),
            "front_repeat_count_delta": conflict_signal.get("details", {}).get("front_repeat_count_delta"),
            "clean_hits": f"{row['clean_front_hits']}+{row['clean_back_hits']}",
            "clean_ticket_profit": row["clean_ticket_profit"],
        },
        "pre_patch_missing_review_reason": (
            "fixed_share_v1 old hard review only used weight conflict; baseline prior made baseline_window lead strongly, so 26029 was not flagged."
        ),
        "clean_release_vs_baseline_conflict_would_trigger": bool(conflict_signal.get("triggered")),
        "after_patch_needs_review": bool(trace.get("needs_review")),
        "after_patch_review_reasons": list(trace.get("review_reasons", trace.get("needs_review_reasons", []))),
    }


def build_report_payload(
    *,
    strategy_payload: dict[str, Any],
    issue_rows: list[dict[str, Any]],
    issue_scores: list[dict[str, Any]],
    thresholds: dict[str, Any],
) -> dict[str, Any]:
    bucket_keys = [
        "clean_release_count_bucket",
        "front_repeat_count_bucket",
        "front_swap_count_bucket",
        "front_swap_vs_baseline_bucket",
        "entity_groups_bucket",
        "entity_bridge_bucket",
        "back_singleton_bucket",
        "baseline_rule_triggered",
        "tail_rule_triggered",
    ]
    bucket_summary = {
        bucket_key: summarize_by_bucket(
            issue_rows,
            bucket_key=bucket_key,
            delta_key="profit_delta_vs_entity",
            class_key="class_vs_entity",
        )
        for bucket_key in bucket_keys
    }
    validation_rows = [row for row in issue_rows if str(row["phase"]) == "validation"]
    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "source_strategy_review": {
            "created_at": strategy_payload.get("created_at"),
            "workflow_mode": strategy_payload.get("workflow_mode"),
            "base_window_keys": strategy_payload.get("base_window_keys"),
            "base_tail_feature_keys": strategy_payload.get("base_tail_feature_keys"),
            "base_entity_feature_keys": strategy_payload.get("base_entity_feature_keys"),
            "candidate_ids": strategy_payload.get("candidate_ids", list(STRATEGY_CANDIDATE_IDS)),
            "selection_period": {
                "start": strategy_payload.get("selection", {}).get("period_start"),
                "end": strategy_payload.get("selection", {}).get("period_end"),
            },
            "validation_period": {
                "start": strategy_payload.get("validation", {}).get("period_start"),
                "end": strategy_payload.get("validation", {}).get("period_end"),
            },
        },
        "experiment_scope": "single ticket, 7-window base, current feat_202/entity signal structure, existing 7 candidates",
        "back_singleton_bucket_thresholds": thresholds,
        "overall_vs_entity": summarize_rows(issue_rows, delta_key="profit_delta_vs_entity", class_key="class_vs_entity"),
        "validation_vs_entity": summarize_rows(validation_rows, delta_key="profit_delta_vs_entity", class_key="class_vs_entity"),
        "bucket_summary_vs_entity": bucket_summary,
        "front_replacement_count_summary_vs_entity": summarize_by_bucket(
            issue_rows,
            bucket_key="front_swap_count_bucket",
            delta_key="profit_delta_vs_entity",
            class_key="class_vs_entity",
        ),
        "conflict_summary": {
            "clean_vs_baseline": build_conflict_summary(issue_rows, prefix="baseline"),
            "clean_vs_entity": build_conflict_summary(issue_rows, prefix="entity"),
            "clean_vs_tail": build_conflict_summary(issue_rows, prefix="tail"),
        },
        "triggered_clean_release_vs_baseline_conflict": summarize_rows(
            [row for row in issue_rows if bool(row["baseline_vs_clean_conflict_signal"]["triggered"])],
            delta_key="profit_delta_vs_baseline",
            class_key="class_vs_baseline",
        ),
        "diagnostic_26029": build_26029_diagnostic(issue_rows, issue_scores),
    }


def build_markdown(payload: dict[str, Any]) -> str:
    lines = [
        "# clean_release 精确消融报告",
        "",
        f"- 生成时间：{payload['generated_at']}",
        f"- 实验口径：{payload['experiment_scope']}",
        f"- 基座窗口：{'+'.join(payload['source_strategy_review']['base_window_keys'])}",
        f"- selection：{payload['source_strategy_review']['selection_period']['start']} ~ {payload['source_strategy_review']['selection_period']['end']}",
        f"- validation：{payload['source_strategy_review']['validation_period']['start']} ~ {payload['source_strategy_review']['validation_period']['end']}",
        f"- back_singleton 分桶阈值：{payload['back_singleton_bucket_thresholds']}",
        "",
        "## 总体结论",
        "",
        f"- clean_release vs entity 总盈亏差：{payload['overall_vs_entity']['total_profit_delta']}",
        f"- clean_release vs entity 验证期盈亏差：{payload['overall_vs_entity']['validation_profit_delta']}",
        f"- profit_improving：{payload['overall_vs_entity']['profit_improving_count']}",
        f"- priority_only：{payload['overall_vs_entity']['priority_only_count']}",
        f"- signal_layer_failure：{payload['overall_vs_entity']['signal_layer_failure_count']}",
        "",
        "## 冲突可靠性",
        "",
        "| conflict | issue_count | clean_profit_win | other_profit_win | tie | total_delta | validation_delta | p_without_top3 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key, item in payload["conflict_summary"].items():
        lines.append(
            f"| {key} | {item['conflict_issue_count']} | {item['clean_profit_win_count']} | "
            f"{item['other_profit_win_count']} | {item['profit_tie_count']} | "
            f"{item['total_profit_delta_clean_minus_other']} | {item['validation_profit_delta_clean_minus_other']} | "
            f"{item['right_tail_metrics']['profit_without_top3_issues']} |"
        )
    lines.extend(
        [
            "",
            "## clean_release_vs_baseline_conflict",
            "",
            f"- 触发样本数：{payload['triggered_clean_release_vs_baseline_conflict']['issue_count']}",
            f"- profit_improving：{payload['triggered_clean_release_vs_baseline_conflict']['profit_improving_count']}",
            f"- priority_only：{payload['triggered_clean_release_vs_baseline_conflict']['priority_only_count']}",
            f"- signal_layer_failure：{payload['triggered_clean_release_vs_baseline_conflict']['signal_layer_failure_count']}",
            f"- total_profit_delta：{payload['triggered_clean_release_vs_baseline_conflict']['total_profit_delta']}",
            f"- validation_profit_delta：{payload['triggered_clean_release_vs_baseline_conflict']['validation_profit_delta']}",
            "",
            "## 26029 固定诊断",
            "",
        ]
    )
    diag = payload["diagnostic_26029"]
    lines.extend(
        [
            f"- 当前 selector 选中：{diag['current_selector_selected_candidate_id']}",
            f"- oracle_profit_best：{diag['oracle_profit_best_candidate_id']}",
            f"- baseline_rule_triggered：{diag['baseline_rule_triggered']}",
            f"- baseline_selected_rule_id：{diag['baseline_selected_rule_id']}",
            f"- clean_release 盈亏差：{diag['clean_release_why_better']['profit_delta_vs_baseline']}",
            f"- clean_release 前区替换数：{diag['clean_release_why_better']['front_swap_vs_baseline']}",
            f"- clean_release_vs_baseline_conflict_would_trigger：{diag['clean_release_vs_baseline_conflict_would_trigger']}",
            f"- after_patch_needs_review：{diag['after_patch_needs_review']}",
            f"- after_patch_review_reasons：{diag['after_patch_review_reasons']}",
            "",
            "## 关键分桶",
            "",
        ]
    )
    for bucket_key, bucket_rows in payload["bucket_summary_vs_entity"].items():
        lines.extend([f"### {bucket_key}", "", "| bucket | issue_count | profit | priority_only | signal_fail | total_delta | validation_delta |"])
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for bucket, item in bucket_rows.items():
            lines.append(
                f"| {bucket} | {item['issue_count']} | {item['profit_improving_count']} | "
                f"{item['priority_only_count']} | {item['signal_layer_failure_count']} | "
                f"{item['total_profit_delta']} | {item['validation_profit_delta']} |"
            )
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Exact clean_release ablation from strategy_review candidate rows.")
    parser.add_argument("--strategy-review-json", default=str(STRATEGY_REVIEW_DIR / "strategy_review_latest.json"))
    parser.add_argument("--candidate-rows", default=str(STRATEGY_REVIEW_DIR / "candidate_rows_latest.jsonl"))
    parser.add_argument("--issue-scores", default=str(STRATEGY_REVIEW_DIR / "issue_scores_latest.jsonl"))
    parser.add_argument("--selector-baseline-json", default=str(STRATEGY_REVIEW_DIR / "selector_baseline_v1.json"))
    args = parser.parse_args()

    strategy_payload = json.loads(Path(args.strategy_review_json).read_text(encoding="utf-8"))
    candidate_rows = load_jsonl(Path(args.candidate_rows))
    issue_scores = load_jsonl(Path(args.issue_scores))
    selector_baseline = json.loads(Path(args.selector_baseline_json).read_text(encoding="utf-8"))
    selector_baseline_rules = list(selector_baseline["selected_rules"])

    issue_rows, thresholds = build_issue_rows(
        candidate_rows=candidate_rows,
        issue_scores=issue_scores,
        selector_baseline_rules=selector_baseline_rules,
    )
    payload = build_report_payload(
        strategy_payload=strategy_payload,
        issue_rows=issue_rows,
        issue_scores=issue_scores,
        thresholds=thresholds,
    )

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = REPORT_DIR / f"clean_release_exact_ablation_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    json_path = run_dir / "clean_release_exact_ablation.json"
    md_path = run_dir / "clean_release_exact_ablation.md"
    rows_path = run_dir / "clean_release_issue_rows.jsonl"

    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    md = build_markdown(payload)
    md_path.write_text(md, encoding="utf-8")
    with rows_path.open("w", encoding="utf-8") as handle:
        for row in issue_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    (REPORT_DIR / "clean_release_exact_ablation_latest.json").write_text(
        json_path.read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    (REPORT_DIR / "clean_release_exact_ablation_latest.md").write_text(md, encoding="utf-8")
    (REPORT_DIR / "clean_release_issue_rows_latest.jsonl").write_text(
        rows_path.read_text(encoding="utf-8"),
        encoding="utf-8",
    )

    summary = {
        "run_dir": str(run_dir),
        "overall_vs_entity": payload["overall_vs_entity"],
        "validation_vs_entity": payload["validation_vs_entity"],
        "triggered_clean_release_vs_baseline_conflict": payload["triggered_clean_release_vs_baseline_conflict"],
        "diagnostic_26029": payload["diagnostic_26029"],
        "outputs": {
            "json": str(REPORT_DIR / "clean_release_exact_ablation_latest.json"),
            "md": str(REPORT_DIR / "clean_release_exact_ablation_latest.md"),
            "issue_rows": str(REPORT_DIR / "clean_release_issue_rows_latest.jsonl"),
        },
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
