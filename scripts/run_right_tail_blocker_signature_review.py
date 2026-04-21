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

from scripts.run_candidate_pool_topk_ceiling_review import (
    OUTPUT_DIR as TOPK_OUTPUT_DIR,
    top_flat_indices,
    variant_total_scores,
)
from scripts.run_right_tail_gap_diagnostics import (
    OUTPUT_DIR,
    build_runtime,
    choose_right_tail_rows,
    read_jsonl,
    score_components,
    write_jsonl,
)
from scripts.run_strategy_review import DEFAULT_BASE_REPORT, STRATEGY_VARIANTS
from scripts.run_window_combo_feature_top3_exact import PAIR_ARRAY


CATEGORICAL_FEATURES = [
    "front_tail_len",
    "combined_tail_group_count",
    "tail_bridge",
    "front_entity_run_len",
    "front_entity_group_count",
    "front_entity_pattern_id",
    "combined_entity_run_len",
    "combined_entity_group_count",
    "combined_entity_bridge",
    "combined_entity_has_run",
    "simple_front_run_len",
    "simple_front_group_count",
]

NUMERIC_FEATURES = [
    "front_raw_log",
    "pair_log_weighted",
    "tail_front_len_bonus",
    "tail_front_mask_bonus",
    "tail_combined_group_bonus",
    "tail_bridge_bonus",
    "entity_front_pattern_bonus",
    "entity_combined_len_bonus",
    "entity_bridge_bonus",
]


def round_float(value: Any, digits: int = 6) -> float | None:
    if value is None:
        return None
    value = float(value)
    if not np.isfinite(value):
        return None
    return round(value, digits)


def read_best_rank_rows(path: Path) -> dict[str, dict[str, Any]]:
    rows = read_jsonl(path)
    return {str(row["issue_id"]): row for row in rows}


def hit_pattern(front: list[int], back: list[int], truth_front: list[int], truth_back: list[int]) -> str:
    fh = len(set(front) & set(truth_front))
    bh = len(set(back) & set(truth_back))
    return f"{fh}+{bh}"


def component_delta(left: dict[str, Any], truth: dict[str, Any]) -> dict[str, float | None]:
    output: dict[str, float | None] = {}
    for key in NUMERIC_FEATURES:
        lv = left["components"].get(key)
        rv = truth["components"].get(key)
        if lv is None or rv is None:
            output[key] = None
        else:
            output[key] = round(float(lv) - float(rv), 6)
    return output


def dominant_reason(delta: dict[str, float | None]) -> str | None:
    positives = [(key, float(value)) for key, value in delta.items() if value is not None and float(value) > 0]
    if not positives:
        return None
    positives.sort(key=lambda item: item[1], reverse=True)
    return positives[0][0]


def structural_values(components: dict[str, Any]) -> dict[str, str]:
    structure = components["structure"]
    return {key: str(structure.get(key)) for key in CATEGORICAL_FEATURES}


def numeric_values(components: dict[str, Any]) -> dict[str, float | None]:
    return {key: components["components"].get(key) for key in NUMERIC_FEATURES}


def summarize_numeric_against_truth(blocker_values: dict[str, list[float]], truth_values: dict[str, float | None]) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for key, values in blocker_values.items():
        truth_value = truth_values.get(key)
        if truth_value is None or not values:
            continue
        arr = np.asarray(values, dtype=np.float64)
        truth = float(truth_value)
        output[key] = {
            "truth": round_float(truth),
            "blocker_avg": round_float(float(np.mean(arr))),
            "blocker_min": round_float(float(np.min(arr))),
            "blocker_max": round_float(float(np.max(arr))),
            "avg_minus_truth": round_float(float(np.mean(arr)) - truth),
            "all_blockers_above_truth": bool(np.all(arr > truth)),
            "all_blockers_below_truth": bool(np.all(arr < truth)),
        }
    return dict(sorted(output.items(), key=lambda item: abs(float(item[1]["avg_minus_truth"] or 0)), reverse=True))


def analyze_issue_line(
    *,
    selected: dict[str, Any],
    candidate_id: str,
    runtime: dict[str, Any],
    variant_by_id: dict[str, dict[str, Any]],
    topk: int,
    back_weight: float,
    line_role: str,
) -> dict[str, Any] | None:
    near_row = selected["near_row"]
    issue_id = str(selected["issue_id"])
    row_index = runtime["issue_index_by_id"][issue_id]
    variant = variant_by_id.get(candidate_id)
    if variant is None:
        return None
    truth_front = [int(value) for value in near_row["truth_front"]]
    truth_back = [int(value) for value in near_row["truth_back"]]
    truth_front_index = runtime["front_index_by_ticket"].get(tuple(truth_front))
    truth_pair_index = runtime["pair_index_by_ticket"].get(tuple(truth_back))
    if truth_front_index is None or truth_pair_index is None:
        return None

    scores = variant_total_scores(
        row_index=row_index,
        variant=variant,
        entity_cache=runtime["entity_cache"],
        entity_selector=runtime["entity_selector"],
        aux_cache=runtime["aux_cache"],
        front_masks=runtime["front_masks"],
        pair_masks=runtime["pair_masks"],
        tail_flags=runtime["tail_flags"],
        entity_flags=runtime["entity_flags"],
        back_weight=float(back_weight),
    )
    flat = scores.ravel()
    pair_count = scores.shape[1]
    truth_flat_index = int(truth_front_index) * pair_count + int(truth_pair_index)
    truth_score = float(flat[truth_flat_index])
    if not np.isfinite(truth_score):
        return None
    truth_rank = int(np.count_nonzero(flat > truth_score)) + 1
    blocker_indices = top_flat_indices(scores, min(int(topk), max(truth_rank - 1, 0)))
    blocker_indices = blocker_indices[flat[blocker_indices] > truth_score]

    truth_components = score_components(
        row_index=row_index,
        variant=variant,
        front_index=int(truth_front_index),
        pair_index=int(truth_pair_index),
        entity_cache=runtime["entity_cache"],
        entity_selector=runtime["entity_selector"],
        aux_cache=runtime["aux_cache"],
        front_masks=runtime["front_masks"],
        pair_masks=runtime["pair_masks"],
        tail_flags=runtime["tail_flags"],
        entity_flags=runtime["entity_flags"],
        back_weight=float(back_weight),
    )
    truth_struct = structural_values(truth_components)
    truth_numeric = numeric_values(truth_components)

    feature_counts: dict[str, Counter[str]] = {key: Counter() for key in CATEGORICAL_FEATURES}
    numeric_by_feature: dict[str, list[float]] = {key: [] for key in NUMERIC_FEATURES}
    hit_counter: Counter[str] = Counter()
    reason_counter: Counter[str] = Counter()
    diagnostic_counter: Counter[str] = Counter()
    sample_blockers: list[dict[str, Any]] = []

    for rank, flat_index in enumerate(blocker_indices.tolist(), start=1):
        front_index = int(flat_index // pair_count)
        pair_index = int(flat_index % pair_count)
        components = score_components(
            row_index=row_index,
            variant=variant,
            front_index=front_index,
            pair_index=pair_index,
            entity_cache=runtime["entity_cache"],
            entity_selector=runtime["entity_selector"],
            aux_cache=runtime["aux_cache"],
            front_masks=runtime["front_masks"],
            pair_masks=runtime["pair_masks"],
            tail_flags=runtime["tail_flags"],
            entity_flags=runtime["entity_flags"],
            back_weight=float(back_weight),
        )
        front = [int(value) for value in runtime["entity_selector"]["fronts"][front_index].tolist()]
        back = [int(value) for value in PAIR_ARRAY[pair_index].tolist()]
        hp = hit_pattern(front, back, truth_front, truth_back)
        hit_counter.update([hp])
        fh = int(hp.split("+")[0])
        bh = int(hp.split("+")[1])
        if fh <= 2:
            diagnostic_counter.update(["hindsight_front_far"])
        elif fh == 3:
            diagnostic_counter.update(["hindsight_front_3hit_blocker"])
        elif fh == 4:
            diagnostic_counter.update(["hindsight_front_4hit_blocker"])
        if bh == 0:
            diagnostic_counter.update(["hindsight_back_zero"])
        elif bh == 1:
            diagnostic_counter.update(["hindsight_back_one"])
        struct = structural_values(components)
        for key, value in struct.items():
            feature_counts[key].update([value])
        nums = numeric_values(components)
        for key, value in nums.items():
            if value is not None:
                numeric_by_feature[key].append(float(value))
        delta = component_delta(components, truth_components)
        reason = dominant_reason(delta)
        if reason:
            reason_counter.update([reason])
        if len(sample_blockers) < 30:
            sample_blockers.append(
                {
                    "issue_id": issue_id,
                    "line_role": line_role,
                    "candidate_id": candidate_id,
                    "rank": rank,
                    "front": front,
                    "back": back,
                    "score": round_float(flat[flat_index]),
                    "score_minus_truth": round_float(float(flat[flat_index]) - truth_score),
                    "hit_pattern_vs_truth": hp,
                    "dominant_reason": reason,
                    "top_delta": dict(sorted(delta.items(), key=lambda item: float(item[1] or 0), reverse=True)[:3]),
                    "structure": struct,
                }
            )

    absent_features: list[dict[str, Any]] = []
    dominant_features: list[dict[str, Any]] = []
    for key in CATEGORICAL_FEATURES:
        counts = feature_counts[key]
        truth_value = truth_struct[key]
        if counts and truth_value not in counts:
            absent_features.append(
                {
                    "feature": key,
                    "truth_value": truth_value,
                    "blocker_top_values": dict(counts.most_common(5)),
                }
            )
        if counts:
            top_value, top_count = counts.most_common(1)[0]
            dominant_features.append(
                {
                    "feature": key,
                    "top_value": top_value,
                    "top_share": round(float(top_count) / float(sum(counts.values())), 6),
                    "truth_value": truth_value,
                }
            )
    dominant_features.sort(key=lambda item: item["top_share"], reverse=True)

    numeric_summary = summarize_numeric_against_truth(numeric_by_feature, truth_numeric)
    absolute_numeric = {
        key: value
        for key, value in numeric_summary.items()
        if value["all_blockers_above_truth"] or value["all_blockers_below_truth"]
    }

    return {
        "issue_id": issue_id,
        "draw_date": selected["draw_date"],
        "line_role": line_role,
        "candidate_id": candidate_id,
        "truth_front": truth_front,
        "truth_back": truth_back,
        "truth_score": round_float(truth_score),
        "truth_rank": truth_rank,
        "truth_rank_percentile": round_float(truth_rank / float(np.isfinite(flat).sum()), 9),
        "blocker_topk_requested": int(topk),
        "blocker_count_analyzed": int(len(blocker_indices)),
        "hit_pattern_counts": dict(hit_counter.most_common()),
        "diagnostic_counts": dict(diagnostic_counter.most_common()),
        "score_reason_counts": dict(reason_counter.most_common()),
        "truth_structural_values": truth_struct,
        "truth_numeric_values": {key: round_float(value) for key, value in truth_numeric.items()},
        "truth_value_absent_from_blocker_features": absent_features,
        "dominant_blocker_structural_features": dominant_features[:10],
        "numeric_contrast": numeric_summary,
        "absolute_numeric_contrast": absolute_numeric,
        "sample_blockers": sample_blockers,
    }


def build_payload(args: argparse.Namespace) -> dict[str, Any]:
    runtime = build_runtime(args)
    issue_rows = read_jsonl(Path(args.issue_rows))
    best_rank_by_issue = read_best_rank_rows(Path(args.best_rank_rows))
    issue_filter = None
    if args.issues:
        issue_filter = {item.strip() for item in str(args.issues).split(",") if item.strip()}
    selected_rows = choose_right_tail_rows(issue_rows, issue_filter)
    variant_by_id = {str(item["candidate_id"]): item for item in STRATEGY_VARIANTS}

    line_roles = [item.strip() for item in str(args.line_roles).split(",") if item.strip()]
    reviews: list[dict[str, Any]] = []
    samples: list[dict[str, Any]] = []
    reason_counter: Counter[str] = Counter()
    absent_counter: Counter[str] = Counter()
    absolute_numeric_counter: Counter[str] = Counter()
    hit_counter: Counter[str] = Counter()

    for selected in selected_rows:
        candidate_ids: list[tuple[str, str]] = []
        if "near" in line_roles:
            candidate_ids.append(("near", str(selected["near_row"]["candidate_id"])))
        if "best_truth" in line_roles:
            best = best_rank_by_issue.get(str(selected["issue_id"]))
            if best and best.get("best_candidate_id"):
                candidate_ids.append(("best_truth", str(best["best_candidate_id"])))
        seen: set[tuple[str, str]] = set()
        for role, candidate_id in candidate_ids:
            key = (role, candidate_id)
            if key in seen:
                continue
            seen.add(key)
            review = analyze_issue_line(
                selected=selected,
                candidate_id=candidate_id,
                runtime=runtime,
                variant_by_id=variant_by_id,
                topk=int(args.topk),
                back_weight=float(args.back_weight),
                line_role=role,
            )
            if review is None:
                continue
            reviews.append(review)
            reason_counter.update(review["score_reason_counts"])
            hit_counter.update(review["hit_pattern_counts"])
            for item in review["truth_value_absent_from_blocker_features"]:
                absent_counter.update([str(item["feature"])])
            for key in review["absolute_numeric_contrast"]:
                absolute_numeric_counter.update([key])
            samples.extend(review["sample_blockers"])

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
        "selection_rule": "for each current right-tail sample, compare the exact truth ticket against top-scoring full-space blockers in the selected strategy line(s)",
        "topk": int(args.topk),
        "line_roles": line_roles,
        "review_count": len(reviews),
        "aggregate_hit_pattern_counts": dict(hit_counter.most_common()),
        "aggregate_score_reason_counts": dict(reason_counter.most_common()),
        "truth_absent_feature_counts": dict(absent_counter.most_common()),
        "absolute_numeric_contrast_counts": dict(absolute_numeric_counter.most_common()),
        "reviews": reviews,
        "sample_blockers": samples,
    }


def markdown_report(payload: dict[str, Any]) -> str:
    lines = [
        "# Right-Tail Blocker Signature Review",
        "",
        f"- created_at: {payload['created_at']}",
        f"- period: {payload['period']['phase']} {payload['period']['start']} ~ {payload['period']['end']}",
        f"- topk: {payload['topk']}",
        f"- line_roles: {payload['line_roles']}",
        f"- review_count: {payload['review_count']}",
        f"- selection_rule: {payload['selection_rule']}",
        "",
        "## Aggregate",
        "",
        f"- aggregate_hit_pattern_counts: {payload['aggregate_hit_pattern_counts']}",
        f"- aggregate_score_reason_counts: {payload['aggregate_score_reason_counts']}",
        f"- truth_absent_feature_counts: {payload['truth_absent_feature_counts']}",
        f"- absolute_numeric_contrast_counts: {payload['absolute_numeric_contrast_counts']}",
        "",
        "## Issue Lines",
        "",
        "| issue | role | line | truth_rank | blockers | hit_patterns | score_reasons | absent_truth_features | absolute_numeric |",
        "|---|---|---|---:|---:|---|---|---|---|",
    ]
    for row in payload["reviews"]:
        hit_patterns = ", ".join(f"{key}:{value}" for key, value in list(row["hit_pattern_counts"].items())[:4])
        reasons = ", ".join(f"{key}:{value}" for key, value in list(row["score_reason_counts"].items())[:4])
        absent = ", ".join(item["feature"] for item in row["truth_value_absent_from_blocker_features"][:5])
        absolute = ", ".join(row["absolute_numeric_contrast"].keys())
        lines.append(
            f"| {row['issue_id']} | {row['line_role']} | {row['candidate_id']} | {row['truth_rank']} | "
            f"{row['blocker_count_analyzed']} | {hit_patterns} | {reasons} | {absent} | {absolute} |"
        )
    lines.extend(
        [
            "",
            "## Reading",
            "",
            "- score_reasons are the score components most often making top blockers beat the exact right-tail ticket.",
            "- absent_truth_features are structural values present in the truth ticket but absent from the analyzed top blockers for that issue/line.",
            "- absolute_numeric means all analyzed top blockers are strictly above or below the truth ticket on that numeric component.",
            "- Absence inside topK is a diagnostic clue, not a safe hard-kill rule until tested against older right-tail samples.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare exact right-tail tickets with full-space top blockers.")
    parser.add_argument("--source-file", default=None)
    parser.add_argument("--base-report", default=str(DEFAULT_BASE_REPORT))
    parser.add_argument("--phase", default="validation")
    parser.add_argument("--start", default="2026-01-01")
    parser.add_argument("--end", default="2026-12-31")
    parser.add_argument("--back-weight", type=float, default=3.0)
    parser.add_argument("--topk", type=int, default=5000)
    parser.add_argument("--line-roles", default="near,best_truth")
    parser.add_argument("--issues", default="")
    parser.add_argument("--issue-rows", default=str(TOPK_OUTPUT_DIR / "candidate_pool_topk_issue_rows_latest.jsonl"))
    parser.add_argument("--best-rank-rows", default=str(TOPK_OUTPUT_DIR / "candidate_pool_truth_best_rank_rows_latest.jsonl"))
    args = parser.parse_args()

    payload = build_payload(args)
    run_dir = OUTPUT_DIR / ("right_tail_blocker_signature_review_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
    run_dir.mkdir(parents=True, exist_ok=True)
    json_path = run_dir / "right_tail_blocker_signature_review.json"
    md_path = run_dir / "right_tail_blocker_signature_review.md"
    review_rows_path = run_dir / "right_tail_blocker_signature_issue_rows.jsonl"
    sample_rows_path = run_dir / "right_tail_blocker_signature_sample_rows.jsonl"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(markdown_report(payload), encoding="utf-8")
    write_jsonl(review_rows_path, payload["reviews"])
    write_jsonl(sample_rows_path, payload["sample_blockers"])

    latest_json = OUTPUT_DIR / "right_tail_blocker_signature_review_latest.json"
    latest_md = OUTPUT_DIR / "right_tail_blocker_signature_review_latest.md"
    latest_review_rows = OUTPUT_DIR / "right_tail_blocker_signature_issue_rows_latest.jsonl"
    latest_sample_rows = OUTPUT_DIR / "right_tail_blocker_signature_sample_rows_latest.jsonl"
    latest_json.write_text(json_path.read_text(encoding="utf-8"), encoding="utf-8")
    latest_md.write_text(md_path.read_text(encoding="utf-8"), encoding="utf-8")
    latest_review_rows.write_text(review_rows_path.read_text(encoding="utf-8"), encoding="utf-8")
    latest_sample_rows.write_text(sample_rows_path.read_text(encoding="utf-8"), encoding="utf-8")

    print(
        json.dumps(
            {
                "latest_json": str(latest_json),
                "latest_md": str(latest_md),
                "latest_review_rows": str(latest_review_rows),
                "latest_sample_rows": str(latest_sample_rows),
                "review_count": payload["review_count"],
                "aggregate_score_reason_counts": payload["aggregate_score_reason_counts"],
                "truth_absent_feature_counts": payload["truth_absent_feature_counts"],
                "absolute_numeric_contrast_counts": payload["absolute_numeric_contrast_counts"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
