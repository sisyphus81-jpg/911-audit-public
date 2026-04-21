from __future__ import annotations

import json
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
REPORT_ROOT = ROOT / "data" / "reports"
OUTPUT_DIR = REPORT_ROOT / "right_tail_cause_review"
STRATEGY_ROWS = REPORT_ROOT / "strategy_review" / "candidate_rows_latest.jsonl"
TOPK_BEST_RANK_ROWS = (
    REPORT_ROOT
    / "candidate_pool_topk_ceiling"
    / "candidate_pool_truth_best_rank_rows_latest.jsonl"
)

RIGHT_TAIL_PATTERNS = {(5, 2), (5, 1), (5, 0), (4, 2), (4, 1), (4, 0), (3, 2)}
PATTERN_ORDER = {"5+2": 0, "5+1": 1, "5+0": 2, "4+2": 3, "4+1": 4, "4+0": 5, "3+2": 6}


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def ticket_front(row: dict[str, Any]) -> list[int]:
    return list(row.get("ticket_front") or row.get("front") or row.get("front_numbers") or [])


def ticket_back(row: dict[str, Any]) -> list[int]:
    return list(row.get("ticket_back") or row.get("back") or row.get("back_numbers") or [])


def truth_front(row: dict[str, Any]) -> list[int]:
    return list(row.get("truth_front") or [])


def truth_back(row: dict[str, Any]) -> list[int]:
    return list(row.get("truth_back") or [])


def hit_pattern(row: dict[str, Any]) -> str:
    return f"{int(row.get('front_hits', 0))}+{int(row.get('back_hits', 0))}"


def tail_digits(numbers: list[int] | tuple[int, ...]) -> list[int]:
    return sorted({int(number) % 10 for number in numbers})


def longest_run(values: list[int] | tuple[int, ...]) -> int:
    vals = sorted({int(value) for value in values})
    if not vals:
        return 0
    best = 1
    current = 1
    for left, right in zip(vals, vals[1:]):
        if right == left + 1:
            current += 1
            best = max(best, current)
        else:
            current = 1
    return best


def group_count(values: list[int] | tuple[int, ...]) -> int:
    vals = sorted({int(value) for value in values})
    if not vals:
        return 0
    groups = 1
    for left, right in zip(vals, vals[1:]):
        if right != left + 1:
            groups += 1
    return groups


def bridge_count(front: list[int], back: list[int], *, tail: bool) -> int:
    if tail:
        front_values = {int(value) % 10 for value in front}
        back_values = {int(value) % 10 for value in back}
    else:
        front_values = {int(value) for value in front}
        back_values = {int(value) for value in back}
    return sum(1 for value in front_values if value - 1 in back_values or value + 1 in back_values)


def structural_summary(front: list[int], back: list[int]) -> dict[str, Any]:
    combined = list(front) + list(back)
    combined_tail_digits = tail_digits(combined)
    return {
        "front_tail_digits": tail_digits(front),
        "front_tail_run": longest_run(tail_digits(front)),
        "combined_tail_digits": combined_tail_digits,
        "combined_tail_run": longest_run(combined_tail_digits),
        "combined_tail_group_count": group_count(combined_tail_digits),
        "cross_tail_bridge_count": bridge_count(front, back, tail=True),
        "front_entity_run": longest_run(front),
        "front_entity_group_count": group_count(front),
        "combined_entity_run": longest_run(combined),
        "combined_entity_group_count": group_count(combined),
        "cross_entity_bridge_count": bridge_count(front, back, tail=False),
    }


def row_rank_key(row: dict[str, Any]) -> tuple[int, float, float]:
    return (
        PATTERN_ORDER.get(hit_pattern(row), 99),
        -float(row.get("ticket_profit") or row.get("profit") or -2.0),
        -float(row.get("priority_score") or 0.0),
    )


def external_rank_key(row: dict[str, Any]) -> tuple[int, float]:
    return (
        PATTERN_ORDER.get(str(row.get("pattern")), 99),
        -float(row.get("ticket_profit") or -2.0),
    )


def fmt_ticket(front: list[int], back: list[int]) -> str:
    if not front or not back:
        return ""
    return f"{' '.join(f'{int(n):02d}' for n in front)} + {' '.join(f'{int(n):02d}' for n in back)}"


def collect_external_right_tail() -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for path in REPORT_ROOT.rglob("*.jsonl"):
        if path == STRATEGY_ROWS:
            continue
        try:
            with path.open("r", encoding="utf-8") as handle:
                for line_no, line in enumerate(handle, start=1):
                    if "front_hits" not in line or "back_hits" not in line:
                        continue
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if "front_hits" not in row or "back_hits" not in row:
                        continue
                    front_hits = int(row["front_hits"])
                    back_hits = int(row["back_hits"])
                    if (front_hits, back_hits) not in RIGHT_TAIL_PATTERNS:
                        continue
                    output.append(
                        {
                            "path": str(path),
                            "line_no": line_no,
                            "issue_id": str(row.get("issue_id", "")),
                            "draw_date": str(row.get("draw_date", "")),
                            "pattern": f"{front_hits}+{back_hits}",
                            "ticket_front": ticket_front(row),
                            "ticket_back": ticket_back(row),
                            "truth_front": truth_front(row),
                            "truth_back": truth_back(row),
                            "ticket_profit": row.get("ticket_profit") or row.get("profit"),
                            "source_dir": path.parent.name,
                            "source_file": path.name,
                        }
                    )
        except OSError:
            continue
    return output


def cause_labels(case: dict[str, Any]) -> list[str]:
    labels: list[str] = []
    truth_structure = dict(case["truth_structure"])
    if int(truth_structure.get("front_entity_run", 0)) >= 2:
        labels.append("front_entity_run_present")
    if int(truth_structure.get("front_tail_run", 0)) >= 2:
        labels.append("front_tail_run_present")
    if truth_structure.get("combined_tail_group_count") in (2, 3, 4):
        labels.append("main_tail_group_state")
    if int(truth_structure.get("cross_tail_bridge_count", 0)) > 0:
        labels.append("cross_tail_bridge_present")
    if int(truth_structure.get("cross_entity_bridge_count", 0)) > 0:
        labels.append("cross_entity_bridge_present")

    best = case.get("best_strategy_hit")
    if best:
        candidate_id = str(best.get("candidate_id"))
        front_hits, back_hits = [int(part) for part in str(best.get("pattern", "0+0")).split("+")]
        if candidate_id in {"tail_structure_first", "entity_structure_first", "back_singleton_adjusted"}:
            labels.append("tail_entity_family_captured_front")
        if candidate_id == "clean_release_adjusted":
            labels.append("clean_release_captured_back_or_front")
        if back_hits == 2:
            labels.append("back_pair_captured")
        if front_hits >= 5:
            labels.append("front_exact_captured")
        elif front_hits >= 4:
            labels.append("front_near_exact_captured")

    external = case.get("best_external_hit")
    if external and PATTERN_ORDER.get(str(external.get("pattern")), 99) < PATTERN_ORDER.get(
        str((best or {}).get("pattern", "9+9")),
        99,
    ):
        labels.append("external_ablation_stronger_than_current_strategy")
    return sorted(set(labels))


def build_payload() -> dict[str, Any]:
    strategy_rows = load_jsonl(STRATEGY_ROWS)
    rank_rows = {str(row["issue_id"]): row for row in load_jsonl(TOPK_BEST_RANK_ROWS)}
    rows_by_issue: dict[str, list[dict[str, Any]]] = defaultdict(list)
    right_tail_strategy: list[dict[str, Any]] = []
    strict_first_prize_rows: list[dict[str, Any]] = []
    for row in strategy_rows:
        rows_by_issue[str(row["issue_id"])].append(row)
        front_hits = int(row.get("front_hits", 0))
        back_hits = int(row.get("back_hits", 0))
        if (front_hits, back_hits) == (5, 2):
            strict_first_prize_rows.append(row)
        if (front_hits, back_hits) in RIGHT_TAIL_PATTERNS:
            right_tail_strategy.append(row)

    external = collect_external_right_tail()
    external_by_issue_pattern: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in external:
        external_by_issue_pattern[(str(row["issue_id"]), str(row["pattern"]))].append(row)

    strategy_issue_patterns = Counter((str(row["issue_id"]), hit_pattern(row)) for row in right_tail_strategy)
    issue_ids = sorted({issue for issue, _ in strategy_issue_patterns} | {key[0] for key in external_by_issue_pattern})
    cases: list[dict[str, Any]] = []

    for issue_id in issue_ids:
        strategy_issue_rows = rows_by_issue.get(issue_id, [])
        strategy_right_tail_rows = [
            row
            for row in strategy_issue_rows
            if (int(row.get("front_hits", 0)), int(row.get("back_hits", 0))) in RIGHT_TAIL_PATTERNS
        ]
        best_strategy = sorted(strategy_right_tail_rows, key=row_rank_key)[0] if strategy_right_tail_rows else None

        external_reps: list[dict[str, Any]] = []
        for (external_issue, _pattern), rows in external_by_issue_pattern.items():
            if external_issue != issue_id:
                continue
            external_reps.append(sorted(rows, key=external_rank_key)[0])
        best_external = sorted(external_reps, key=external_rank_key)[0] if external_reps else None
        base = best_strategy or best_external
        if not base:
            continue

        base_truth_front = truth_front(base)
        base_truth_back = truth_back(base)
        strategy_hit_payloads = []
        for row in sorted(strategy_right_tail_rows, key=row_rank_key):
            back_singleton = row.get("back_singleton_score_summary") or {}
            strategy_hit_payloads.append(
                {
                    "candidate_id": row.get("candidate_id"),
                    "pattern": hit_pattern(row),
                    "ticket_front": ticket_front(row),
                    "ticket_back": ticket_back(row),
                    "ticket_profit": row.get("ticket_profit"),
                    "selection_score_log": row.get("selection_score_log"),
                    "component_flags": row.get("component_flags"),
                    "front_repeat_count": row.get("front_repeat_count"),
                    "front_clean_release_count": row.get("front_clean_release_count"),
                    "back_singleton_mean": back_singleton.get("mean"),
                    "tail_structure_state": row.get("tail_structure_state"),
                    "entity_structure_state": row.get("entity_structure_state"),
                }
            )

        case = {
            "issue_id": issue_id,
            "draw_date": base.get("draw_date"),
            "truth_front": base_truth_front,
            "truth_back": base_truth_back,
            "truth_structure": structural_summary(base_truth_front, base_truth_back)
            if base_truth_front and base_truth_back
            else {},
            "best_strategy_hit": strategy_hit_payloads[0] if strategy_hit_payloads else None,
            "strategy_right_tail_hits": strategy_hit_payloads,
            "strategy_all_candidates": [
                {
                    "candidate_id": row.get("candidate_id"),
                    "pattern": hit_pattern(row),
                    "ticket_front": ticket_front(row),
                    "ticket_back": ticket_back(row),
                    "ticket_profit": row.get("ticket_profit"),
                }
                for row in strategy_issue_rows
            ],
            "best_external_hit": best_external,
            "external_hit_count": sum(
                len(rows) for key, rows in external_by_issue_pattern.items() if key[0] == issue_id
            ),
            "topk_truth_rank": rank_rows.get(issue_id),
        }
        case["cause_labels"] = cause_labels(case)
        cases.append(case)

    return {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "strict_first_prize_5plus2_count_in_strategy_review": len(strict_first_prize_rows),
        "right_tail_case_count": len(cases),
        "right_tail_issue_ids": [case["issue_id"] for case in cases],
        "strategy_right_tail_pattern_counts": dict(Counter(hit_pattern(row) for row in right_tail_strategy)),
        "strategy_right_tail_issue_pattern_counts": {
            f"{key[0]}::{key[1]}": value for key, value in strategy_issue_patterns.items()
        },
        "external_right_tail_pattern_counts": dict(Counter(str(row["pattern"]) for row in external)),
        "cause_label_counts": dict(Counter(label for case in cases for label in case["cause_labels"])),
        "cases": cases,
    }


def markdown(payload: dict[str, Any]) -> str:
    lines = [
        "# Right Tail Cause Review",
        "",
        f"- strict_5plus2_first_prize_count: {payload['strict_first_prize_5plus2_count_in_strategy_review']}",
        f"- right_tail_case_count: {payload['right_tail_case_count']}",
        f"- right_tail_issue_ids: {', '.join(payload['right_tail_issue_ids'])}",
        f"- strategy_right_tail_pattern_counts: {payload['strategy_right_tail_pattern_counts']}",
        f"- cause_label_counts: {payload['cause_label_counts']}",
        "",
        "## Case Summary",
        "",
        "| issue | truth | best strategy hit | best external hit | cause labels | truth rank |",
        "|---|---|---|---|---|---:|",
    ]
    for case in payload["cases"]:
        best = case.get("best_strategy_hit") or {}
        external = case.get("best_external_hit") or {}
        rank = (case.get("topk_truth_rank") or {}).get("best_truth_rank")
        lines.append(
            f"| {case['issue_id']} | {fmt_ticket(case['truth_front'], case['truth_back'])} | "
            f"{best.get('candidate_id', '') or ''} {best.get('pattern', '') or ''} "
            f"{fmt_ticket(best.get('ticket_front') or [], best.get('ticket_back') or [])} | "
            f"{external.get('source_dir', '') or ''} {external.get('pattern', '') or ''} "
            f"{fmt_ticket(external.get('ticket_front') or [], external.get('ticket_back') or [])} | "
            f"{', '.join(case['cause_labels'])} | {rank if rank is not None else ''} |"
        )
    lines.extend(["", "## Key Cases"])
    for case in payload["cases"]:
        lines.extend(
            [
                "",
                f"### {case['issue_id']} {case['draw_date']}",
                f"- truth: {fmt_ticket(case['truth_front'], case['truth_back'])}",
                f"- truth_structure: {case['truth_structure']}",
                f"- cause_labels: {', '.join(case['cause_labels'])}",
            ]
        )
        truth_rank = case.get("topk_truth_rank")
        if truth_rank:
            lines.append(
                "- true_5plus2_rank_best_line: "
                f"{truth_rank.get('best_candidate_id')} rank={truth_rank.get('best_truth_rank')} "
                f"percentile={truth_rank.get('best_truth_rank_percentile')}"
            )
        if case["strategy_right_tail_hits"]:
            lines.append("- strategy_right_tail_hits:")
            for hit in case["strategy_right_tail_hits"][:8]:
                lines.append(
                    f"  - {hit.get('candidate_id')} {hit.get('pattern')} "
                    f"{fmt_ticket(hit.get('ticket_front') or [], hit.get('ticket_back') or [])} "
                    f"profit={hit.get('ticket_profit')} score={hit.get('selection_score_log')} "
                    f"repeat={hit.get('front_repeat_count')} clean={hit.get('front_clean_release_count')} "
                    f"back_singleton={hit.get('back_singleton_mean')}"
                )
        external = case.get("best_external_hit")
        if external:
            lines.append(
                "- best_external_hit: "
                f"{external.get('source_dir')} {external.get('source_file')} {external.get('pattern')} "
                f"{fmt_ticket(external.get('ticket_front') or [], external.get('ticket_back') or [])} "
                f"profit={external.get('ticket_profit')}"
            )
    lines.extend(
        [
            "",
            "## Reading",
            "",
            "- No strict 5+2 first-prize hit exists in the current strategy review rows.",
            "- Right-tail hits are mostly partial captures: exact/near-exact front or exact back pair, rarely both.",
            "- 24127 is the strongest current-strategy case: tail/entity/back-singleton lines captured the exact front, but missed the back zone.",
            "- 25115 is important because 4+2 came from window_combo_exhaustive, not the current 7 top1 strategy rows.",
            "- This means several right-tail opportunities live outside the current default candidate layer.",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    payload = build_payload()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    json_path = OUTPUT_DIR / "right_tail_cause_review_latest.json"
    md_path = OUTPUT_DIR / "right_tail_cause_review_latest.md"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(markdown(payload), encoding="utf-8")
    print(
        json.dumps(
            {
                "json": str(json_path),
                "md": str(md_path),
                "right_tail_case_count": payload["right_tail_case_count"],
                "right_tail_issue_ids": payload["right_tail_issue_ids"],
                "cause_label_counts": payload["cause_label_counts"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
