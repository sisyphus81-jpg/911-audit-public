from __future__ import annotations

import json
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
REPORT_ROOT = ROOT / "data" / "reports"
OUTPUT_DIR = REPORT_ROOT / "right_tail_samples"

RIGHT_TAIL_PATTERNS: set[tuple[int, int]] = {
    (5, 2),
    (5, 1),
    (5, 0),
    (4, 2),
    (4, 1),
    (4, 0),
    (3, 2),
}
HIGH_GRADE_PATTERNS: set[tuple[int, int]] = {
    (5, 2),
    (5, 1),
    (5, 0),
    (4, 2),
    (4, 1),
}
PATTERN_ORDER = {
    "5+2": 0,
    "5+1": 1,
    "5+0": 2,
    "4+2": 3,
    "4+1": 4,
    "4+0": 5,
    "3+2": 6,
}
SKIP_DIR_NAMES = {
    "old_project_first_prize_cause",
    "right_tail_cause_review",
    "right_tail_samples",
}


def load_json_line(line: str) -> dict[str, Any] | None:
    if "front_hits" not in line or "back_hits" not in line:
        return None
    try:
        row = json.loads(line)
    except json.JSONDecodeError:
        return None
    if "front_hits" not in row or "back_hits" not in row:
        return None
    return row


def as_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def as_float(value: Any, default: float = -2.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def as_numbers(value: Any) -> list[int]:
    if not isinstance(value, (list, tuple)):
        return []
    output: list[int] = []
    for item in value:
        try:
            output.append(int(item))
        except (TypeError, ValueError):
            continue
    return output


def first_numbers(row: dict[str, Any], keys: tuple[str, ...]) -> list[int]:
    for key in keys:
        numbers = as_numbers(row.get(key))
        if numbers:
            return numbers
    return []


def ticket_front(row: dict[str, Any]) -> list[int]:
    return first_numbers(row, ("ticket_front", "front", "front_numbers"))


def ticket_back(row: dict[str, Any]) -> list[int]:
    return first_numbers(row, ("ticket_back", "back", "back_numbers"))


def truth_front(row: dict[str, Any]) -> list[int]:
    return first_numbers(row, ("truth_front", "actual_front", "draw_front", "winning_front"))


def truth_back(row: dict[str, Any]) -> list[int]:
    return first_numbers(row, ("truth_back", "actual_back", "draw_back", "winning_back"))


def fmt_ticket(front: list[int], back: list[int]) -> str:
    if not front and not back:
        return ""
    return f"{' '.join(f'{number:02d}' for number in front)} + {' '.join(f'{number:02d}' for number in back)}"


def source_family(path: Path) -> str:
    relative = path.relative_to(REPORT_ROOT)
    return str(relative.parts[0]) if relative.parts else path.parent.name


def source_scope(path: Path) -> str:
    relative = path.relative_to(REPORT_ROOT)
    if not relative.parts:
        return path.name
    if len(relative.parts) == 1:
        return relative.parts[0]
    if len(relative.parts) == 2 and relative.parts[1].endswith((".json", ".jsonl")):
        return relative.parts[0]
    return "/".join(relative.parts[:2])


def should_skip(path: Path) -> bool:
    lowered_parts = {part.lower() for part in path.parts}
    return bool(lowered_parts & SKIP_DIR_NAMES)


def row_strategy_id(row: dict[str, Any]) -> str:
    for key in ("candidate_id", "combo_id", "feature_id", "track_id", "strategy_id", "model_name", "name"):
        value = row.get(key)
        if value not in (None, ""):
            return str(value)
    return ""


def normalize_hit(path: Path, line_no: int, row: dict[str, Any]) -> dict[str, Any] | None:
    front_hits = as_int(row.get("front_hits"))
    back_hits = as_int(row.get("back_hits"))
    if (front_hits, back_hits) not in RIGHT_TAIL_PATTERNS:
        return None

    front = ticket_front(row)
    back = ticket_back(row)
    truth_f = truth_front(row)
    truth_b = truth_back(row)
    pattern = f"{front_hits}+{back_hits}"
    rel_path = str(path.relative_to(ROOT))
    issue_id = str(row.get("issue_id") or row.get("issue") or "")
    if not issue_id:
        return None
    return {
        "issue_id": issue_id,
        "draw_date": str(row.get("draw_date") or row.get("date") or ""),
        "pattern": pattern,
        "front_hits": front_hits,
        "back_hits": back_hits,
        "is_high_grade": (front_hits, back_hits) in HIGH_GRADE_PATTERNS,
        "ticket_front": front,
        "ticket_back": back,
        "truth_front": truth_f,
        "truth_back": truth_b,
        "ticket_profit": row.get("ticket_profit", row.get("profit")),
        "ticket_revenue": row.get("ticket_revenue", row.get("revenue")),
        "priority_score": row.get("priority_score"),
        "strategy_id": row_strategy_id(row),
        "candidate_label": row.get("candidate_label") or row.get("label") or "",
        "source_family": source_family(path),
        "source_scope": source_scope(path),
        "source_file": path.name,
        "source_path": rel_path,
        "line_no": int(line_no),
    }


def rank_key(row: dict[str, Any]) -> tuple[int, float, float, str]:
    return (
        PATTERN_ORDER.get(str(row["pattern"]), 99),
        -as_float(row.get("ticket_profit")),
        -as_float(row.get("priority_score"), 0.0),
        str(row.get("source_path", "")),
    )


def dedupe_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        row["issue_id"],
        row["pattern"],
        tuple(row["ticket_front"]),
        tuple(row["ticket_back"]),
        tuple(row["truth_front"]),
        tuple(row["truth_back"]),
        row["strategy_id"],
        row["source_family"],
    )


def collect_hits() -> list[dict[str, Any]]:
    deduped: dict[tuple[Any, ...], dict[str, Any]] = {}
    for path in REPORT_ROOT.rglob("*.jsonl"):
        if should_skip(path):
            continue
        try:
            with path.open("r", encoding="utf-8") as handle:
                for line_no, line in enumerate(handle, start=1):
                    row = load_json_line(line)
                    if row is None:
                        continue
                    hit = normalize_hit(path, line_no, row)
                    if hit is None:
                        continue
                    key = dedupe_key(hit)
                    existing = deduped.get(key)
                    if existing is None or len(str(hit["source_path"])) < len(str(existing["source_path"])):
                        deduped[key] = hit
        except OSError:
            continue
    for path in REPORT_ROOT.rglob("*.json"):
        if should_skip(path):
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, UnicodeDecodeError):
            continue
        for index, row in enumerate(iter_dicts(payload), start=1):
            if "front_hits" not in row or "back_hits" not in row:
                continue
            hit = normalize_hit(path, index, row)
            if hit is None:
                continue
            key = dedupe_key(hit)
            existing = deduped.get(key)
            if existing is None or len(str(hit["source_path"])) < len(str(existing["source_path"])):
                deduped[key] = hit
    return sorted(deduped.values(), key=lambda row: (str(row["issue_id"]), rank_key(row)))


def iter_dicts(value: Any):
    if isinstance(value, dict):
        yield value
        for child in value.values():
            yield from iter_dicts(child)
    elif isinstance(value, list):
        for child in value:
            yield from iter_dicts(child)


def build_cases(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["issue_id"])].append(row)

    cases: list[dict[str, Any]] = []
    for issue_id, issue_rows in sorted(grouped.items()):
        sorted_rows = sorted(issue_rows, key=rank_key)
        best = sorted_rows[0]
        source_counter = Counter(str(row["source_family"]) for row in sorted_rows)
        pattern_counter = Counter(str(row["pattern"]) for row in sorted_rows)
        strategies = sorted({str(row["strategy_id"]) for row in sorted_rows if str(row["strategy_id"])})
        scopes = sorted({str(row["source_scope"]) for row in sorted_rows})
        cases.append(
            {
                "issue_id": issue_id,
                "draw_date": best["draw_date"],
                "truth_front": best["truth_front"],
                "truth_back": best["truth_back"],
                "best_pattern": best["pattern"],
                "best_hit": best,
                "hit_row_count": len(sorted_rows),
                "high_grade_row_count": sum(1 for row in sorted_rows if bool(row["is_high_grade"])),
                "pattern_counts": dict(pattern_counter),
                "source_family_counts": dict(source_counter),
                "source_scopes": scopes,
                "strategy_ids": strategies,
                "hits": sorted_rows,
            }
        )
    return cases


def build_payload() -> dict[str, Any]:
    rows = collect_hits()
    cases = build_cases(rows)
    return {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "scope": {
            "project_root": str(ROOT),
            "source_globs": [str(REPORT_ROOT / "**" / "*.jsonl"), str(REPORT_ROOT / "**" / "*.json")],
            "excluded_dirs": sorted(SKIP_DIR_NAMES),
            "note": (
                "This extracts right-tail rows from existing 911 report artifacts only. "
                "It is not a fresh all-space recomputation."
            ),
        },
        "pattern_definition": {
            "right_tail_patterns": [f"{front}+{back}" for front, back in sorted(RIGHT_TAIL_PATTERNS, key=lambda item: PATTERN_ORDER[f"{item[0]}+{item[1]}"])],
            "high_grade_patterns": [f"{front}+{back}" for front, back in sorted(HIGH_GRADE_PATTERNS, key=lambda item: PATTERN_ORDER[f"{item[0]}+{item[1]}"])],
        },
        "summary": {
            "right_tail_issue_count": len(cases),
            "right_tail_row_count": len(rows),
            "high_grade_issue_count": sum(1 for case in cases if PATTERN_ORDER.get(case["best_pattern"], 99) <= PATTERN_ORDER["4+1"]),
            "strict_5plus2_issue_count": sum(1 for case in cases if case["best_pattern"] == "5+2"),
            "pattern_issue_counts": dict(Counter(case["best_pattern"] for case in cases)),
            "pattern_row_counts": dict(Counter(row["pattern"] for row in rows)),
            "source_family_issue_counts": dict(
                Counter(family for case in cases for family in case["source_family_counts"])
            ),
            "source_family_row_counts": dict(Counter(row["source_family"] for row in rows)),
        },
        "cases": cases,
    }


def markdown(payload: dict[str, Any]) -> str:
    summary = payload["summary"]
    lines = [
        "# 911 Right-Tail Samples",
        "",
        f"- created_at: {payload['created_at']}",
        "- scope: existing 911 report artifacts only; old-project samples excluded.",
        f"- right_tail_issue_count: {summary['right_tail_issue_count']}",
        f"- right_tail_row_count: {summary['right_tail_row_count']}",
        f"- high_grade_issue_count: {summary['high_grade_issue_count']}",
        f"- strict_5plus2_issue_count: {summary['strict_5plus2_issue_count']}",
        f"- pattern_issue_counts: {summary['pattern_issue_counts']}",
        f"- source_family_issue_counts: {summary['source_family_issue_counts']}",
        "",
        "## Cases",
        "",
        "| issue | date | truth | best | best ticket | rows | sources |",
        "|---|---|---|---|---|---:|---|",
    ]
    for case in payload["cases"]:
        best = case["best_hit"]
        lines.append(
            f"| {case['issue_id']} | {case['draw_date']} | "
            f"{fmt_ticket(case['truth_front'], case['truth_back'])} | "
            f"{case['best_pattern']} {best.get('strategy_id', '')} | "
            f"{fmt_ticket(best['ticket_front'], best['ticket_back'])} | "
            f"{case['hit_row_count']} | {', '.join(case['source_family_counts'].keys())} |"
        )
    lines.extend(["", "## Case Details", ""])
    for case in payload["cases"]:
        lines.extend(
            [
                f"### {case['issue_id']} {case['draw_date']}",
                f"- truth: {fmt_ticket(case['truth_front'], case['truth_back'])}",
                f"- best_pattern: {case['best_pattern']}",
                f"- pattern_counts: {case['pattern_counts']}",
                f"- source_family_counts: {case['source_family_counts']}",
                "- top_hits:",
            ]
        )
        for row in case["hits"][:12]:
            lines.append(
                f"  - {row['pattern']} {row.get('strategy_id', '')} "
                f"{fmt_ticket(row['ticket_front'], row['ticket_back'])} "
                f"profit={row.get('ticket_profit')} source={row['source_scope']}/{row['source_file']}"
            )
        lines.append("")
    return "\n".join(lines)


def write_outputs(payload: dict[str, Any]) -> dict[str, str]:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    json_path = OUTPUT_DIR / "right_tail_samples_all_latest.json"
    md_path = OUTPUT_DIR / "right_tail_samples_all_latest.md"
    rows_path = OUTPUT_DIR / "right_tail_sample_rows_all_latest.jsonl"
    cases_path = OUTPUT_DIR / "right_tail_issue_cases_all_latest.jsonl"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(markdown(payload), encoding="utf-8")
    with rows_path.open("w", encoding="utf-8") as handle:
        for case in payload["cases"]:
            for row in case["hits"]:
                handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    with cases_path.open("w", encoding="utf-8") as handle:
        for case in payload["cases"]:
            compact = {key: value for key, value in case.items() if key != "hits"}
            handle.write(json.dumps(compact, ensure_ascii=False, sort_keys=True) + "\n")
    return {
        "json": str(json_path),
        "markdown": str(md_path),
        "rows_jsonl": str(rows_path),
        "cases_jsonl": str(cases_path),
    }


def main() -> None:
    payload = build_payload()
    outputs = write_outputs(payload)
    print(
        json.dumps(
            {
                "summary": payload["summary"],
                "outputs": outputs,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
