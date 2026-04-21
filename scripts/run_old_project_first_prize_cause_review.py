from __future__ import annotations

import json
import math
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "data" / "reports" / "old_project_first_prize_cause"

OLD_REPORT_DIR = Path("E:/lottery_signal_system/data/reports/system")
DUAL_COMBO_JSON = (
    OLD_REPORT_DIR
    / "deepseek_round1_material_fixed_ticket_dual_combo_wrong45tail_plus10_30_latest.json"
)
FIXED_TICKET_JSON = (
    OLD_REPORT_DIR / "deepseek_round1_material_fixed_ticket_backtest_wrong_45tail_latest.json"
)
ROLLFORWARD_JSON = OLD_REPORT_DIR / "deepseek_rule_rollforward_latest.json"
BACK_FOCUS_JSON = OLD_REPORT_DIR / "deepseek_back_focus_jump_diagnostic_26033_latest.json"
SINGLE_TICKET_PROBE_JSON = OLD_REPORT_DIR / "deepseek_issue_26033_100_ticket_probe.json"
FULLWRONG_JSON = (
    OLD_REPORT_DIR / "deepseek_round1_material_fixed_ticket_backtest_wrong_45tail_fullwrong_latest.json"
)

TARGET_ISSUE = "26033"


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def choose_issue(payload: dict[str, Any], issue_id: str) -> dict[str, Any]:
    for row in payload.get("issues", []):
        if str(row.get("issue_id")) == str(issue_id):
            return row
    raise KeyError(f"issue {issue_id} not found in payload")


def combo_count(candidate: dict[str, Any]) -> int:
    front_pool = list(candidate["front_pool"])
    front_dan = list(candidate["front_dan"])
    back_pool = list(candidate["back_pool"])
    back_dan = list(candidate["back_dan"])
    return math.comb(len(front_pool) - len(front_dan), 5 - len(front_dan)) * math.comb(
        len(back_pool) - len(back_dan),
        2 - len(back_dan),
    )


def hit_counts(front: list[int], back: list[int], draw_front: list[int], draw_back: list[int]) -> dict[str, Any]:
    front_hit = sorted(set(front) & set(draw_front))
    back_hit = sorted(set(back) & set(draw_back))
    return {
        "front_hits": len(front_hit),
        "back_hits": len(back_hit),
        "front_hit_numbers": front_hit,
        "back_hit_numbers": back_hit,
    }


def first_prize_subticket(candidate: dict[str, Any], draw_front: list[int], draw_back: list[int]) -> dict[str, Any]:
    front_pool = set(int(value) for value in candidate["front_pool"])
    front_dan = set(int(value) for value in candidate["front_dan"])
    back_pool = set(int(value) for value in candidate["back_pool"])
    back_dan = set(int(value) for value in candidate["back_dan"])
    draw_front_set = set(int(value) for value in draw_front)
    draw_back_set = set(int(value) for value in draw_back)
    possible = (
        front_dan <= draw_front_set
        and draw_front_set <= front_pool
        and back_dan <= draw_back_set
        and draw_back_set <= back_pool
    )
    return {
        "possible": bool(possible),
        "front_dan": sorted(front_dan),
        "front_tuo_for_exact": sorted(draw_front_set - front_dan),
        "back_dan": sorted(back_dan),
        "back_tuo_for_exact": sorted(draw_back_set - back_dan),
        "official_ticket_count": combo_count(candidate),
        "exact_5_2_subticket_count": 1 if possible else 0,
    }


def source_ticket(issue_payload: dict[str, Any], ticket_id: str) -> dict[str, Any]:
    stage, raw_index = ticket_id.split(":")
    index = int(raw_index)
    row = issue_payload["generated_tickets"][stage][index - 1]
    return {
        "ticket_id": ticket_id,
        "front": [int(value) for value in row["front"]],
        "back": [int(value) for value in row["back"]],
    }


def scoped_source_rows(issue_payload: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for index, row in enumerate(issue_payload["generated_tickets"]["round1"], start=1):
        rows.append(
            {
                "ticket_id": f"round1:{index}",
                "front": [int(value) for value in row["front"]],
                "back": [int(value) for value in row["back"]],
            }
        )
    for index, row in enumerate(issue_payload["generated_tickets"]["round2"][15:], start=16):
        rows.append(
            {
                "ticket_id": f"round2:{index}",
                "front": [int(value) for value in row["front"]],
                "back": [int(value) for value in row["back"]],
            }
        )
    return rows


def source_rows_for_candidate(
    issue_payload: dict[str, Any],
    candidate: dict[str, Any],
    draw_front: list[int],
    draw_back: list[int],
) -> list[dict[str, Any]]:
    rows = []
    for ticket_id in candidate["source_ticket_ids"]:
        row = source_ticket(issue_payload, str(ticket_id))
        row.update(hit_counts(row["front"], row["back"], draw_front, draw_back))
        rows.append(row)
    return rows


def format_numbers(values: list[int] | tuple[int, ...]) -> str:
    return " ".join(f"{int(value):02d}" for value in values)


def render_report(summary: dict[str, Any]) -> str:
    candidate = summary["winning_candidate"]
    exact = summary["exact_subticket"]
    source_rows = summary["source_rows"]
    negative = summary["negative_controls"]
    selected_back_rows = summary["selected_back_pair_scope_rows"]

    rows = [
        "# Old Project First Prize Cause Review",
        "",
        f"- created_at: `{summary['created_at']}`",
        f"- target_issue: `{summary['issue_id']}`",
        f"- draw_date: `{summary['draw_date']}`",
        f"- draw: `{format_numbers(summary['draw_front'])} + {format_numbers(summary['draw_back'])}`",
        f"- first_prize_side: `{summary['first_prize_side']}`",
        f"- strict_no_future_leakage: `{summary['strict_no_future_leakage']}`",
        "",
        "## Verdict",
        "",
        "The old first prize was a fixed-ticket dantuo coverage event, not a single-ticket top-1 ranking win.",
        "The key cause was that three source tickets in the selected source scope shared the exact winning back pair `02 10`, and their front union covered all five winning front numbers.",
        "The selected dantuo shape then preserved the useful anchor ticket, filled the three missing winning front numbers, and kept the exact back pair inside a 40-ticket official product.",
        "",
        "## Winning Candidate",
        "",
        f"- shape: `{candidate['shape_name']}`",
        f"- source_ticket_ids: `{candidate['source_ticket_ids']}`",
        f"- back_pair: `{format_numbers(candidate['back_pair'])}`",
        f"- front_union: `{format_numbers(candidate['front_union'])}`",
        f"- front_pool: `{format_numbers(candidate['front_pool'])}`",
        f"- front_dan: `{format_numbers(candidate['front_dan'])}`",
        f"- back_pool: `{format_numbers(candidate['back_pool'])}`",
        f"- back_dan: `{format_numbers(candidate['back_dan'])}`",
        f"- front_pool_rule: `{candidate['front_pool_rule']}`",
        f"- front_dan_rule: `{candidate['front_dan_rule']}`",
        f"- candidate_rank_in_legacy_candidate_list: `{candidate['candidate_rank']}`",
        f"- official_ticket_count: `{exact['official_ticket_count']}`",
        f"- exact_5_2_subticket_count: `{exact['exact_5_2_subticket_count']}`",
        f"- exact front tuo: `{format_numbers(exact['front_tuo_for_exact'])}`",
        f"- exact back tuo: `{format_numbers(exact['back_tuo_for_exact'])}`",
        "",
        "## Source Tickets",
        "",
    ]
    for row in source_rows:
        rows.append(
            "- "
            f"`{row['ticket_id']}` "
            f"`{format_numbers(row['front'])} + {format_numbers(row['back'])}` "
            f"hits `{row['front_hits']}+{row['back_hits']}` "
            f"front_hit `{format_numbers(row['front_hit_numbers'])}` "
            f"back_hit `{format_numbers(row['back_hit_numbers'])}`"
        )

    rows.extend(
        [
            "",
            "## Selected Back Pair Scope Check",
            "",
            f"- selected source scope rows with back pair `02 10`: `{len(selected_back_rows)}`",
        ]
    )
    for row in selected_back_rows:
        rows.append(f"- `{row['ticket_id']}` `{format_numbers(row['front'])} + {format_numbers(row['back'])}`")

    rows.extend(
        [
            "",
            "## Mechanism",
            "",
            f"- anchor_ticket_id: `{candidate['anchor_ticket_id']}`",
            f"- anchor_preserved_front: `{format_numbers(summary['anchor_preserved_front'])}`",
            f"- front_fill_added_from_union: `{format_numbers(summary['front_fill_added_from_union'])}`",
            f"- source_union_removed_by_front_pool: `{format_numbers(summary['source_union_removed_by_front_pool'])}`",
            f"- winning_front_covered_by_pool: `{summary['winning_front_covered_by_pool']}`",
            f"- front_dan_all_winning: `{summary['front_dan_all_winning']}`",
            f"- winning_back_covered_by_pool: `{summary['winning_back_covered_by_pool']}`",
            f"- back_dan_is_winning: `{summary['back_dan_is_winning']}`",
            "",
            "## Negative Controls",
            "",
            f"- wrong_plus10_selected_profile: `{negative['wrong_plus10_selected_profile']}`",
            f"- wrong_plus10_back_pair: `{format_numbers(negative['wrong_plus10_back_pair'])}`",
            f"- wrong_plus10_profit: `{negative['wrong_plus10_profit']}`",
            f"- single_ticket_exact_rank: `{negative['single_ticket_exact_rank']}` of `{negative['single_ticket_candidate_space']}`",
            f"- fullwrong_any_prize1_candidate: `{negative['fullwrong_any_prize1_candidate']}`",
            f"- back_focus_wrong: `{format_numbers(negative['back_focus_wrong'])}`",
            f"- back_focus_wrong_plus10: `{format_numbers(negative['back_focus_wrong_plus10'])}`",
            f"- back_focus_loss_reason: `{negative['back_focus_loss_reason']}`",
            "",
            "## Meaning For 911",
            "",
            "Do not treat this sample as proof that the old project could rank the exact first-prize single ticket.",
            "Treat it as evidence for a right-tail preservation pattern: repeated exact back pair + source-ticket front union coverage + dantuo compression.",
            "For the current 911 project, the useful transfer is not the old selector itself, but a candidate-pool expansion path that preserves exact-back clusters and front-union anchors before top-1 compression.",
            "",
        ]
    )
    return "\n".join(rows)


def build_summary() -> dict[str, Any]:
    dual_payload = load_json(DUAL_COMBO_JSON)
    fixed_payload = load_json(FIXED_TICKET_JSON)
    rollforward = load_json(ROLLFORWARD_JSON)
    back_focus = load_json(BACK_FOCUS_JSON)
    probe = load_json(SINGLE_TICKET_PROBE_JSON)
    fullwrong = load_json(FULLWRONG_JSON)

    row = choose_issue(dual_payload, TARGET_ISSUE)
    fixed_row = choose_issue(fixed_payload, TARGET_ISSUE)
    fullwrong_row = choose_issue(fullwrong, TARGET_ISSUE)
    issue_payload = rollforward["issues"][TARGET_ISSUE]

    draw_front = [int(value) for value in fixed_row["draw_front"]]
    draw_back = [int(value) for value in fixed_row["draw_back"]]
    winning_candidate = row["wrong_top_candidate"]
    wrong_plus10 = row["wrong_plus10_top_candidate"]

    source_rows = source_rows_for_candidate(issue_payload, winning_candidate, draw_front, draw_back)
    selected_back_pair = [int(value) for value in winning_candidate["back_pair"]]
    scoped_rows = scoped_source_rows(issue_payload)
    selected_back_rows = [
        row
        for row in scoped_rows
        if [int(value) for value in row["back"]] == selected_back_pair
    ]
    for source_row in selected_back_rows:
        source_row.update(hit_counts(source_row["front"], source_row["back"], draw_front, draw_back))

    anchor_row = source_ticket(issue_payload, f"round1:{int(winning_candidate['anchor_ticket_id'])}")
    anchor_front = [int(value) for value in anchor_row["front"]]
    front_pool = [int(value) for value in winning_candidate["front_pool"]]
    front_union = [int(value) for value in winning_candidate["front_union"]]
    front_dan = [int(value) for value in winning_candidate["front_dan"]]
    back_pool = [int(value) for value in winning_candidate["back_pool"]]
    back_dan = [int(value) for value in winning_candidate["back_dan"]]

    negative_controls = {
        "wrong_plus10_selected_profile": row["wrong_plus10_selected_profile"],
        "wrong_plus10_back_pair": wrong_plus10["back_pair"],
        "wrong_plus10_profit": wrong_plus10["evaluation"]["profit_with_promotion"],
        "single_ticket_exact_rank": probe["winner_exact_ticket_rank_in_candidate_space"],
        "single_ticket_candidate_space": probe["candidate_space_size"],
        "fullwrong_any_prize1_candidate": fullwrong_row.get("any_prize1_candidate") is not None,
        "back_focus_wrong": back_focus["modes"]["wrong"]["back_focus_numbers"],
        "back_focus_wrong_plus10": back_focus["modes"]["wrong_plus10"]["back_focus_numbers"],
        "back_focus_loss_reason": back_focus["root_cause_summary"]["why_26033_loses_exact_back"],
    }

    prize_counts = Counter()
    prize_counts.update(winning_candidate["evaluation"]["prize_counts"])
    prize_counts.update(wrong_plus10["evaluation"]["prize_counts"])

    return {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "inputs": {
            "dual_combo_json": str(DUAL_COMBO_JSON),
            "fixed_ticket_json": str(FIXED_TICKET_JSON),
            "rollforward_json": str(ROLLFORWARD_JSON),
            "back_focus_json": str(BACK_FOCUS_JSON),
            "single_ticket_probe_json": str(SINGLE_TICKET_PROBE_JSON),
            "fullwrong_json": str(FULLWRONG_JSON),
        },
        "issue_id": TARGET_ISSUE,
        "draw_date": row["draw_date"],
        "draw_front": draw_front,
        "draw_back": draw_back,
        "strict_no_future_leakage": dual_payload["config"]["strict_no_future_leakage"],
        "first_prize_side": "wrong_top_candidate",
        "wrong_plus10_side": "non_winning",
        "combined_cost": row["combined_cost"],
        "combined_revenue_with_promotion": row["combined_revenue_with_promotion"],
        "combined_profit_with_promotion": row["combined_profit_with_promotion"],
        "combined_prize_counts": dict(sorted(prize_counts.items())),
        "winning_candidate": winning_candidate,
        "exact_subticket": first_prize_subticket(winning_candidate, draw_front, draw_back),
        "source_rows": source_rows,
        "selected_back_pair_scope_rows": selected_back_rows,
        "anchor_preserved_front": anchor_front,
        "front_fill_added_from_union": sorted(set(front_pool) - set(anchor_front)),
        "source_union_removed_by_front_pool": sorted(set(front_union) - set(front_pool)),
        "winning_front_covered_by_pool": set(draw_front) <= set(front_pool),
        "front_dan_all_winning": set(front_dan) <= set(draw_front),
        "winning_back_covered_by_pool": set(draw_back) <= set(back_pool),
        "back_dan_is_winning": set(back_dan) <= set(draw_back),
        "negative_controls": negative_controls,
    }


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    summary = build_summary()
    json_path = OUTPUT_DIR / "old_project_first_prize_cause_latest.json"
    md_path = OUTPUT_DIR / "old_project_first_prize_cause_latest.md"
    json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(render_report(summary), encoding="utf-8")
    print(f"wrote {json_path}")
    print(f"wrote {md_path}")


if __name__ == "__main__":
    main()
