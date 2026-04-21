from __future__ import annotations

from ..types import BackDraw, Front, Pair


PRIZE_LEVEL_LABELS = {
    "1": "一等奖",
    "2": "二等奖",
    "3": "三等奖",
    "4": "四等奖",
    "5": "五等奖",
    "6": "六等奖",
    "7": "七等奖",
    "8": "八等奖",
    "9": "九等奖",
}

RULE_TIER8_MAPPING = {
    "5+2": "1",
    "5+1": "2",
    "5+0": "3",
    "4+2": "4",
    "4+1": "5",
    "3+2": "6",
    "4+0": "7",
    "3+1": "7",
    "2+2": "7",
    "3+0": "8",
    "2+1": "8",
    "1+2": "8",
    "0+2": "8",
}

RULE_TIER6_MAPPING = {
    "5+2": "1",
    "5+1": "2",
    "5+0": "3",
    "4+2": "3",
    "4+1": "4",
    "3+2": "4",
    "4+0": "5",
    "3+1": "5",
    "2+2": "5",
    "3+0": "6",
    "2+1": "6",
    "1+2": "6",
    "0+2": "6",
}

RULE_TIER9_MAPPING = {
    "5+2": "1",
    "5+1": "2",
    "5+0": "3",
    "4+2": "4",
    "4+1": "5",
    "3+2": "6",
    "4+0": "7",
    "3+1": "7",
    "2+2": "8",
    "3+0": "8",
    "2+1": "8",
    "1+2": "9",
    "0+2": "9",
}

RULE_TIER7_MAPPING = {
    "5+2": "1",
    "5+1": "2",
    "5+0": "3",
    "4+2": "3",
    "4+1": "4",
    "4+0": "5",
    "3+2": "5",
    "3+1": "6",
    "2+2": "6",
    "3+0": "7",
    "2+1": "7",
    "1+2": "7",
    "0+2": "7",
}

RULE_FIXED_PAYOUT_FALLBACKS = {
    "tier8": {
        "4": 3000.0,
        "5": 500.0,
        "6": 200.0,
        "7": 10.0,
        "8": 5.0,
    },
    "tier6": {
        "4": 200.0,
        "5": 10.0,
        "6": 5.0,
    },
    "tier9": {
        "3": 10000.0,
        "4": 3000.0,
        "5": 300.0,
        "6": 200.0,
        "7": 100.0,
        "8": 15.0,
        "9": 5.0,
    },
    "tier7": {
        "3": 5000.0,
        "4": 300.0,
        "5": 150.0,
        "6": 15.0,
        "7": 5.0,
    },
}


def _safe_issue_int(issue_id: str) -> int | None:
    try:
        return int(issue_id)
    except ValueError:
        return None


def infer_prize_rule_mode(issue_id: str) -> str:
    issue_value = _safe_issue_int(issue_id)
    if issue_value is None:
        return "tier9"
    if issue_value >= 26014:
        return "tier7"
    if issue_value >= 19019:
        return "tier9"
    if issue_value >= 14052:
        return "tier6"
    return "tier8"


def resolve_prize_rule_mode(draw: BackDraw) -> str:
    if draw.prize_rule_mode:
        return str(draw.prize_rule_mode)
    if draw.prize_level_count == 9:
        return "tier9"
    if draw.prize_level_count == 8:
        return "tier8"
    if draw.prize_level_count == 7:
        return "tier7"
    if draw.prize_level_count == 6:
        return "tier6"
    return infer_prize_rule_mode(draw.issue_id)


def resolve_prize_mapping(draw: BackDraw) -> dict[str, str]:
    rule_mode = resolve_prize_rule_mode(draw)
    if rule_mode == "tier7":
        return RULE_TIER7_MAPPING
    if rule_mode == "tier6":
        return RULE_TIER6_MAPPING
    if rule_mode == "tier8":
        return RULE_TIER8_MAPPING
    return RULE_TIER9_MAPPING


def prize_level_from_hits(draw: BackDraw, front_hits: int, back_hits: int) -> str | None:
    mapping = resolve_prize_mapping(draw)
    return mapping.get(f"{front_hits}+{back_hits}")


def resolve_basic_payout(draw: BackDraw, prize_level: str | None) -> float | None:
    if prize_level is None:
        return 0.0
    if prize_level in draw.prize_basic_payouts:
        return float(draw.prize_basic_payouts[prize_level])
    fallback = RULE_FIXED_PAYOUT_FALLBACKS.get(resolve_prize_rule_mode(draw), {})
    if prize_level in fallback:
        return float(fallback[prize_level])
    return None


def evaluate_basic_ticket_prize(
    draw: BackDraw,
    front_numbers: Front,
    back_numbers: Pair,
) -> dict[str, object]:
    truth_front = set(draw.front_numbers)
    truth_back = set(draw.back_numbers)
    front_hits = len(set(front_numbers) & truth_front)
    back_hits = len(set(back_numbers) & truth_back)
    prize_level = prize_level_from_hits(draw, front_hits, back_hits)
    payout = resolve_basic_payout(draw, prize_level)
    return {
        "front_hits": int(front_hits),
        "back_hits": int(back_hits),
        "atomic": f"{front_hits}+{back_hits}",
        "prize_level": prize_level,
        "prize_name": PRIZE_LEVEL_LABELS.get(prize_level) if prize_level else None,
        "payout": float(payout or 0.0),
        "payout_known": payout is not None,
        "rule_mode": resolve_prize_rule_mode(draw),
    }
