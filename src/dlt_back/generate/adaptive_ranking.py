from __future__ import annotations

from collections import defaultdict
from statistics import mean

from .ranking_variants import variant_list


def recent_mean(values: list[float], *, lookback: int, min_history: int) -> float | None:
    tail = list(values[-max(1, int(lookback)) :])
    if len(tail) < int(min_history):
        return None
    return float(mean(tail))


def choose_recent_variant(
    histories: dict[str, list[float]],
    *,
    fallback_name: str,
    lookback: int,
    min_history: int,
) -> tuple[str, dict[str, float | None]]:
    stats: dict[str, float | None] = {}
    best_name = str(fallback_name)
    best_value: float | None = None

    for name, values in histories.items():
        recent_avg = recent_mean(values, lookback=int(lookback), min_history=int(min_history))
        stats[name] = recent_avg
        if recent_avg is None:
            continue
        if best_value is None or recent_avg > best_value:
            best_name = str(name)
            best_value = float(recent_avg)

    return best_name, stats


def choice_value(
    *,
    ticket_profit: float,
    sum_best_ticket_priority_score: float,
    priority_bonus: float,
) -> float:
    return float(ticket_profit) + float(priority_bonus) * float(sum_best_ticket_priority_score)


def resolve_adaptive_ranking_config(
    ticket_ranking_cfg: dict[str, object],
    *,
    pool_size: int,
) -> dict[str, object]:
    raw_variant_names = ticket_ranking_cfg.get("adaptive_variant_names", [])
    if isinstance(raw_variant_names, str):
        variant_names = [item.strip() for item in raw_variant_names.split(",") if item.strip()]
    else:
        variant_names = [str(item).strip() for item in list(raw_variant_names or []) if str(item).strip()]
    if not variant_names:
        variant_names = ["same_rank", "repeat_front1"]

    variants = variant_list(int(pool_size), variant_names)
    fallback_name = str(ticket_ranking_cfg.get("fallback_name", variant_names[0]))
    if fallback_name not in {str(item["name"]) for item in variants}:
        fallback_name = str(variant_names[0])

    return {
        "variant_names": [str(item["name"]) for item in variants],
        "variants": variants,
        "fallback_name": fallback_name,
        "lookback": int(ticket_ranking_cfg.get("adaptive_lookback", 20)),
        "min_history": int(ticket_ranking_cfg.get("adaptive_min_history", 3)),
        "priority_bonus": float(ticket_ranking_cfg.get("adaptive_priority_bonus", 0.0)),
        "same_rule_only": bool(ticket_ranking_cfg.get("adaptive_same_rule_only", False)),
    }


def init_histories(variant_names: list[str]) -> tuple[dict[str, list[float]], dict[str, dict[str, list[float]]]]:
    all_history = {str(name): [] for name in variant_names}
    by_rule_history: dict[str, dict[str, list[float]]] = defaultdict(lambda: {str(name): [] for name in variant_names})
    return all_history, by_rule_history
