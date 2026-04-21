from __future__ import annotations

from collections import Counter

from .generate import build_ranked_full_tickets, choose_recent_variant, choice_value, init_histories
from .metrics import infer_prize_rule_mode


def recency_layers(
    main_window: int,
    aux_window: int | None = None,
    *,
    short_window: int | None = None,
) -> list[dict[str, float]]:
    layers: list[dict[str, float]] = []
    if short_window is not None:
        layers.append({"window": int(short_window), "weight": 1.6})
    layers.append({"window": int(main_window), "weight": 1.0})
    if aux_window is not None and int(aux_window) > int(main_window):
        layers.append({"window": int(aux_window), "weight": 0.35})
    return layers


def build_window_case_catalog(
    base_pair_cfg: dict[str, object],
    base_front_cfg: dict[str, object],
    *,
    case_names: list[str] | None = None,
) -> list[dict[str, object]]:
    def clone_pair() -> dict[str, object]:
        return dict(base_pair_cfg)

    def clone_front() -> dict[str, object]:
        return dict(base_front_cfg)

    cases = {
        "base_300": {
            "name": "base_300",
            "pair_cfg": clone_pair(),
            "front_cfg": clone_front(),
        },
        "base_100": {
            "name": "base_100",
            "pair_cfg": {**clone_pair(), "window": 100},
            "front_cfg": {**clone_front(), "window": 100},
        },
        "back_main150": {
            "name": "back_main150",
            "pair_cfg": {**clone_pair(), "recency_layers": recency_layers(150)},
            "front_cfg": clone_front(),
        },
        "back_main120": {
            "name": "back_main120",
            "pair_cfg": {**clone_pair(), "recency_layers": recency_layers(120)},
            "front_cfg": clone_front(),
        },
        "front_main150": {
            "name": "front_main150",
            "pair_cfg": clone_pair(),
            "front_cfg": {**clone_front(), "recency_layers": recency_layers(150)},
        },
        "both_main150": {
            "name": "both_main150",
            "pair_cfg": {**clone_pair(), "recency_layers": recency_layers(150)},
            "front_cfg": {**clone_front(), "recency_layers": recency_layers(150)},
        },
        "back_short50_main150": {
            "name": "back_short50_main150",
            "pair_cfg": {**clone_pair(), "recency_layers": recency_layers(150, short_window=50)},
            "front_cfg": clone_front(),
        },
        "front_short50_main150": {
            "name": "front_short50_main150",
            "pair_cfg": clone_pair(),
            "front_cfg": {**clone_front(), "recency_layers": recency_layers(150, short_window=50)},
        },
        "both_short50_main150": {
            "name": "both_short50_main150",
            "pair_cfg": {**clone_pair(), "recency_layers": recency_layers(150, short_window=50)},
            "front_cfg": {**clone_front(), "recency_layers": recency_layers(150, short_window=50)},
        },
        "back_short30_main100": {
            "name": "back_short30_main100",
            "pair_cfg": {**clone_pair(), "window": 100, "recency_layers": recency_layers(100, short_window=30)},
            "front_cfg": {**clone_front(), "window": 100},
        },
        "front_short30_main100": {
            "name": "front_short30_main100",
            "pair_cfg": {**clone_pair(), "window": 100},
            "front_cfg": {**clone_front(), "window": 100, "recency_layers": recency_layers(100, short_window=30)},
        },
        "both_short30_main100": {
            "name": "both_short30_main100",
            "pair_cfg": {**clone_pair(), "window": 100, "recency_layers": recency_layers(100, short_window=30)},
            "front_cfg": {**clone_front(), "window": 100, "recency_layers": recency_layers(100, short_window=30)},
        },
    }
    ordered_names = case_names or list(cases.keys())
    return [dict(cases[name]) for name in ordered_names if name in cases]


def resolve_window_pool_config(
    raw_cfg: dict[str, object] | None,
    *,
    base_pair_cfg: dict[str, object],
    base_front_cfg: dict[str, object],
) -> dict[str, object]:
    cfg = dict(raw_cfg or {})
    raw_case_names = cfg.get("case_names", [])
    if isinstance(raw_case_names, str):
        case_names = [item.strip() for item in raw_case_names.split(",") if item.strip()]
    else:
        case_names = [str(item).strip() for item in list(raw_case_names or []) if str(item).strip()]
    catalog = build_window_case_catalog(base_pair_cfg, base_front_cfg, case_names=case_names or None)
    catalog_names = [str(item["name"]) for item in catalog]
    fallback_name = str(cfg.get("fallback_name", catalog_names[0]))
    if fallback_name not in catalog_names:
        fallback_name = catalog_names[0]
    return {
        "enabled": bool(cfg.get("enabled", False)),
        "cases": catalog,
        "case_names": catalog_names,
        "fallback_name": fallback_name,
        "lookback": int(cfg.get("adaptive_lookback", 24)),
        "min_history": int(cfg.get("adaptive_min_history", 6)),
        "priority_bonus": float(cfg.get("adaptive_priority_bonus", 8.0)),
        "same_rule_only": bool(cfg.get("adaptive_same_rule_only", False)),
    }


def evaluate_window_case_rows(
    *,
    case_name: str,
    states,
    adaptive_ranking_cfg: dict[str, object],
    ticket_count: int,
    back_weight: float,
    evaluate_ticket_block,
    metric_names: tuple[str, ...],
) -> dict[str, object]:
    histories_all, histories_by_rule = init_histories(list(adaptive_ranking_cfg["variant_names"]))
    payout_fallback_cache: dict[str, dict[str, float]] = {}
    issue_rows: list[dict[str, object]] = []
    chosen_counts: Counter[str] = Counter()
    tier7_counts: Counter[str] = Counter()
    totals = {name: 0.0 for name in metric_names}

    for state in states:
        truth_draw = state.truth_draw
        back_prediction = state.back_prediction
        front_prediction = state.front_prediction
        score_histories = histories_by_rule[str(truth_draw.prize_rule_mode)] if bool(adaptive_ranking_cfg["same_rule_only"]) else histories_all
        selected_variant_name, selection_recent_avgs = choose_recent_variant(
            score_histories,
            fallback_name=str(adaptive_ranking_cfg["fallback_name"]),
            lookback=int(adaptive_ranking_cfg["lookback"]),
            min_history=int(adaptive_ranking_cfg["min_history"]),
        )

        selected_variant_cfg = None
        selected_issue_result = None
        for variant in adaptive_ranking_cfg["variants"]:
            tickets = build_ranked_full_tickets(
                front_prediction,
                back_prediction,
                ticket_count=int(ticket_count),
                strategy=str(variant.get("strategy", "same_rank")),
                candidate_front_count=int(variant.get("candidate_front_count", ticket_count)),
                candidate_back_count=int(variant.get("candidate_back_count", ticket_count)),
                score_back_weight=float(variant.get("score_back_weight", back_weight)),
                rank_penalty=float(variant.get("rank_penalty", 0.01)),
                front_cap=variant.get("front_cap"),
                back_cap=variant.get("back_cap"),
                front_number_penalty=float(variant.get("front_number_penalty", 0.0)),
                back_number_penalty=float(variant.get("back_number_penalty", 0.0)),
                grid_front_count=int(variant.get("grid_front_count", 10)),
                grid_back_count=int(variant.get("grid_back_count", 3)),
                grid_order=str(variant.get("grid_order", "front_first")),
                front_rank_map=variant.get("front_rank_map"),
            )
            variant_result = evaluate_ticket_block(
                truth_draw,
                tickets,
                back_weight=float(back_weight),
                payout_fallback_cache=payout_fallback_cache,
                include_details=False,
            )
            score_value = choice_value(
                ticket_profit=float(variant_result["ticket_profit"]),
                sum_best_ticket_priority_score=float(variant_result["sum_best_ticket_priority_score"]),
                priority_bonus=float(adaptive_ranking_cfg["priority_bonus"]),
            )
            histories_all[str(variant["name"])].append(score_value)
            histories_by_rule[str(truth_draw.prize_rule_mode)][str(variant["name"])].append(score_value)
            if str(variant["name"]) == selected_variant_name:
                selected_variant_cfg = dict(variant)
                selected_issue_result = variant_result

        assert selected_variant_cfg is not None
        assert selected_issue_result is not None
        chosen_counts.update([selected_variant_name])
        if str(truth_draw.prize_rule_mode) == "tier7":
            tier7_counts.update([selected_variant_name])
        for name in metric_names:
            totals[name] += float(selected_issue_result[name])
        issue_rows.append(
            {
                "issue_id": truth_draw.issue_id,
                "draw_date": truth_draw.draw_date,
                "prize_rule_mode": truth_draw.prize_rule_mode,
                "truth_front": list(truth_draw.front_numbers),
                "truth_back": list(truth_draw.back_numbers),
                "front_top1": list(front_prediction.top1_front),
                "back_top1": list(back_prediction.top1_pair),
                "case_name": str(case_name),
                "selected_variant_name": selected_variant_name,
                "selected_variant_config": selected_variant_cfg,
                "selection_recent_avgs": selection_recent_avgs,
                **selected_issue_result,
            }
        )

    next_issue_id = str(int(issue_rows[-1]["issue_id"]) + 1).zfill(len(str(issue_rows[-1]["issue_id"])))
    next_rule_mode = infer_prize_rule_mode(next_issue_id)
    next_histories = histories_by_rule[next_rule_mode] if bool(adaptive_ranking_cfg["same_rule_only"]) else histories_all
    next_variant, next_recent_avgs = choose_recent_variant(
        next_histories,
        fallback_name=str(adaptive_ranking_cfg["fallback_name"]),
        lookback=int(adaptive_ranking_cfg["lookback"]),
        min_history=int(adaptive_ranking_cfg["min_history"]),
    )

    strategy_summary = {name: round(float(totals[name]), 6) for name in metric_names}
    strategy_summary["avg_front_hits_per_issue"] = round(float(totals["total_front_hit_count"]) / max(1, len(issue_rows)), 6)
    strategy_summary["avg_back_atomic_hits_per_issue"] = round(float(totals["total_back_atomic_hit_count"]) / max(1, len(issue_rows)), 6)
    strategy_summary["back_full_cover_rate"] = round(float(totals["issues_with_back_full_cover"]) / max(1, len(issue_rows)), 6)
    return {
        "case_name": str(case_name),
        "issue_rows": issue_rows,
        "strategy_summary": strategy_summary,
        "chosen_counts": dict(sorted(chosen_counts.items())),
        "tier7_chosen_counts": dict(sorted(tier7_counts.items())),
        "next_prediction": {
            "issue_id": next_issue_id,
            "rule_mode": next_rule_mode,
            "chosen_variant": next_variant,
            "recent_avgs": next_recent_avgs,
        },
    }


def evaluate_window_case_pool(
    *,
    case_results_by_name: dict[str, dict[str, object]],
    case_names: list[str],
    lookback: int,
    min_history: int,
    priority_bonus: float,
    same_rule_only: bool,
    fallback_name: str,
    metric_names: tuple[str, ...],
) -> dict[str, object]:
    case_histories_all, case_histories_by_rule = init_histories(case_names)
    issue_count = len(case_results_by_name[case_names[0]]["issue_rows"])
    totals = {name: 0.0 for name in metric_names}
    chosen_counts: Counter[str] = Counter()
    tier7_counts: Counter[str] = Counter()
    selected_issue_rows: list[dict[str, object]] = []

    for issue_index in range(issue_count):
        probe_row = case_results_by_name[case_names[0]]["issue_rows"][issue_index]
        rule_mode = str(probe_row["prize_rule_mode"])
        score_histories = case_histories_by_rule[rule_mode] if bool(same_rule_only) else case_histories_all
        chosen_case, case_recent_avgs = choose_recent_variant(
            score_histories,
            fallback_name=str(fallback_name),
            lookback=int(lookback),
            min_history=int(min_history),
        )

        for case_name in case_names:
            case_row = case_results_by_name[case_name]["issue_rows"][issue_index]
            score_value = choice_value(
                ticket_profit=float(case_row["ticket_profit"]),
                sum_best_ticket_priority_score=float(case_row["sum_best_ticket_priority_score"]),
                priority_bonus=float(priority_bonus),
            )
            case_histories_all[case_name].append(score_value)
            case_histories_by_rule[rule_mode][case_name].append(score_value)
            if case_name == chosen_case:
                chosen_counts.update([case_name])
                if rule_mode == "tier7":
                    tier7_counts.update([case_name])
                selected_issue_row = dict(case_row)
                selected_issue_row["pool_selected_case"] = case_name
                selected_issue_row["pool_recent_avgs"] = case_recent_avgs
                selected_issue_rows.append(selected_issue_row)
                for metric_name in metric_names:
                    totals[metric_name] += float(case_row[metric_name])

    next_issue_id = str(int(selected_issue_rows[-1]["issue_id"]) + 1).zfill(len(str(selected_issue_rows[-1]["issue_id"])))
    next_rule_mode = infer_prize_rule_mode(next_issue_id)
    next_histories = case_histories_by_rule[next_rule_mode] if bool(same_rule_only) else case_histories_all
    next_case, next_case_recent_avgs = choose_recent_variant(
        next_histories,
        fallback_name=str(fallback_name),
        lookback=int(lookback),
        min_history=int(min_history),
    )
    strategy_summary = {name: round(float(totals[name]), 6) for name in metric_names}
    strategy_summary["avg_front_hits_per_issue"] = round(float(totals["total_front_hit_count"]) / max(1, len(selected_issue_rows)), 6)
    strategy_summary["avg_back_atomic_hits_per_issue"] = round(float(totals["total_back_atomic_hit_count"]) / max(1, len(selected_issue_rows)), 6)
    strategy_summary["back_full_cover_rate"] = round(float(totals["issues_with_back_full_cover"]) / max(1, len(selected_issue_rows)), 6)
    return {
        "strategy_summary": strategy_summary,
        "issue_rows": selected_issue_rows,
        "chosen_counts": dict(sorted(chosen_counts.items())),
        "tier7_chosen_counts": dict(sorted(tier7_counts.items())),
        "next_prediction": {
            "issue_id": next_issue_id,
            "rule_mode": next_rule_mode,
            "chosen_case": next_case,
            "recent_avgs": next_case_recent_avgs,
            "chosen_variant": case_results_by_name[next_case]["next_prediction"]["chosen_variant"],
            "variant_recent_avgs": case_results_by_name[next_case]["next_prediction"]["recent_avgs"],
        },
    }
