from __future__ import annotations

from collections import Counter

from .generate import build_ranked_full_tickets, choose_recent_variant, choice_value, init_histories
from .generate.exhaustive_single import build_exhaustive_single_ticket, build_front_valid_mask, front_lex_rank
from .metrics import infer_prize_rule_mode


def single_case_score(
    case_row: dict[str, object],
    *,
    score_mode: str,
    priority_bonus: float,
) -> float:
    mode = str(score_mode).strip().lower()
    if mode == "back_exact":
        return (
            float(case_row["total_back_full_hit_count"]) * 100.0
            + float(case_row["total_back_atomic_hit_count"]) * 10.0
            + float(case_row["total_front_hit_count"]) * 0.01
        )
    if mode == "back_atomic":
        return (
            float(case_row["total_back_atomic_hit_count"]) * 10.0
            + float(case_row["total_back_full_hit_count"]) * 50.0
            + float(case_row["total_front_hit_count"]) * 0.01
        )
    return choice_value(
        ticket_profit=float(case_row["ticket_profit"]),
        sum_best_ticket_priority_score=float(case_row["sum_best_ticket_priority_score"]),
        priority_bonus=float(priority_bonus),
    )


def evaluate_single_case_rows(
    *,
    case_name: str,
    states,
    initial_history_fronts: list[tuple[int, int, int, int, int]] | tuple[tuple[int, int, int, int, int], ...],
    back_weight: float,
    evaluate_ticket_block,
    metric_names: tuple[str, ...],
    single_space_cfg: dict[str, object] | None = None,
) -> dict[str, object]:
    issue_rows: list[dict[str, object]] = []
    totals = {name: 0.0 for name in metric_names}
    payout_fallback_cache: dict[str, dict[str, float]] = {}
    history_fronts = [tuple(front) for front in initial_history_fronts if len(front) == 5]
    space_cfg = dict(single_space_cfg or {})
    use_full_space = bool(space_cfg.get("enabled", False))
    require_combined_tail_digit_run = bool(space_cfg.get("require_combined_tail_digit_run", False))
    exclude_history_fronts = bool(space_cfg.get("exclude_history_fronts_in_backtest", False))
    front_valid_mask = (
        build_front_valid_mask(
            history_fronts,
            include_history_fronts=exclude_history_fronts,
        )
        if use_full_space
        else None
    )

    for state in states:
        truth_draw = state.truth_draw
        if use_full_space:
            ticket, single_space_meta = build_exhaustive_single_ticket(
                state.front_prediction,
                state.back_prediction,
                history_fronts=history_fronts,
                front_valid_mask=front_valid_mask,
                back_weight=float(back_weight),
                require_combined_tail_digit_run=require_combined_tail_digit_run,
                include_history_fronts=exclude_history_fronts,
            )
            tickets = [ticket]
        else:
            ticket = build_ranked_full_tickets(
                state.front_prediction,
                state.back_prediction,
                ticket_count=1,
                strategy="same_rank",
                candidate_front_count=1,
                candidate_back_count=1,
            )[0]
            tickets = [ticket]
            single_space_meta = {}
        issue_result = evaluate_ticket_block(
            truth_draw,
            tickets,
            back_weight=float(back_weight),
            payout_fallback_cache=payout_fallback_cache,
            include_details=True,
        )
        for name in metric_names:
            totals[name] += float(issue_result[name])
        issue_rows.append(
            {
                "issue_id": truth_draw.issue_id,
                "draw_date": truth_draw.draw_date,
                "prize_rule_mode": truth_draw.prize_rule_mode,
                "truth_front": list(truth_draw.front_numbers),
                "truth_back": list(truth_draw.back_numbers),
                "front_top1": list(state.front_prediction.top1_front),
                "back_top1": list(state.back_prediction.top1_pair),
                "selected_case": str(case_name),
                "selected_variant_name": "single_top1",
                "ticket_front": list(ticket.front_numbers),
                "ticket_back": list(ticket.back_numbers),
                "ticket_selection_mode": "full_space" if use_full_space else "same_rank_top1",
                "ticket_selection_meta": dict(single_space_meta),
                **issue_result,
            }
        )
        if len(truth_draw.front_numbers) == 5:
            normalized_front = tuple(truth_draw.front_numbers)
            history_fronts.append(normalized_front)
            if front_valid_mask is not None and exclude_history_fronts:
                front_valid_mask[front_lex_rank(normalized_front)] = False

    next_issue_id = str(int(issue_rows[-1]["issue_id"]) + 1).zfill(len(str(issue_rows[-1]["issue_id"])))
    next_rule_mode = infer_prize_rule_mode(next_issue_id)
    strategy_summary = {name: round(float(totals[name]), 6) for name in metric_names}
    strategy_summary["avg_front_hits_per_issue"] = round(float(totals["total_front_hit_count"]) / max(1, len(issue_rows)), 6)
    strategy_summary["avg_back_atomic_hits_per_issue"] = round(float(totals["total_back_atomic_hit_count"]) / max(1, len(issue_rows)), 6)
    strategy_summary["back_full_cover_rate"] = round(float(totals["issues_with_back_full_cover"]) / max(1, len(issue_rows)), 6)
    return {
        "case_name": str(case_name),
        "issue_rows": issue_rows,
        "strategy_summary": strategy_summary,
        "next_prediction": {
            "issue_id": next_issue_id,
            "rule_mode": next_rule_mode,
            "chosen_variant": "single_top1",
            "recent_avgs": {},
        },
    }


def evaluate_single_case_pool(
    *,
    case_results_by_name: dict[str, dict[str, object]],
    case_names: list[str],
    lookback: int,
    min_history: int,
    priority_bonus: float,
    same_rule_only: bool,
    fallback_name: str,
    metric_names: tuple[str, ...],
    score_mode: str = "profit_priority",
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
            score_value = single_case_score(
                case_row,
                score_mode=str(score_mode),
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
            "chosen_variant": "single_top1",
            "variant_recent_avgs": {},
        },
        "score_mode": str(score_mode),
    }
