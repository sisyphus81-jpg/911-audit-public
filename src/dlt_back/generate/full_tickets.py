from __future__ import annotations

import math
from collections import defaultdict

from ..types import FrontPrediction, FullTicket, ModelPrediction


def _slice_candidates(
    front_prediction: FrontPrediction,
    back_prediction: ModelPrediction,
    *,
    candidate_front_count: int,
    candidate_back_count: int,
) -> tuple[list, list]:
    fronts = list(front_prediction.topk_fronts[:candidate_front_count])
    backs = list(back_prediction.topk_pairs[:candidate_back_count])
    if not fronts:
        raise ValueError("front candidates are empty")
    if not backs:
        raise ValueError("back candidates are empty")
    return fronts, backs


def _build_same_rank_tickets(fronts, backs, *, ticket_count: int) -> list[FullTicket]:
    if len(fronts) < ticket_count:
        raise ValueError(f"front candidates only have {len(fronts)} rows, need {ticket_count}")
    if len(backs) < ticket_count:
        raise ValueError(f"back candidates only have {len(backs)} rows, need {ticket_count}")
    tickets: list[FullTicket] = []
    for index in range(ticket_count):
        front_item = fronts[index]
        back_item = backs[index]
        tickets.append(
            FullTicket(
                front_numbers=front_item.front,
                back_numbers=back_item.pair,
                front_rank=index + 1,
                back_rank=index + 1,
            )
        )
    return tickets


def _build_repeat_back1_tickets(fronts, backs, *, ticket_count: int) -> list[FullTicket]:
    if len(fronts) < ticket_count:
        raise ValueError(f"front candidates only have {len(fronts)} rows, need {ticket_count}")
    back_item = backs[0]
    tickets: list[FullTicket] = []
    for index in range(ticket_count):
        front_item = fronts[index]
        tickets.append(
            FullTicket(
                front_numbers=front_item.front,
                back_numbers=back_item.pair,
                front_rank=index + 1,
                back_rank=1,
            )
        )
    return tickets


def _build_repeat_front1_tickets(fronts, backs, *, ticket_count: int) -> list[FullTicket]:
    if len(backs) < ticket_count:
        raise ValueError(f"back candidates only have {len(backs)} rows, need {ticket_count}")
    front_item = fronts[0]
    tickets: list[FullTicket] = []
    for index in range(ticket_count):
        back_item = backs[index]
        tickets.append(
            FullTicket(
                front_numbers=front_item.front,
                back_numbers=back_item.pair,
                front_rank=1,
                back_rank=index + 1,
            )
        )
    return tickets


def _build_front_map_tickets(fronts, backs, *, ticket_count: int, front_rank_map: list[int] | tuple[int, ...]) -> list[FullTicket]:
    if len(backs) < ticket_count:
        raise ValueError(f"back candidates only have {len(backs)} rows, need {ticket_count}")
    mapping = list(front_rank_map or [])
    if len(mapping) < int(ticket_count):
        raise ValueError("front_rank_map is shorter than ticket_count")

    tickets: list[FullTicket] = []
    for index in range(int(ticket_count)):
        front_rank = int(mapping[index])
        if front_rank < 1 or front_rank > len(fronts):
            raise ValueError(f"front_rank_map has invalid rank {front_rank}")
        front_item = fronts[front_rank - 1]
        back_item = backs[index]
        tickets.append(
            FullTicket(
                front_numbers=front_item.front,
                back_numbers=back_item.pair,
                front_rank=front_rank,
                back_rank=index + 1,
            )
        )
    return tickets


def _build_grid_tickets(
    fronts,
    backs,
    *,
    ticket_count: int,
    grid_front_count: int,
    grid_back_count: int,
    grid_order: str,
) -> list[FullTicket]:
    if len(fronts) < grid_front_count:
        raise ValueError(f"front candidates only have {len(fronts)} rows, need {grid_front_count}")
    if len(backs) < grid_back_count:
        raise ValueError(f"back candidates only have {len(backs)} rows, need {grid_back_count}")
    if grid_front_count * grid_back_count < ticket_count:
        raise ValueError("grid candidate area is smaller than ticket_count")

    tickets: list[FullTicket] = []
    front_items = fronts[:grid_front_count]
    back_items = backs[:grid_back_count]
    if grid_order == "back_first":
        for back_index, back_item in enumerate(back_items, start=1):
            for front_index, front_item in enumerate(front_items, start=1):
                tickets.append(
                    FullTicket(
                        front_numbers=front_item.front,
                        back_numbers=back_item.pair,
                        front_rank=front_index,
                        back_rank=back_index,
                    )
                )
                if len(tickets) >= ticket_count:
                    return tickets
    else:
        for front_index, front_item in enumerate(front_items, start=1):
            for back_index, back_item in enumerate(back_items, start=1):
                tickets.append(
                    FullTicket(
                        front_numbers=front_item.front,
                        back_numbers=back_item.pair,
                        front_rank=front_index,
                        back_rank=back_index,
                    )
                )
                if len(tickets) >= ticket_count:
                    return tickets
    return tickets


def _build_joint_top_tickets(
    fronts,
    backs,
    *,
    ticket_count: int,
    score_back_weight: float,
    rank_penalty: float,
    front_cap: int | None,
    back_cap: int | None,
    front_number_penalty: float,
    back_number_penalty: float,
) -> list[FullTicket]:
    eps = 1e-12
    candidates: list[tuple[float, int, int]] = []
    for front_index, front_item in enumerate(fronts):
        front_score = math.log(max(float(front_item.score), eps))
        for back_index, back_item in enumerate(backs):
            back_score = math.log(max(float(back_item.score), eps))
            base_score = front_score + float(score_back_weight) * back_score
            base_score -= float(rank_penalty) * float(front_index + back_index)
            candidates.append((base_score, front_index, back_index))
    candidates.sort(reverse=True)

    selected: list[FullTicket] = []
    used_pairs: set[tuple[int, int]] = set()
    front_counts: defaultdict[int, int] = defaultdict(int)
    back_counts: defaultdict[int, int] = defaultdict(int)
    front_number_counts: defaultdict[int, int] = defaultdict(int)
    back_number_counts: defaultdict[int, int] = defaultdict(int)

    while len(selected) < ticket_count:
        best_ticket: FullTicket | None = None
        best_key: tuple[int, int] | None = None
        best_adjusted_score: float | None = None
        for base_score, front_index, back_index in candidates:
            key = (front_index, back_index)
            if key in used_pairs:
                continue
            if front_cap is not None and front_counts[front_index] >= front_cap:
                continue
            if back_cap is not None and back_counts[back_index] >= back_cap:
                continue

            front_item = fronts[front_index]
            back_item = backs[back_index]
            adjusted_score = base_score
            if front_number_penalty > 0:
                adjusted_score -= float(front_number_penalty) * float(
                    sum(front_number_counts[number] for number in front_item.front)
                )
            if back_number_penalty > 0:
                adjusted_score -= float(back_number_penalty) * float(
                    sum(back_number_counts[number] for number in back_item.pair)
                )
            if best_adjusted_score is None or adjusted_score > best_adjusted_score:
                best_adjusted_score = adjusted_score
                best_key = key
                best_ticket = FullTicket(
                    front_numbers=front_item.front,
                    back_numbers=back_item.pair,
                    front_rank=front_index + 1,
                    back_rank=back_index + 1,
                )
        if best_ticket is None or best_key is None:
            raise ValueError("joint_top selector cannot fill ticket_count with current caps")

        selected.append(best_ticket)
        used_pairs.add(best_key)
        front_index, back_index = best_key
        front_counts[front_index] += 1
        back_counts[back_index] += 1
        for number in best_ticket.front_numbers:
            front_number_counts[number] += 1
        for number in best_ticket.back_numbers:
            back_number_counts[number] += 1

    return selected


def build_ranked_full_tickets(
    front_prediction: FrontPrediction,
    back_prediction: ModelPrediction,
    *,
    ticket_count: int,
    strategy: str = "same_rank",
    candidate_front_count: int | None = None,
    candidate_back_count: int | None = None,
    score_back_weight: float = 3.0,
    rank_penalty: float = 0.01,
    front_cap: int | None = None,
    back_cap: int | None = None,
    front_number_penalty: float = 0.0,
    back_number_penalty: float = 0.0,
    grid_front_count: int = 10,
    grid_back_count: int = 3,
    grid_order: str = "front_first",
    front_rank_map: list[int] | tuple[int, ...] | None = None,
) -> list[FullTicket]:
    front_count = max(int(ticket_count), int(candidate_front_count or ticket_count))
    back_count = max(int(ticket_count), int(candidate_back_count or ticket_count))
    fronts, backs = _slice_candidates(
        front_prediction,
        back_prediction,
        candidate_front_count=front_count,
        candidate_back_count=back_count,
    )

    strategy_name = str(strategy or "same_rank")
    if strategy_name == "same_rank":
        return _build_same_rank_tickets(fronts, backs, ticket_count=int(ticket_count))
    if strategy_name == "repeat_back1":
        return _build_repeat_back1_tickets(fronts, backs, ticket_count=int(ticket_count))
    if strategy_name == "repeat_front1":
        return _build_repeat_front1_tickets(fronts, backs, ticket_count=int(ticket_count))
    if strategy_name == "front_map":
        return _build_front_map_tickets(
            fronts,
            backs,
            ticket_count=int(ticket_count),
            front_rank_map=list(front_rank_map or []),
        )
    if strategy_name == "grid":
        return _build_grid_tickets(
            fronts,
            backs,
            ticket_count=int(ticket_count),
            grid_front_count=int(grid_front_count),
            grid_back_count=int(grid_back_count),
            grid_order=str(grid_order),
        )
    if strategy_name == "joint_top":
        return _build_joint_top_tickets(
            fronts,
            backs,
            ticket_count=int(ticket_count),
            score_back_weight=float(score_back_weight),
            rank_penalty=float(rank_penalty),
            front_cap=None if front_cap is None else int(front_cap),
            back_cap=None if back_cap is None else int(back_cap),
            front_number_penalty=float(front_number_penalty),
            back_number_penalty=float(back_number_penalty),
        )
    raise ValueError(f"unknown full-ticket strategy: {strategy_name}")
