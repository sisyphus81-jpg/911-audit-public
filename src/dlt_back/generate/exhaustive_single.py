from __future__ import annotations

import math
from functools import lru_cache
from itertools import combinations

import numpy as np

from ..types import Front, FullTicket, ModelPrediction, Pair, FrontPrediction
from .hard_exclusions import normalize_front, normalize_pair, structural_front_hard_exclusions
from .topk_pairs import ALL_BACK_PAIRS


FRONT_SPACE_SIZE = math.comb(35, 5)
FULL_TICKET_SPACE_SIZE = FRONT_SPACE_SIZE * len(ALL_BACK_PAIRS)
EPS = 1e-15


def _tail_digit_mask(numbers: tuple[int, ...] | list[int]) -> int:
    mask = 0
    for number in numbers:
        mask |= 1 << (int(number) % 10)
    return mask


def _has_tail_digit_run(mask: int) -> bool:
    return bool(mask & (mask << 1))


def front_lex_rank(front: Front) -> int:
    normalized = normalize_front(front)
    rank = 0
    prev = 0
    n = 35
    k = 5
    for index, number in enumerate(normalized):
        for candidate in range(prev + 1, int(number)):
            rank += math.comb(n - candidate, k - index - 1)
        prev = int(number)
    return rank


@lru_cache(maxsize=1)
def all_front_space_numbers() -> np.ndarray:
    return np.array(list(combinations(range(1, 36), 5)), dtype=np.int16)


@lru_cache(maxsize=1)
def static_front_valid_mask() -> np.ndarray:
    mask = np.ones(FRONT_SPACE_SIZE, dtype=bool)
    for front in structural_front_hard_exclusions():
        mask[front_lex_rank(front)] = False
    return mask


@lru_cache(maxsize=1)
def static_front_excluded_count() -> int:
    return int((~static_front_valid_mask()).sum())


@lru_cache(maxsize=1)
def front_tail_masks() -> np.ndarray:
    front_numbers = all_front_space_numbers()
    masks = np.zeros(len(front_numbers), dtype=np.uint16)
    for column in range(front_numbers.shape[1]):
        masks |= np.left_shift(1, np.mod(front_numbers[:, column], 10).astype(np.uint16))
    return masks


@lru_cache(maxsize=1)
def front_tail_mask_groups() -> tuple[tuple[int, np.ndarray], ...]:
    masks = front_tail_masks()
    unique_masks = np.unique(masks)
    groups: list[tuple[int, np.ndarray]] = []
    for mask in unique_masks.tolist():
        groups.append((int(mask), np.flatnonzero(masks == mask)))
    return tuple(groups)


def _history_front_exclusion_count(
    history_fronts: list[Front] | tuple[Front, ...],
    *,
    include_history_fronts: bool,
) -> int:
    if not bool(include_history_fronts):
        return 0
    normalized = {
        normalize_front(front)
        for front in history_fronts
        if isinstance(front, tuple) and len(front) == 5
    }
    return len(normalized)


def build_front_valid_mask(
    history_fronts: list[Front] | tuple[Front, ...],
    *,
    include_history_fronts: bool = False,
) -> np.ndarray:
    mask = static_front_valid_mask().copy()
    if not bool(include_history_fronts):
        return mask
    for front in history_fronts:
        if not isinstance(front, tuple) or len(front) != 5:
            continue
        mask[front_lex_rank(front)] = False
    return mask


def _parse_excluded_pairs(back_prediction: ModelPrediction) -> set[Pair]:
    raw_pairs = back_prediction.meta.get("hard_excluded_pairs", [])
    excluded: set[Pair] = set()
    for item in raw_pairs:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            continue
        excluded.add(normalize_pair(item))
    return excluded


def build_exhaustive_single_ticket(
    front_prediction: FrontPrediction,
    back_prediction: ModelPrediction,
    *,
    history_fronts: list[Front] | tuple[Front, ...],
    front_valid_mask: np.ndarray | None = None,
    back_weight: float,
    require_combined_tail_digit_run: bool,
    include_history_fronts: bool = False,
) -> tuple[FullTicket, dict[str, object]]:
    front_numbers = all_front_space_numbers()
    base_valid = (
        np.array(front_valid_mask, copy=True)
        if front_valid_mask is not None
        else build_front_valid_mask(history_fronts, include_history_fronts=include_history_fronts)
    )

    number_score_vector = np.array(
        [max(float(front_prediction.number_scores.get(number, 0.0)), EPS) for number in range(1, 36)],
        dtype=np.float64,
    )
    front_log_scores = np.log(number_score_vector[front_numbers - 1]).sum(axis=1)
    front_log_scores = np.where(base_valid, front_log_scores, -np.inf)

    if not np.isfinite(front_log_scores).any():
        raise ValueError("full-space front scores are empty after exclusions")

    excluded_pairs = _parse_excluded_pairs(back_prediction)

    best_total_score = -np.inf
    best_front_index = -1
    best_back_pair: Pair | None = None
    best_front_score = -np.inf
    best_back_score = 0.0

    if not bool(require_combined_tail_digit_run):
        ordered_front_indices = np.argsort(front_log_scores)[::-1]
        ordered_front_indices = ordered_front_indices[np.isfinite(front_log_scores[ordered_front_indices])]
        if ordered_front_indices.size <= 0:
            raise ValueError("full-space ordered fronts are empty after exclusions")
        best_front_by_tail_mask: tuple[tuple[int, float, int], ...] = ()
    else:
        best_front_rows: list[tuple[int, float, int]] = []
        for tail_mask, indices in front_tail_mask_groups():
            candidate_scores = front_log_scores[indices]
            local_offset = int(np.argmax(candidate_scores))
            score = float(candidate_scores[local_offset])
            if not np.isfinite(score):
                continue
            best_front_rows.append((int(tail_mask), score, int(indices[local_offset])))
        if not best_front_rows:
            raise ValueError("full-space tail-mask groups are empty after exclusions")
        ordered_front_indices = np.array([], dtype=np.int64)
        best_front_by_tail_mask = tuple(best_front_rows)

    for pair_index, pair in enumerate(ALL_BACK_PAIRS):
        normalized_pair = normalize_pair(pair)
        if normalized_pair in excluded_pairs:
            continue

        back_score = max(float(back_prediction.pair_scores.get(normalized_pair, 0.0)), 0.0)
        if back_score <= 0:
            continue

        if not bool(require_combined_tail_digit_run):
            front_index = int(ordered_front_indices[0])
            front_score = float(front_log_scores[front_index])
        else:
            front_index = -1
            front_score = -np.inf
            pair_tail_mask = _tail_digit_mask(normalized_pair)
            for tail_mask, candidate_score, candidate_index in best_front_by_tail_mask:
                if not _has_tail_digit_run(int(tail_mask) | int(pair_tail_mask)):
                    continue
                if candidate_score > front_score:
                    front_index = int(candidate_index)
                    front_score = float(candidate_score)
            if front_index < 0 or not np.isfinite(front_score):
                continue

        total_score = front_score + float(back_weight) * math.log(max(back_score, EPS))
        if total_score > best_total_score:
            best_total_score = total_score
            best_front_index = front_index
            best_back_pair = normalized_pair
            best_front_score = front_score
            best_back_score = back_score

    if best_back_pair is None or best_front_index < 0:
        raise ValueError("full-space single ticket cannot find a valid ticket")

    chosen_front = tuple(int(number) for number in front_numbers[best_front_index].tolist())
    ticket = FullTicket(
        front_numbers=chosen_front,
        back_numbers=best_back_pair,
        front_rank=best_front_index + 1,
        back_rank=int(ALL_BACK_PAIRS.index(best_back_pair)) + 1,
    )
    meta = {
        "mode": "full_space",
        "front_space_size": int(FRONT_SPACE_SIZE),
        "back_space_size": int(len(ALL_BACK_PAIRS)),
        "ticket_space_size": int(FULL_TICKET_SPACE_SIZE),
        "front_static_excluded_count": int(static_front_excluded_count()),
        "front_history_excluded_count": int(
            _history_front_exclusion_count(
                history_fronts,
                include_history_fronts=include_history_fronts,
            )
        ),
        "include_history_fronts": bool(include_history_fronts),
        "require_combined_tail_digit_run": bool(require_combined_tail_digit_run),
        "chosen_front_score_log": round(float(best_front_score), 12),
        "chosen_back_score": round(float(best_back_score), 12),
        "chosen_total_score_log": round(float(best_total_score), 12),
    }
    return ticket, meta
