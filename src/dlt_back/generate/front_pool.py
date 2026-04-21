from __future__ import annotations

from itertools import combinations
from math import comb

from ..types import Front, FrontScore


ALL_FRONT_NUMBERS: tuple[int, ...] = tuple(range(1, 36))


def normalize_front_number_scores(raw_scores: dict[int, float]) -> dict[int, float]:
    total = sum(max(float(score), 0.0) for score in raw_scores.values())
    if total <= 0:
        equal = 1.0 / len(ALL_FRONT_NUMBERS)
        return {number: equal for number in ALL_FRONT_NUMBERS}
    return {
        number: max(float(raw_scores.get(number, 0.0)), 0.0) / total
        for number in ALL_FRONT_NUMBERS
    }


def _normalize_excluded_fronts(
    excluded_fronts: set[Front] | tuple[Front, ...] | list[Front] | None,
) -> set[Front]:
    if not excluded_fronts:
        return set()
    return {tuple(sorted(int(number) for number in front)) for front in excluded_fronts}


def normalize_front_scores(
    raw_scores: dict[Front, float],
    *,
    excluded_fronts: set[Front] | tuple[Front, ...] | list[Front] | None = None,
) -> dict[Front, float]:
    excluded = _normalize_excluded_fronts(excluded_fronts)
    allowed_fronts = [front for front in raw_scores if front not in excluded]
    total = sum(max(float(raw_scores.get(front, 0.0)), 0.0) for front in allowed_fronts)
    if total <= 0:
        equal = 1.0 / max(1, len(allowed_fronts))
        return {
            front: (0.0 if front in excluded else equal)
            for front in raw_scores
        }
    return {
        front: (0.0 if front in excluded else max(float(raw_scores.get(front, 0.0)), 0.0) / total)
        for front in raw_scores
    }


def front_scores_from_number_weights(
    number_scores: dict[int, float],
    *,
    topk: int,
    number_pool_size: int,
    excluded_fronts: set[Front] | tuple[Front, ...] | list[Front] | None = None,
) -> dict[Front, float]:
    excluded = _normalize_excluded_fronts(excluded_fronts)
    ranked_numbers = [
        number
        for number, _score in sorted(
            number_scores.items(),
            key=lambda item: (-float(item[1]), int(item[0])),
        )
    ]
    candidate_count = max(5, int(number_pool_size))
    candidate_count = min(candidate_count, len(ranked_numbers))
    while candidate_count < len(ranked_numbers) and comb(candidate_count, 5) < max(1, int(topk)):
        candidate_count += 1

    raw_scores: dict[Front, float] = {}
    required_fronts = max(1, int(topk))
    while True:
        candidate_numbers = ranked_numbers[:candidate_count]
        raw_scores = {}
        for front in combinations(candidate_numbers, 5):
            score = 1.0
            for number in front:
                score *= max(float(number_scores.get(number, 0.0)), 1e-12)
            raw_scores[tuple(sorted(front))] = score
        allowed_count = sum(1 for front in raw_scores if front not in excluded)
        if allowed_count >= required_fronts or candidate_count >= len(ranked_numbers):
            break
        candidate_count += 1

    return normalize_front_scores(raw_scores, excluded_fronts=excluded)


def topk_front_scores(
    front_scores: dict[Front, float],
    k: int,
    *,
    excluded_fronts: set[Front] | tuple[Front, ...] | list[Front] | None = None,
) -> tuple[FrontScore, ...]:
    topk = max(1, int(k))
    excluded = _normalize_excluded_fronts(excluded_fronts)
    ranked = sorted(
        (
            (front, float(front_scores.get(front, 0.0)))
            for front in front_scores
            if front not in excluded
        ),
        key=lambda item: (-float(item[1]), item[0]),
    )
    return tuple(FrontScore(front=front, score=score) for front, score in ranked[:topk])
