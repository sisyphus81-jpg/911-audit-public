from __future__ import annotations

from itertools import combinations

from ..types import PairScore


ALL_BACK_PAIRS: tuple[tuple[int, int], ...] = tuple(combinations(range(1, 13), 2))


def _normalize_excluded_pairs(
    excluded_pairs: set[tuple[int, int]] | tuple[tuple[int, int], ...] | list[tuple[int, int]] | None,
) -> set[tuple[int, int]]:
    if not excluded_pairs:
        return set()
    return {tuple(sorted((int(pair[0]), int(pair[1])))) for pair in excluded_pairs}


def normalize_pair_scores(
    raw_scores: dict[tuple[int, int], float],
    *,
    excluded_pairs: set[tuple[int, int]] | tuple[tuple[int, int], ...] | list[tuple[int, int]] | None = None,
) -> dict[tuple[int, int], float]:
    excluded = _normalize_excluded_pairs(excluded_pairs)
    allowed_pairs = [pair for pair in ALL_BACK_PAIRS if pair not in excluded]
    total = sum(max(float(raw_scores.get(pair, 0.0)), 0.0) for pair in allowed_pairs)
    if total <= 0:
        equal = 1.0 / max(1, len(allowed_pairs))
        return {
            pair: (0.0 if pair in excluded else equal)
            for pair in ALL_BACK_PAIRS
        }
    return {
        pair: (0.0 if pair in excluded else max(float(raw_scores.get(pair, 0.0)), 0.0) / total)
        for pair in ALL_BACK_PAIRS
    }


def pair_scores_from_number_weights(
    number_weights: dict[int, float],
    *,
    excluded_pairs: set[tuple[int, int]] | tuple[tuple[int, int], ...] | list[tuple[int, int]] | None = None,
) -> dict[tuple[int, int], float]:
    raw_scores = {
        pair: max(float(number_weights.get(pair[0], 0.0)), 0.0) * max(float(number_weights.get(pair[1], 0.0)), 0.0)
        for pair in ALL_BACK_PAIRS
    }
    return normalize_pair_scores(raw_scores, excluded_pairs=excluded_pairs)


def marginal_number_scores_from_pair_scores(
    pair_scores: dict[tuple[int, int], float],
) -> dict[int, float]:
    number_scores = {number: 0.0 for number in range(1, 13)}
    for (first, second), score in pair_scores.items():
        number_scores[first] += score
        number_scores[second] += score
    return number_scores


def topk_pair_scores(
    pair_scores: dict[tuple[int, int], float],
    k: int,
    *,
    excluded_pairs: set[tuple[int, int]] | tuple[tuple[int, int], ...] | list[tuple[int, int]] | None = None,
) -> tuple[PairScore, ...]:
    topk = max(1, int(k))
    excluded = _normalize_excluded_pairs(excluded_pairs)
    ranked = sorted(
        (
            (pair, float(pair_scores.get(pair, 0.0)))
            for pair in ALL_BACK_PAIRS
            if pair not in excluded
        ),
        key=lambda item: (-item[1], item[0]),
    )
    return tuple(PairScore(pair=pair, score=score) for pair, score in ranked[:topk])
