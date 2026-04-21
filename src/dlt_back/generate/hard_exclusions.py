from __future__ import annotations

from collections import Counter
from functools import lru_cache
from itertools import combinations

from ..types import Front, Pair


def normalize_pair(pair: tuple[int, int] | list[int]) -> Pair:
    first, second = sorted(int(item) for item in pair)
    return (first, second)


def normalize_front(front: tuple[int, int, int, int, int] | list[int]) -> Front:
    return tuple(sorted(int(item) for item in front))  # type: ignore[return-value]


def coerce_pair_set(values: object) -> set[Pair]:
    normalized: set[Pair] = set()
    if values is None:
        return normalized
    for item in values:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            continue
        normalized.add(normalize_pair(item))
    return normalized


def coerce_front_set(values: object) -> set[Front]:
    normalized: set[Front] = set()
    if values is None:
        return normalized
    for item in values:
        if not isinstance(item, (list, tuple)) or len(item) != 5:
            continue
        normalized.add(normalize_front(item))
    return normalized


def serialize_pairs(pairs: set[Pair] | tuple[Pair, ...] | list[Pair]) -> list[list[int]]:
    return [list(pair) for pair in sorted(normalize_pair(pair) for pair in pairs)]


def serialize_fronts(
    fronts: set[Front] | tuple[Front, ...] | list[Front],
    *,
    limit: int | None = None,
) -> list[list[int]]:
    ranked = [list(front) for front in sorted(normalize_front(front) for front in fronts)]
    if limit is None:
        return ranked
    return ranked[: max(0, int(limit))]


def all_four_or_more_consecutive_fronts() -> set[Front]:
    excluded: set[Front] = set()
    for start in range(1, 32):
        run = (start, start + 1, start + 2, start + 3)
        for extra in range(1, 36):
            if extra in run:
                continue
            excluded.add(tuple(sorted((*run, extra))))  # type: ignore[arg-type]
    return excluded


def tail_digit_longest_run(front: Front) -> int:
    digits = sorted(set(int(number) % 10 for number in front))
    if not digits:
        return 0
    best = 1
    current = 1
    for first, second in zip(digits, digits[1:]):
        if second == first + 1:
            current += 1
            if current > best:
                best = current
        else:
            current = 1
    return best


def has_four_or_more_consecutive_front(front: Front) -> bool:
    normalized = normalize_front(front)
    current = 1
    for left, right in zip(normalized, normalized[1:]):
        if int(right) == int(left) + 1:
            current += 1
            if current >= 4:
                return True
        else:
            current = 1
    return False


def has_tail_digit_five_consecutive_front(front: Front) -> bool:
    return tail_digit_longest_run(normalize_front(front)) >= 5


def structural_front_risk_tags(front: Front) -> tuple[str, ...]:
    normalized = normalize_front(front)
    tags: list[str] = []
    if has_four_or_more_consecutive_front(normalized):
        tags.append("front_four_or_more_consecutive")
    if has_tail_digit_five_consecutive_front(normalized):
        tags.append("front_tail_digit_five_consecutive")
    return tuple(tags)


@lru_cache(maxsize=1)
def all_tail_digit_five_consecutive_fronts() -> tuple[Front, ...]:
    excluded: list[Front] = []
    for front in combinations(range(1, 36), 5):
        normalized = normalize_front(front)
        if has_tail_digit_five_consecutive_front(normalized):
            excluded.append(normalized)
    return tuple(excluded)


@lru_cache(maxsize=1)
def structural_front_hard_exclusions() -> tuple[Front, ...]:
    return ()


def least_frequent_back_pair(history_pairs: list[Pair] | tuple[Pair, ...]) -> Pair | None:
    if not history_pairs:
        return None

    counts: Counter[Pair] = Counter(normalize_pair(pair) for pair in history_pairs)
    best_pair: Pair | None = None
    best_count: int | None = None
    for first in range(1, 13):
        for second in range(first + 1, 13):
            pair = (first, second)
            count = int(counts.get(pair, 0))
            if best_count is None or count < best_count or (count == best_count and pair < best_pair):
                best_pair = pair
                best_count = count
    return best_pair


def build_back_hard_exclusions(history_pairs: list[Pair] | tuple[Pair, ...]) -> set[Pair]:
    least_pair = least_frequent_back_pair(history_pairs)
    if least_pair is None:
        return set()
    return {least_pair}


def build_front_hard_exclusions(
    history_fronts: list[Front] | tuple[Front, ...],
    *,
    include_history_fronts: bool = False,
) -> set[Front]:
    excluded = set(structural_front_hard_exclusions())
    if not bool(include_history_fronts):
        return excluded
    for front in history_fronts:
        if len(front) != 5:
            continue
        excluded.add(normalize_front(front))
    return excluded
