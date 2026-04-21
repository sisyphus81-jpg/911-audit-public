from __future__ import annotations

from collections import defaultdict


ALL_BACK_NUMBERS: tuple[int, ...] = tuple(range(1, 13))


def build_ewma_number_weights(
    history_pairs: list[tuple[int, int]],
    window: int,
    decay: float,
) -> dict[int, float]:
    weights = {number: 0.0 for number in ALL_BACK_NUMBERS}
    if not history_pairs:
        return weights

    start = max(0, len(history_pairs) - max(1, int(window)))
    truncated = history_pairs[start:]
    total = len(truncated)

    for index, pair in enumerate(truncated):
        age = total - index
        weight = 2.718281828459045 ** (-float(decay) * age)
        for number in pair:
            weights[number] += weight
    return weights


def build_gap_hazard_stats(
    history_pairs: list[tuple[int, int]],
    max_gap: int,
) -> tuple[dict[int, int], dict[int, int], dict[int, int | None]]:
    capped_max_gap = max(1, int(max_gap))
    exposures: dict[int, int] = defaultdict(int)
    hits: dict[int, int] = defaultdict(int)
    gaps: dict[int, int | None] = {number: None for number in ALL_BACK_NUMBERS}

    for pair in history_pairs:
        pair_set = set(pair)

        for number in ALL_BACK_NUMBERS:
            current_gap = gaps[number]
            if current_gap is not None:
                capped_gap = min(current_gap, capped_max_gap)
                exposures[capped_gap] += 1
                if number in pair_set:
                    hits[capped_gap] += 1

        for number in ALL_BACK_NUMBERS:
            if number in pair_set:
                gaps[number] = 0
            elif gaps[number] is not None:
                gaps[number] += 1

    return dict(exposures), dict(hits), gaps
