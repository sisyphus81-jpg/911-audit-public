from __future__ import annotations

from itertools import combinations

import numpy as np

from ..generate.topk_pairs import ALL_BACK_PAIRS
from ..types import Package88Plan

ALL_BACK_TRIPLES: tuple[tuple[int, int, int], ...] = tuple(combinations(range(1, 13), 3))


def build_random_package88_plan(
    *,
    rng: np.random.Generator,
    singles_count: int = 5,
    exclude_pair7_from_singles: bool = True,
) -> Package88Plan:
    pair_7p2 = tuple(sorted(ALL_BACK_PAIRS[int(rng.integers(0, len(ALL_BACK_PAIRS)))]))
    numbers_6p3 = tuple(sorted(ALL_BACK_TRIPLES[int(rng.integers(0, len(ALL_BACK_TRIPLES)))]))

    available_pairs = [pair for pair in ALL_BACK_PAIRS if not (exclude_pair7_from_singles and pair == pair_7p2)]
    selected_indices = rng.choice(len(available_pairs), size=max(1, int(singles_count)), replace=False)
    singles = tuple(tuple(sorted(available_pairs[int(index)])) for index in selected_indices.tolist())

    return Package88Plan(
        pair_7p2=pair_7p2,
        numbers_6p3=numbers_6p3,
        singles_5pairs=singles,
        meta={
            "source_model": "random88",
            "singles_count": max(1, int(singles_count)),
            "exclude_pair7_from_singles": bool(exclude_pair7_from_singles),
        },
    )


def random88_expected_wbhr() -> float:
    return 1.0 / 6.0


def sample_random88_scores(
    *,
    sample_size: int,
    rng: np.random.Generator,
) -> np.ndarray:
    if sample_size <= 0:
        return np.zeros(0, dtype=float)

    pair7_category = rng.choice(3, size=sample_size, p=np.asarray([45.0, 20.0, 1.0]) / 66.0)
    pair7_scores = np.choose(pair7_category, [0.0, 0.5, 1.0]).astype(float)

    triple_category = rng.choice(3, size=sample_size, p=np.asarray([120.0, 90.0, 10.0]) / 220.0)
    triple_scores = np.choose(triple_category, [0.0, 1.0, 2.0]).astype(float)

    singles_scores = np.zeros(sample_size, dtype=float)
    population_by_category = {
        0: np.asarray([1, 20, 44], dtype=np.int64),
        1: np.asarray([1, 19, 45], dtype=np.int64),
        2: np.asarray([0, 20, 45], dtype=np.int64),
    }
    for category, population in population_by_category.items():
        mask = pair7_category == category
        count = int(mask.sum())
        if count <= 0:
            continue
        sampled = rng.multivariate_hypergeometric(population, 5, size=count)
        singles_scores[mask] = sampled[:, 0] + sampled[:, 1] * 0.5

    return (21.0 * pair7_scores + 6.0 * triple_scores + singles_scores) / 44.0


def monte_carlo_random88_pvalue(
    observed_score: float,
    *,
    sample_size: int,
    runs: int,
    seed: int,
) -> float:
    if sample_size <= 0:
        return 1.0

    rng = np.random.default_rng(seed)
    wins = 0
    for _ in range(max(1, int(runs))):
        mean_score = float(sample_random88_scores(sample_size=sample_size, rng=rng).mean())
        if mean_score >= float(observed_score):
            wins += 1
    return wins / max(1, int(runs))
