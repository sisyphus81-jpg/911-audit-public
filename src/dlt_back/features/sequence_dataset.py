from __future__ import annotations

import numpy as np

from ..features.ml_matrix import PAIR_TO_INDEX
from ..types import BackDraw


def build_back_sequence_rows(
    draws: list[BackDraw],
    *,
    sequence_length: int,
) -> tuple[np.ndarray, np.ndarray, list[int]]:
    if len(draws) <= sequence_length:
        return (
            np.empty((0, sequence_length, 12), dtype=np.float32),
            np.empty((0,), dtype=np.int64),
            [],
        )

    X_rows: list[np.ndarray] = []
    y_rows: list[int] = []
    target_indices: list[int] = []

    for target_index in range(sequence_length, len(draws)):
        history = draws[target_index - sequence_length : target_index]
        x = np.zeros((sequence_length, 12), dtype=np.float32)
        for step, draw in enumerate(history):
            first, second = draw.back_numbers
            x[step, first - 1] = 1.0
            x[step, second - 1] = 1.0
        X_rows.append(x)
        y_rows.append(PAIR_TO_INDEX[tuple(sorted(draws[target_index].back_numbers))])
        target_indices.append(target_index)

    return np.stack(X_rows), np.asarray(y_rows, dtype=np.int64), target_indices
