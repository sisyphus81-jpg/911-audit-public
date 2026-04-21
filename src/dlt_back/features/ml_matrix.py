from __future__ import annotations

from collections import Counter, deque
from datetime import date, timedelta

import numpy as np

from ..generate.topk_pairs import ALL_BACK_PAIRS
from ..types import BackDraw


PAIR_TO_INDEX = {pair: index for index, pair in enumerate(ALL_BACK_PAIRS)}
INDEX_TO_PAIR = {index: pair for pair, index in PAIR_TO_INDEX.items()}
ORDERED_BACK_PAIRS = tuple(
    (first, second)
    for first in range(1, 13)
    for second in range(1, 13)
    if first != second
)

DEFAULT_NUMBER_WINDOWS = (10, 30, 50, 100, 200)
DEFAULT_PAIR_WINDOWS = (30, 100)
CONTEXT_BALL_WINDOWS = (10, 30)
BALL_SET_IDS = (1, 2, 3)
MACHINE_SET_IDS = (1, 2, 3)


def build_xgb_feature_rows(
    draws: list[BackDraw],
    *,
    min_train_draws: int,
    number_windows: tuple[int, ...] = DEFAULT_NUMBER_WINDOWS,
    pair_windows: tuple[int, ...] = DEFAULT_PAIR_WINDOWS,
    include_context_features: bool = False,
    include_order_features: bool | None = None,
    include_external_metadata: bool | None = None,
) -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
    if len(draws) <= min_train_draws:
        return np.empty((0, 0)), np.empty((0,)), [], []

    number_windows = _normalize_windows(number_windows)
    pair_windows = _normalize_windows(pair_windows)
    use_order_features = include_context_features if include_order_features is None else bool(include_order_features)
    use_external_metadata = include_context_features if include_external_metadata is None else bool(include_external_metadata)
    feature_names = _build_feature_names(
        number_windows,
        pair_windows,
        use_order_features=use_order_features,
        use_external_metadata=use_external_metadata,
    )

    number_history = {number: deque() for number in range(1, 13)}
    pair_history = {pair: deque() for pair in ALL_BACK_PAIRS}
    last_seen = {number: None for number in range(1, 13)}

    features: list[list[float]] = []
    labels: list[int] = []
    issue_ids: list[str] = []

    for index, draw in enumerate(draws):
        pair = tuple(sorted(draw.back_numbers))
        pair_index = PAIR_TO_INDEX[pair]

        if index >= min_train_draws:
            features.append(
                _build_feature_row(
                    row_index=index,
                    draw_date=draw.draw_date,
                    number_windows=number_windows,
                    pair_windows=pair_windows,
                    number_history=number_history,
                    last_seen=last_seen,
                    pair_history=pair_history,
                    recent_draws=draws[max(0, index - max(CONTEXT_BALL_WINDOWS)) : index],
                    use_order_features=use_order_features,
                    use_external_metadata=use_external_metadata,
                )
            )
            labels.append(pair_index)
            issue_ids.append(draw.issue_id)

        _update_histories(index, pair, number_history, last_seen, pair_history)

    return (
        np.asarray(features, dtype=np.float32),
        np.asarray(labels, dtype=np.int32),
        issue_ids,
        feature_names,
    )


def build_next_feature_row(
    draws: list[BackDraw],
    *,
    number_windows: tuple[int, ...] = DEFAULT_NUMBER_WINDOWS,
    pair_windows: tuple[int, ...] = DEFAULT_PAIR_WINDOWS,
    include_context_features: bool = False,
    include_order_features: bool | None = None,
    include_external_metadata: bool | None = None,
) -> tuple[np.ndarray, list[str], str]:
    if not draws:
        raise ValueError("build_next_feature_row requires at least one draw")

    number_windows = _normalize_windows(number_windows)
    pair_windows = _normalize_windows(pair_windows)
    use_order_features = include_context_features if include_order_features is None else bool(include_order_features)
    use_external_metadata = include_context_features if include_external_metadata is None else bool(include_external_metadata)
    feature_names = _build_feature_names(
        number_windows,
        pair_windows,
        use_order_features=use_order_features,
        use_external_metadata=use_external_metadata,
    )

    number_history = {number: deque() for number in range(1, 13)}
    pair_history = {pair: deque() for pair in ALL_BACK_PAIRS}
    last_seen = {number: None for number in range(1, 13)}

    for index, draw in enumerate(draws):
        pair = tuple(sorted(draw.back_numbers))
        _update_histories(index, pair, number_history, last_seen, pair_history)

    next_draw_date = estimate_next_draw_date(draws).isoformat()
    row = _build_feature_row(
        row_index=len(draws),
        draw_date=next_draw_date,
        number_windows=number_windows,
        pair_windows=pair_windows,
        number_history=number_history,
        last_seen=last_seen,
        pair_history=pair_history,
        recent_draws=draws[max(0, len(draws) - max(CONTEXT_BALL_WINDOWS)) :],
        use_order_features=use_order_features,
        use_external_metadata=use_external_metadata,
    )
    return np.asarray(row, dtype=np.float32), feature_names, next_draw_date


def estimate_next_draw_date(draws: list[BackDraw]) -> date:
    if not draws:
        raise ValueError("estimate_next_draw_date requires at least one draw")

    recent_dates = [date.fromisoformat(draw.draw_date) for draw in draws[-30:]]
    last_date = recent_dates[-1]
    if len(recent_dates) == 1:
        return last_date + timedelta(days=2)

    weekday_counts = Counter(item.weekday() for item in recent_dates)
    target_weekdays = {weekday for weekday, _count in weekday_counts.most_common(min(3, len(weekday_counts)))}
    distances = sorted(distance for distance in (((weekday - last_date.weekday()) % 7) for weekday in target_weekdays) if distance > 0)
    if distances:
        return last_date + timedelta(days=distances[0])

    gaps = [(recent_dates[index] - recent_dates[index - 1]).days for index in range(1, len(recent_dates))]
    positive_gaps = [gap for gap in gaps if gap > 0]
    fallback_gap = max(1, int(round(float(np.median(positive_gaps))))) if positive_gaps else 2
    return last_date + timedelta(days=fallback_gap)


def _normalize_windows(windows: tuple[int, ...]) -> tuple[int, ...]:
    return tuple(sorted(set(int(item) for item in windows)))


def _build_feature_names(
    number_windows: tuple[int, ...],
    pair_windows: tuple[int, ...],
    *,
    use_order_features: bool,
    use_external_metadata: bool,
) -> list[str]:
    feature_names: list[str] = []
    feature_names.extend(f"num_freq_w{window}_{number:02d}" for window in number_windows for number in range(1, 13))
    feature_names.extend(f"num_gap_{number:02d}" for number in range(1, 13))
    feature_names.extend(
        f"pair_freq_w{window}_{first:02d}_{second:02d}"
        for window in pair_windows
        for first, second in ALL_BACK_PAIRS
    )
    feature_names.extend(["month", "day_of_week", "day_of_year"])
    if use_order_features:
        feature_names.extend(f"lag1_front_sorted_{index}" for index in range(1, 6))
        feature_names.extend(f"lag1_front_order_{index}" for index in range(1, 6))
        feature_names.extend(f"lag1_back_order_{index}" for index in range(1, 3))
        feature_names.extend(
            [
                "lag1_has_true_front_order",
                "lag1_has_true_back_order",
                "lag1_has_true_order",
                "lag1_front_sum",
                "lag1_front_span",
                "lag1_front_odd_ratio",
                "recent_true_front_order_rate_w10",
                "recent_true_back_order_rate_w10",
                "recent_true_front_order_rate_w30",
                "recent_true_back_order_rate_w30",
            ]
        )
        feature_names.extend(
            f"back_pos1_freq_w{window}_{number:02d}"
            for window in CONTEXT_BALL_WINDOWS
            for number in range(1, 13)
        )
        feature_names.extend(
            f"back_pos2_freq_w{window}_{number:02d}"
            for window in CONTEXT_BALL_WINDOWS
            for number in range(1, 13)
        )
        feature_names.extend(
            f"back_ordered_pair_freq_w{window}_{first:02d}_{second:02d}"
            for window in CONTEXT_BALL_WINDOWS
            for first, second in ORDERED_BACK_PAIRS
        )
    if use_external_metadata:
        feature_names.extend(
            [
                "lag1_sales_log",
                "lag1_pool_log",
                "lag1_sales_missing",
                "lag1_pool_missing",
                "lag1_machine_model_known",
            ]
        )
        feature_names.extend(f"lag1_ball_set_{ball_set_id}" for ball_set_id in BALL_SET_IDS)
        feature_names.append("lag1_ball_set_unknown")
        feature_names.extend(f"lag1_machine_set_{machine_set_id}" for machine_set_id in MACHINE_SET_IDS)
        feature_names.append("lag1_machine_set_unknown")
        feature_names.extend(
            f"ball_set_freq_w{window}_{ball_set_id}"
            for window in CONTEXT_BALL_WINDOWS
            for ball_set_id in BALL_SET_IDS
        )
        feature_names.extend(
            f"ball_set_freq_w{window}_unknown"
            for window in CONTEXT_BALL_WINDOWS
        )
        feature_names.extend(
            f"machine_set_freq_w{window}_{machine_set_id}"
            for window in CONTEXT_BALL_WINDOWS
            for machine_set_id in MACHINE_SET_IDS
        )
        feature_names.extend(
            f"machine_set_freq_w{window}_unknown"
            for window in CONTEXT_BALL_WINDOWS
        )
    return feature_names


def _build_feature_row(
    *,
    row_index: int,
    draw_date: str,
    number_windows: tuple[int, ...],
    pair_windows: tuple[int, ...],
    number_history: dict[int, deque[int]],
    last_seen: dict[int, int | None],
    pair_history: dict[tuple[int, int], deque[int]],
    recent_draws: list[BackDraw],
    use_order_features: bool,
    use_external_metadata: bool,
) -> list[float]:
    row: list[float] = []

    for window in number_windows:
        denominator = max(1, window)
        for number in range(1, 13):
            hits = sum(1 for hit_index in number_history[number] if row_index - hit_index <= window)
            row.append(hits / denominator)

    for number in range(1, 13):
        seen_index = last_seen[number]
        if seen_index is None:
            row.append(float(min(row_index, 999)))
        else:
            row.append(float(row_index - seen_index))

    for window in pair_windows:
        denominator = max(1, window)
        for candidate in ALL_BACK_PAIRS:
            hits = sum(1 for hit_index in pair_history[candidate] if row_index - hit_index <= window)
            row.append(hits / denominator)

    year, month, day = (int(part) for part in draw_date.split("-"))
    day_of_year = draw_date_to_day_of_year(year, month, day)
    day_of_week = draw_date_to_day_of_week(year, month, day)
    row.extend([month / 12.0, day_of_week / 6.0, day_of_year / 366.0])
    if use_order_features or use_external_metadata:
        _append_context_features(
            row,
            recent_draws,
            use_order_features=use_order_features,
            use_external_metadata=use_external_metadata,
        )
    return row


def _update_histories(
    index: int,
    pair: tuple[int, int],
    number_history: dict[int, deque[int]],
    last_seen: dict[int, int | None],
    pair_history: dict[tuple[int, int], deque[int]],
) -> None:
    for number in pair:
        number_history[number].append(index)
        last_seen[number] = index
    pair_history[pair].append(index)


def draw_date_to_day_of_week(year: int, month: int, day: int) -> int:
    if month < 3:
        month += 12
        year -= 1
    k = year % 100
    j = year // 100
    h = (day + (13 * (month + 1)) // 5 + k + k // 4 + j // 4 + 5 * j) % 7
    return int((h + 5) % 7)


def draw_date_to_day_of_year(year: int, month: int, day: int) -> int:
    month_days = [31, 28 + int(is_leap_year(year)), 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
    return sum(month_days[: month - 1]) + day


def is_leap_year(year: int) -> bool:
    return year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)


def _append_context_features(
    row: list[float],
    recent_draws: list[BackDraw],
    *,
    use_order_features: bool,
    use_external_metadata: bool,
) -> None:
    previous_draw = recent_draws[-1] if recent_draws else None

    front_sorted = previous_draw.front_numbers if previous_draw and len(previous_draw.front_numbers) == 5 else ()
    front_order = previous_draw.front_order if previous_draw and len(previous_draw.front_order) == 5 else ()
    back_order = previous_draw.back_order if previous_draw and len(previous_draw.back_order) == 2 else ()

    if use_order_features:
        row.extend(_normalized_sequence(front_sorted, expected_len=5, scale=35.0))
        row.extend(_normalized_sequence(front_order, expected_len=5, scale=35.0))
        row.extend(_normalized_sequence(back_order, expected_len=2, scale=12.0))

        has_true_front_order = 1.0 if previous_draw and previous_draw.has_true_front_order else 0.0
        has_true_back_order = 1.0 if previous_draw and previous_draw.has_true_back_order else 0.0
        has_true_order = 1.0 if previous_draw and previous_draw.has_true_order else 0.0
        row.extend([has_true_front_order, has_true_back_order, has_true_order])

        front_sum = (sum(front_sorted) / 175.0) if front_sorted else 0.0
        front_span = ((max(front_sorted) - min(front_sorted)) / 34.0) if front_sorted else 0.0
        front_odd_ratio = (sum(1 for value in front_sorted if value % 2 == 1) / 5.0) if front_sorted else 0.0
        row.extend([front_sum, front_span, front_odd_ratio])

        for window in CONTEXT_BALL_WINDOWS:
            tail = recent_draws[-max(1, window) :]
            denominator = float(max(1, len(tail)))
            row.extend(
                [
                    sum(1 for draw in tail if draw.has_true_front_order) / denominator,
                    sum(1 for draw in tail if draw.has_true_back_order) / denominator,
                ]
            )

        for window in CONTEXT_BALL_WINDOWS:
            tail = recent_draws[-max(1, window) :]
            valid_back_orders = [
                draw.back_order
                for draw in tail
                if draw.has_true_back_order and len(draw.back_order) == 2
            ]
            denominator = float(max(1, len(valid_back_orders)))

            pos1_counts = {number: 0 for number in range(1, 13)}
            pos2_counts = {number: 0 for number in range(1, 13)}
            ordered_pair_counts = {pair: 0 for pair in ORDERED_BACK_PAIRS}

            for back_order_values in valid_back_orders:
                first = int(back_order_values[0])
                second = int(back_order_values[1])
                if 1 <= first <= 12:
                    pos1_counts[first] += 1
                if 1 <= second <= 12:
                    pos2_counts[second] += 1
                if first != second and (first, second) in ordered_pair_counts:
                    ordered_pair_counts[(first, second)] += 1

            row.extend(pos1_counts[number] / denominator for number in range(1, 13))
            row.extend(pos2_counts[number] / denominator for number in range(1, 13))
            row.extend(ordered_pair_counts[pair] / denominator for pair in ORDERED_BACK_PAIRS)

    if use_external_metadata:
        sales_amount = previous_draw.sales_amount if previous_draw else None
        pool_amount = previous_draw.pool_amount if previous_draw else None
        row.extend(
            [
                _log_feature(sales_amount, scale=25.0),
                _log_feature(pool_amount, scale=25.0),
                1.0 if sales_amount is None else 0.0,
                1.0 if pool_amount is None else 0.0,
            ]
        )

        machine_model = previous_draw.machine_model if previous_draw else None
        row.extend(
            [
                1.0 if machine_model else 0.0,
            ]
        )

        lag1_ball_set = previous_draw.ball_set_id if previous_draw else None
        row.extend(_ball_set_one_hot(lag1_ball_set))
        lag1_machine_set = previous_draw.machine_set_id if previous_draw else None
        row.extend(_machine_set_one_hot(lag1_machine_set))

        for window in CONTEXT_BALL_WINDOWS:
            tail = recent_draws[-max(1, window) :]
            ball_set_counts = {ball_set_id: 0 for ball_set_id in BALL_SET_IDS}
            machine_set_counts = {machine_set_id: 0 for machine_set_id in MACHINE_SET_IDS}
            unknown_count = 0
            machine_unknown_count = 0
            for draw in tail:
                if draw.ball_set_id in BALL_SET_IDS:
                    ball_set_counts[int(draw.ball_set_id)] += 1
                else:
                    unknown_count += 1
                if draw.machine_set_id in MACHINE_SET_IDS:
                    machine_set_counts[int(draw.machine_set_id)] += 1
                else:
                    machine_unknown_count += 1
            denominator = float(max(1, len(tail)))
            row.extend(ball_set_counts[ball_set_id] / denominator for ball_set_id in BALL_SET_IDS)
            row.append(unknown_count / denominator)
            row.extend(machine_set_counts[machine_set_id] / denominator for machine_set_id in MACHINE_SET_IDS)
            row.append(machine_unknown_count / denominator)


def _normalized_sequence(
    values: tuple[int, ...],
    *,
    expected_len: int,
    scale: float,
) -> list[float]:
    normalized = [0.0] * expected_len
    if len(values) != expected_len:
        return normalized
    for index, value in enumerate(values):
        normalized[index] = float(value) / float(scale)
    return normalized


def _log_feature(value: float | None, *, scale: float) -> float:
    if value is None or value <= 0:
        return 0.0
    return float(np.log1p(value) / scale)


def _ball_set_one_hot(ball_set_id: int | None) -> list[float]:
    encoded = [0.0 for _ in range(len(BALL_SET_IDS) + 1)]
    if ball_set_id in BALL_SET_IDS:
        encoded[BALL_SET_IDS.index(int(ball_set_id))] = 1.0
    else:
        encoded[-1] = 1.0
    return encoded


def _machine_set_one_hot(machine_set_id: int | None) -> list[float]:
    encoded = [0.0 for _ in range(len(MACHINE_SET_IDS) + 1)]
    if machine_set_id in MACHINE_SET_IDS:
        encoded[MACHINE_SET_IDS.index(int(machine_set_id))] = 1.0
    else:
        encoded[-1] = 1.0
    return encoded
