from __future__ import annotations

from ..generate.topk_pairs import ALL_BACK_PAIRS
from ..types import ModelPrediction, Pair


def single_pair_expected_score(
    pair: Pair,
    number_scores: dict[int, float],
) -> float:
    return (float(number_scores.get(pair[0], 0.0)) + float(number_scores.get(pair[1], 0.0))) / 2.0


def ranked_pairs_from_prediction(prediction: ModelPrediction) -> list[Pair]:
    if prediction.pair_scores:
        ranked = sorted(
            prediction.pair_scores.items(),
            key=lambda item: (-float(item[1]), item[0]),
        )
        return [tuple(sorted(pair)) for pair, _score in ranked]
    return [tuple(sorted(item.pair)) for item in prediction.topk_pairs]


def _candidate_rank_map(prediction: ModelPrediction) -> dict[Pair, int]:
    return {
        pair: index
        for index, pair in enumerate(ranked_pairs_from_prediction(prediction))
    }


def _pair_objective(
    pair: Pair,
    *,
    prediction: ModelPrediction,
    selected_number_counts: dict[int, int],
    coverage_bonus: float,
    number_weight: float,
    tail_bias: float,
    rank_map: dict[Pair, int],
    source_limit: int,
) -> float:
    pair_score = float(prediction.pair_scores.get(pair, 0.0))
    expected_score = single_pair_expected_score(pair, prediction.number_scores)
    coverage_gain = 0.0
    for number in pair:
        count = int(selected_number_counts.get(number, 0))
        base = float(prediction.number_scores.get(number, 0.0))
        if count <= 0:
            coverage_gain += base
        else:
            coverage_gain += base / float(count + 1)
    rank_index = int(rank_map.get(pair, source_limit))
    tail_score = max(0.0, float(rank_index) / max(1.0, float(source_limit)))
    return (
        pair_score
        + float(number_weight) * expected_score
        + float(coverage_bonus) * coverage_gain
        + float(tail_bias) * tail_score
    )


def _greedy_select(
    prediction: ModelPrediction,
    *,
    pool_size: int,
    candidates: list[Pair],
    locked_pairs: list[Pair] | None = None,
    coverage_bonus: float,
    number_weight: float,
    tail_bias: float,
    source_limit: int,
) -> list[Pair]:
    rank_map = _candidate_rank_map(prediction)
    selected: list[Pair] = []
    selected_set: set[Pair] = set()
    number_counts = {number: 0 for number in range(1, 13)}

    for pair in locked_pairs or []:
        normalized = tuple(sorted(pair))
        if normalized in selected_set:
            continue
        selected.append(normalized)
        selected_set.add(normalized)
        for number in normalized:
            number_counts[number] += 1
        if len(selected) >= max(1, int(pool_size)):
            return selected[: max(1, int(pool_size))]

    candidate_pool = [tuple(sorted(pair)) for pair in candidates]
    while len(selected) < max(1, int(pool_size)):
        best_pair = None
        best_score = None
        for pair in candidate_pool:
            if pair in selected_set:
                continue
            objective = _pair_objective(
                pair,
                prediction=prediction,
                selected_number_counts=number_counts,
                coverage_bonus=coverage_bonus,
                number_weight=number_weight,
                tail_bias=tail_bias,
                rank_map=rank_map,
                source_limit=source_limit,
            )
            score = (objective, -rank_map.get(pair, source_limit), pair)
            if best_score is None or score > best_score:
                best_pair = pair
                best_score = score
        if best_pair is None:
            break
        selected.append(best_pair)
        selected_set.add(best_pair)
        for number in best_pair:
            number_counts[number] += 1

    if len(selected) < max(1, int(pool_size)):
        for pair in ranked_pairs_from_prediction(prediction):
            normalized = tuple(sorted(pair))
            if normalized in selected_set:
                continue
            selected.append(normalized)
            selected_set.add(normalized)
            if len(selected) >= max(1, int(pool_size)):
                break

    return selected[: max(1, int(pool_size))]


def build_pair_pool_by_profile(
    prediction: ModelPrediction,
    *,
    pool_size: int,
    profile_name: str,
    source_limit: int = 30,
    head_keep: int = 4,
    tail_start: int = 6,
    coverage_bonus: float = 0.35,
    number_weight: float = 0.2,
) -> list[Pair]:
    ranked_pairs = ranked_pairs_from_prediction(prediction)
    limit = max(int(pool_size), int(source_limit))
    source_pairs = ranked_pairs[:limit]
    profile = str(profile_name)

    if profile == "score":
        return list(source_pairs[: max(1, int(pool_size))])

    if profile == "cover":
        return _greedy_select(
            prediction,
            pool_size=pool_size,
            candidates=source_pairs,
            locked_pairs=None,
            coverage_bonus=float(coverage_bonus),
            number_weight=float(number_weight),
            tail_bias=0.0,
            source_limit=limit,
        )

    if profile == "tail":
        kept = list(source_pairs[: max(0, int(head_keep))])
        tail_candidates = source_pairs[max(0, int(tail_start) - 1) :]
        candidates = tail_candidates + source_pairs
        return _greedy_select(
            prediction,
            pool_size=pool_size,
            candidates=candidates,
            locked_pairs=kept,
            coverage_bonus=float(coverage_bonus),
            number_weight=float(number_weight),
            tail_bias=0.15,
            source_limit=limit,
        )

    if profile == "single":
        ranked = sorted(
            ALL_BACK_PAIRS,
            key=lambda pair: (
                -single_pair_expected_score(pair, prediction.number_scores),
                pair,
            ),
        )
        return [tuple(sorted(pair)) for pair in ranked[: max(1, int(pool_size))]]

    raise ValueError(f"unsupported profile_name={profile!r}")
