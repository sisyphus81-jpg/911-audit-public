from __future__ import annotations

from itertools import combinations

from ..generate.pool_profiles import build_pair_pool_by_profile
from ..generate.topk_pairs import ALL_BACK_PAIRS
from ..types import ExpandedPackage88Bet, ModelPrediction, Package88Plan


def sorted_top_numbers(
    number_scores: dict[int, float],
    *,
    count: int,
) -> tuple[int, ...]:
    ranked = sorted(
        ((number, float(number_scores.get(number, 0.0))) for number in range(1, 13)),
        key=lambda item: (-item[1], item[0]),
    )
    return tuple(number for number, _score in ranked[: max(1, int(count))])


def ranked_pairs_from_prediction(prediction: ModelPrediction) -> list[tuple[int, int]]:
    if prediction.pair_scores:
        ranked = sorted(
            prediction.pair_scores.items(),
            key=lambda item: (-float(item[1]), item[0]),
        )
        return [tuple(sorted(pair)) for pair, _score in ranked]
    return [tuple(sorted(item.pair)) for item in prediction.topk_pairs]


def ranked_pairs_by_single_expectation(prediction: ModelPrediction) -> list[tuple[int, int]]:
    ranked = sorted(
        ALL_BACK_PAIRS,
        key=lambda pair: (
            -single_pair_expected_score(pair, prediction.number_scores),
            pair,
        ),
    )
    return [tuple(sorted(pair)) for pair in ranked]


def single_pair_expected_score(
    pair: tuple[int, int],
    number_scores: dict[int, float],
) -> float:
    return (float(number_scores.get(pair[0], 0.0)) + float(number_scores.get(pair[1], 0.0))) / 2.0


def expected_package88_wbhr(
    plan: Package88Plan,
    prediction: ModelPrediction,
) -> float:
    number_scores = prediction.number_scores
    total = 21.0 * single_pair_expected_score(plan.pair_7p2, number_scores)
    total += 6.0 * sum(
        single_pair_expected_score(tuple(sorted(pair)), number_scores)
        for pair in combinations(plan.numbers_6p3, 2)
    )
    total += sum(single_pair_expected_score(tuple(sorted(pair)), number_scores) for pair in plan.singles_5pairs)
    return total / 44.0


def expected_package88_pair_hit(
    plan: Package88Plan,
    prediction: ModelPrediction,
) -> float:
    pair_scores = prediction.pair_scores
    return float(
        sum(
            float(pair_scores.get(pair, 0.0))
            for pair in package88_pair_weights(plan)
        )
    )


def plan_unique_numbers(plan: Package88Plan) -> tuple[int, ...]:
    numbers = set(plan.numbers_6p3)
    numbers.update(plan.pair_7p2)
    for pair in plan.singles_5pairs:
        numbers.update(pair)
    return tuple(sorted(numbers))


def package88_number_exposures(plan: Package88Plan) -> dict[int, int]:
    exposures = {number: 0 for number in range(1, 13)}
    for pair, weight in package88_pair_weights(plan).items():
        exposures[pair[0]] += int(weight)
        exposures[pair[1]] += int(weight)
    return exposures


def optimization_single_candidate_pairs(
    prediction: ModelPrediction,
    *,
    single_candidate_limit: int,
    cover_source_limit: int,
) -> list[tuple[int, int]]:
    candidates: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()

    ranked_score_pairs = ranked_pairs_from_prediction(prediction)
    ranked_cover_pairs = build_pair_pool_by_profile(
        prediction,
        pool_size=max(8, int(single_candidate_limit)),
        profile_name="cover",
        source_limit=max(int(cover_source_limit), int(single_candidate_limit)),
        coverage_bonus=0.1,
        number_weight=0.1,
    )

    for source_pairs in (ranked_score_pairs, ranked_cover_pairs, ALL_BACK_PAIRS):
        for pair in source_pairs:
            normalized = tuple(sorted(pair))
            if normalized in seen:
                continue
            candidates.append(normalized)
            seen.add(normalized)
            if len(candidates) >= max(5, int(single_candidate_limit)):
                return candidates
    return candidates


def optimization_triple_candidates(
    prediction: ModelPrediction,
    *,
    number_pool_limit: int,
    pair_candidate_limit: int,
    triple_candidate_limit: int,
) -> list[tuple[int, int, int]]:
    candidate_numbers = collect_candidate_numbers(
        prediction,
        number_pool_limit=max(3, int(number_pool_limit)),
        pair_candidate_limit=max(3, int(pair_candidate_limit)),
    )
    ranked = sorted(
        combinations(candidate_numbers, 3),
        key=lambda triple: (
            -sum(
                float(prediction.pair_scores.get(tuple(sorted(pair)), 0.0))
                for pair in combinations(triple, 2)
            ),
            -sum(float(prediction.number_scores.get(number, 0.0)) for number in triple),
            triple,
        ),
    )
    return [tuple(sorted(triple)) for triple in ranked[: max(1, int(triple_candidate_limit))]]


def package88_plan_objective(
    plan: Package88Plan,
    prediction: ModelPrediction,
    *,
    ranked_pairs: list[tuple[int, int]],
    pair_mass_weight: float,
    top_pool_target: int,
    top_pool_bonus: float,
    unique_number_bonus: float,
    min_unique_numbers: int,
    max_pair_weight_ratio: float,
    pair_concentration_penalty: float,
    max_number_exposure_ratio: float,
    number_concentration_penalty: float,
) -> tuple[float, dict[str, float]] | None:
    unique_numbers = plan_unique_numbers(plan)
    unique_number_count = len(unique_numbers)
    if unique_number_count < max(1, int(min_unique_numbers)):
        return None

    pair_weights = package88_pair_weights(plan)
    max_pair_ratio = max(pair_weights.values()) / 44.0
    number_exposures = package88_number_exposures(plan)
    max_number_ratio = max(number_exposures.values()) / 44.0

    expected_wbhr = expected_package88_wbhr(plan, prediction)
    pair_mass = expected_package88_pair_hit(plan, prediction)
    top_pool = set(ranked_pairs[: max(1, int(top_pool_target))])
    top_pool_cover = len(set(pair_weights) & top_pool) / max(1, int(top_pool_target))

    objective = float(expected_wbhr)
    objective += float(pair_mass_weight) * float(pair_mass)
    objective += float(top_pool_bonus) * float(top_pool_cover)
    objective += float(unique_number_bonus) * (unique_number_count / 12.0)
    objective -= float(pair_concentration_penalty) * max(0.0, max_pair_ratio - float(max_pair_weight_ratio))
    objective -= float(number_concentration_penalty) * max(
        0.0,
        max_number_ratio - float(max_number_exposure_ratio),
    )

    diagnostics = {
        "objective": float(objective),
        "expected_wbhr88": float(expected_wbhr),
        "expected_pair_mass": float(pair_mass),
        "top_pool_cover": float(top_pool_cover),
        "unique_number_count": float(unique_number_count),
        "max_pair_weight_ratio": float(max_pair_ratio),
        "max_number_exposure_ratio": float(max_number_ratio),
    }
    return objective, diagnostics


def build_package88_plan_optimize(
    prediction: ModelPrediction,
    *,
    singles_count: int = 5,
    exclude_pair7_from_singles: bool = True,
    pair_candidate_limit: int = 10,
    number_pool_limit: int = 7,
    exclude_selected_from_singles: bool = True,
    optimize_pair7_limit: int = 5,
    optimize_triple_candidate_limit: int = 20,
    optimize_single_candidate_limit: int = 8,
    optimize_cover_source_limit: int = 18,
    optimize_init_strategy: str = "singles_cover",
    optimize_keep_pair7: bool = False,
    optimize_keep_triple: bool = False,
    optimize_avoid_pair7_in_triple: bool = True,
    optimize_pair_mass_weight: float = 0.2,
    optimize_top_pool_target: int = 10,
    optimize_top_pool_bonus: float = 0.015,
    optimize_unique_number_bonus: float = 0.02,
    optimize_min_unique_numbers: int = 8,
    optimize_max_pair_weight_ratio: float = 0.49,
    optimize_pair_concentration_penalty: float = 0.3,
    optimize_max_number_exposure_ratio: float = 0.75,
    optimize_number_concentration_penalty: float = 0.08,
) -> Package88Plan:
    if not prediction.pair_scores or not prediction.number_scores:
        return build_package88_plan_heuristic(
            prediction,
            singles_count=singles_count,
            exclude_pair7_from_singles=exclude_pair7_from_singles,
        )

    ranked_pairs = ranked_pairs_from_prediction(prediction)
    pair7_candidates = ranked_pairs[: max(1, int(optimize_pair7_limit))]
    triple_candidates = optimization_triple_candidates(
        prediction,
        number_pool_limit=max(3, int(number_pool_limit)),
        pair_candidate_limit=max(3, int(pair_candidate_limit)),
        triple_candidate_limit=max(1, int(optimize_triple_candidate_limit)),
    )
    singles_pool = optimization_single_candidate_pairs(
        prediction,
        single_candidate_limit=max(5, int(optimize_single_candidate_limit)),
        cover_source_limit=max(
            int(optimize_cover_source_limit),
            int(optimize_single_candidate_limit),
        ),
    )

    if optimize_init_strategy == "singles_cover":
        current_plan = build_package88_plan_profile_singles(
            prediction,
            profile_name="cover",
            singles_count=singles_count,
            exclude_pair7_from_singles=exclude_pair7_from_singles,
            exclude_selected_from_singles=exclude_selected_from_singles,
            profile_pool_size=max(8, int(optimize_single_candidate_limit)),
            profile_source_limit=max(
                int(optimize_cover_source_limit),
                int(optimize_single_candidate_limit),
            ),
            profile_coverage_bonus=0.1,
            profile_number_weight=0.1,
        )
    else:
        current_plan = build_package88_plan(
            prediction,
            strategy=optimize_init_strategy,
            singles_count=singles_count,
            exclude_pair7_from_singles=exclude_pair7_from_singles,
            pair_candidate_limit=pair_candidate_limit,
            number_pool_limit=number_pool_limit,
            exclude_selected_from_singles=exclude_selected_from_singles,
        )

    def score_plan(plan: Package88Plan) -> tuple[float, dict[str, float]] | None:
        return package88_plan_objective(
            plan,
            prediction,
            ranked_pairs=ranked_pairs,
            pair_mass_weight=float(optimize_pair_mass_weight),
            top_pool_target=max(1, int(optimize_top_pool_target)),
            top_pool_bonus=float(optimize_top_pool_bonus),
            unique_number_bonus=float(optimize_unique_number_bonus),
            min_unique_numbers=max(1, int(optimize_min_unique_numbers)),
            max_pair_weight_ratio=float(optimize_max_pair_weight_ratio),
            pair_concentration_penalty=float(optimize_pair_concentration_penalty),
            max_number_exposure_ratio=float(optimize_max_number_exposure_ratio),
            number_concentration_penalty=float(optimize_number_concentration_penalty),
        )

    scored_current = score_plan(current_plan)
    if scored_current is None:
        return build_package88_plan_search(
            prediction,
            singles_count=singles_count,
            coverage_bonus=0.0,
            pair_candidate_limit=pair_candidate_limit,
            number_pool_limit=number_pool_limit,
            exclude_selected_from_singles=exclude_selected_from_singles,
        )
    best_objective, best_diag = scored_current

    improved = True
    while improved:
        improved = False
        candidate_best_plan = current_plan
        candidate_best_objective = best_objective
        candidate_best_diag = best_diag

        if not bool(optimize_keep_pair7):
            for pair_7p2 in pair7_candidates:
                pair_7p2 = tuple(sorted(pair_7p2))
                if pair_7p2 == current_plan.pair_7p2:
                    continue
                triple_pairs = {tuple(sorted(pair)) for pair in combinations(current_plan.numbers_6p3, 2)}
                if bool(optimize_avoid_pair7_in_triple) and pair_7p2 in triple_pairs:
                    continue
                if exclude_pair7_from_singles and pair_7p2 in set(current_plan.singles_5pairs):
                    continue
                plan = Package88Plan(
                    pair_7p2=pair_7p2,
                    numbers_6p3=current_plan.numbers_6p3,
                    singles_5pairs=current_plan.singles_5pairs,
                    meta={},
                )
                scored = score_plan(plan)
                if scored is None:
                    continue
                objective, diag = scored
                if objective > candidate_best_objective:
                    candidate_best_plan = plan
                    candidate_best_objective = objective
                    candidate_best_diag = diag
                    improved = True

        if not bool(optimize_keep_triple):
            for numbers_6p3 in triple_candidates:
                numbers_6p3 = tuple(sorted(numbers_6p3))
                if numbers_6p3 == current_plan.numbers_6p3:
                    continue
                triple_pairs = {tuple(sorted(pair)) for pair in combinations(numbers_6p3, 2)}
                if bool(optimize_avoid_pair7_in_triple) and current_plan.pair_7p2 in triple_pairs:
                    continue
                if exclude_selected_from_singles and any(pair in triple_pairs for pair in current_plan.singles_5pairs):
                    continue
                plan = Package88Plan(
                    pair_7p2=current_plan.pair_7p2,
                    numbers_6p3=numbers_6p3,
                    singles_5pairs=current_plan.singles_5pairs,
                    meta={},
                )
                scored = score_plan(plan)
                if scored is None:
                    continue
                objective, diag = scored
                if objective > candidate_best_objective:
                    candidate_best_plan = plan
                    candidate_best_objective = objective
                    candidate_best_diag = diag
                    improved = True

        for slot_index in range(len(current_plan.singles_5pairs)):
            for pair in singles_pool:
                normalized = tuple(sorted(pair))
                if normalized == current_plan.singles_5pairs[slot_index]:
                    continue
                if exclude_pair7_from_singles and normalized == current_plan.pair_7p2:
                    continue
                triple_pairs = {tuple(sorted(item)) for item in combinations(current_plan.numbers_6p3, 2)}
                if exclude_selected_from_singles and normalized in triple_pairs:
                    continue
                singles = list(current_plan.singles_5pairs)
                singles[slot_index] = normalized
                if len(set(singles)) != len(singles):
                    continue
                plan = Package88Plan(
                    pair_7p2=current_plan.pair_7p2,
                    numbers_6p3=current_plan.numbers_6p3,
                    singles_5pairs=tuple(tuple(sorted(item)) for item in singles),
                    meta={},
                )
                scored = score_plan(plan)
                if scored is None:
                    continue
                objective, diag = scored
                if objective > candidate_best_objective:
                    candidate_best_plan = plan
                    candidate_best_objective = objective
                    candidate_best_diag = diag
                    improved = True

        if improved:
            current_plan = candidate_best_plan
            best_objective = candidate_best_objective
            best_diag = candidate_best_diag

    return Package88Plan(
        pair_7p2=current_plan.pair_7p2,
        numbers_6p3=current_plan.numbers_6p3,
        singles_5pairs=current_plan.singles_5pairs,
        meta={
            "source_model": prediction.model_name,
            "strategy": "optimize",
            "optimize_init_strategy": str(optimize_init_strategy),
            "pair_candidate_limit": max(3, int(pair_candidate_limit)),
            "number_pool_limit": max(3, int(number_pool_limit)),
            "optimize_pair7_limit": max(1, int(optimize_pair7_limit)),
            "optimize_triple_candidate_limit": max(1, int(optimize_triple_candidate_limit)),
            "optimize_single_candidate_limit": max(5, int(optimize_single_candidate_limit)),
            "optimize_cover_source_limit": max(
                int(optimize_cover_source_limit),
                int(optimize_single_candidate_limit),
            ),
            "optimize_keep_pair7": bool(optimize_keep_pair7),
            "optimize_keep_triple": bool(optimize_keep_triple),
            "optimize_avoid_pair7_in_triple": bool(optimize_avoid_pair7_in_triple),
            "optimize_pair_mass_weight": float(optimize_pair_mass_weight),
            "optimize_top_pool_target": max(1, int(optimize_top_pool_target)),
            "optimize_top_pool_bonus": float(optimize_top_pool_bonus),
            "optimize_unique_number_bonus": float(optimize_unique_number_bonus),
            "optimize_min_unique_numbers": max(1, int(optimize_min_unique_numbers)),
            "optimize_max_pair_weight_ratio": float(optimize_max_pair_weight_ratio),
            "optimize_pair_concentration_penalty": float(optimize_pair_concentration_penalty),
            "optimize_max_number_exposure_ratio": float(optimize_max_number_exposure_ratio),
            "optimize_number_concentration_penalty": float(optimize_number_concentration_penalty),
            **best_diag,
        },
    )


def build_package88_plan_heuristic(
    prediction: ModelPrediction,
    *,
    singles_count: int = 5,
    exclude_pair7_from_singles: bool = True,
) -> Package88Plan:
    pair_7p2 = tuple(sorted(prediction.top1_pair))
    numbers_6p3 = tuple(sorted_top_numbers(prediction.number_scores, count=3))
    ranked_pairs = ranked_pairs_from_prediction(prediction)

    singles: list[tuple[int, int]] = []
    seen = set()
    if exclude_pair7_from_singles:
        seen.add(pair_7p2)

    for pair in ranked_pairs:
        if pair in seen:
            continue
        singles.append(pair)
        seen.add(pair)
        if len(singles) >= max(1, int(singles_count)):
            break

    if len(singles) < max(1, int(singles_count)):
        for pair in ALL_BACK_PAIRS:
            if pair in seen:
                continue
            singles.append(pair)
            seen.add(pair)
            if len(singles) >= max(1, int(singles_count)):
                break

    triple_pairs = tuple(tuple(sorted(pair)) for pair in combinations(numbers_6p3, 2))
    return Package88Plan(
        pair_7p2=pair_7p2,
        numbers_6p3=tuple(sorted(numbers_6p3)),
        singles_5pairs=tuple(singles[: max(1, int(singles_count))]),
        meta={
            "source_model": prediction.model_name,
            "pair_7p2_score": prediction.pair_scores.get(pair_7p2),
            "numbers_6p3_scores": {
                str(number): float(prediction.number_scores.get(number, 0.0))
                for number in numbers_6p3
            },
            "triple_pairs": [list(pair) for pair in triple_pairs],
            "singles_count": max(1, int(singles_count)),
            "exclude_pair7_from_singles": bool(exclude_pair7_from_singles),
        },
    )


def best_exact_triple(
    prediction: ModelPrediction,
    *,
    number_pool_limit: int,
    pair_candidate_limit: int,
) -> tuple[int, int, int]:
    candidate_numbers = collect_candidate_numbers(
        prediction,
        number_pool_limit=max(3, int(number_pool_limit)),
        pair_candidate_limit=max(3, int(pair_candidate_limit)),
    )
    best = None
    best_score = None
    for triple in combinations(candidate_numbers, 3):
        score = sum(
            float(prediction.pair_scores.get(tuple(sorted(pair)), 0.0))
            for pair in combinations(triple, 2)
        )
        if best_score is None or score > best_score:
            best = triple
            best_score = score
    if best is None:
        return tuple(sorted_top_numbers(prediction.number_scores, count=3))
    return tuple(sorted(best))


def choose_singles(
    ranked_pairs: list[tuple[int, int]],
    *,
    singles_count: int,
    excluded_pairs: set[tuple[int, int]] | None = None,
) -> tuple[tuple[int, int], ...]:
    excluded = excluded_pairs or set()
    singles: list[tuple[int, int]] = []
    seen = set()
    for pair in ranked_pairs:
        normalized = tuple(sorted(pair))
        if normalized in seen or normalized in excluded:
            continue
        singles.append(normalized)
        seen.add(normalized)
        if len(singles) >= max(1, int(singles_count)):
            return tuple(singles)

    for pair in ALL_BACK_PAIRS:
        normalized = tuple(sorted(pair))
        if normalized in seen or normalized in excluded:
            continue
        singles.append(normalized)
        seen.add(normalized)
        if len(singles) >= max(1, int(singles_count)):
            break
    return tuple(singles)


def collect_candidate_numbers(
    prediction: ModelPrediction,
    *,
    number_pool_limit: int,
    pair_candidate_limit: int,
) -> tuple[int, ...]:
    numbers: list[int] = list(sorted_top_numbers(prediction.number_scores, count=max(3, int(number_pool_limit))))
    for pair in ranked_pairs_from_prediction(prediction)[: max(3, int(pair_candidate_limit))]:
        for number in pair:
            if number not in numbers:
                numbers.append(number)
    ranked_numbers = sorted(
        numbers,
        key=lambda number: (-float(prediction.number_scores.get(number, 0.0)), number),
    )
    return tuple(ranked_numbers[: max(3, int(number_pool_limit))])


def collect_candidate_numbers_from_pairs(
    prediction: ModelPrediction,
    *,
    ranked_pairs: list[tuple[int, int]],
    number_pool_limit: int,
) -> tuple[int, ...]:
    numbers: list[int] = []
    for pair in ranked_pairs:
        for number in pair:
            if number not in numbers:
                numbers.append(number)

    for number in sorted_top_numbers(prediction.number_scores, count=max(3, int(number_pool_limit))):
        if number not in numbers:
            numbers.append(number)

    ranked_numbers = sorted(
        numbers,
        key=lambda number: (-float(prediction.number_scores.get(number, 0.0)), number),
    )
    return tuple(ranked_numbers[: max(3, int(number_pool_limit))])


def best_exact_triple_from_numbers(
    prediction: ModelPrediction,
    *,
    candidate_numbers: tuple[int, ...],
) -> tuple[int, int, int]:
    best = None
    best_score = None
    for triple in combinations(candidate_numbers, 3):
        score = sum(
            float(prediction.pair_scores.get(tuple(sorted(pair)), 0.0))
            for pair in combinations(triple, 2)
        )
        if best_score is None or score > best_score:
            best = triple
            best_score = score
    if best is None:
        return tuple(sorted_top_numbers(prediction.number_scores, count=3))
    return tuple(sorted(best))


def build_package88_plan_profile(
    prediction: ModelPrediction,
    *,
    profile_name: str,
    singles_count: int = 5,
    exclude_pair7_from_singles: bool = True,
    number_pool_limit: int = 7,
    exclude_selected_from_singles: bool = True,
    profile_pool_size: int = 10,
    profile_source_limit: int = 30,
    profile_head_keep: int = 4,
    profile_tail_start: int = 6,
    profile_coverage_bonus: float = 0.35,
    profile_number_weight: float = 0.2,
) -> Package88Plan:
    if not prediction.pair_scores or not prediction.number_scores:
        return build_package88_plan_heuristic(
            prediction,
            singles_count=singles_count,
            exclude_pair7_from_singles=exclude_pair7_from_singles,
        )

    ranked_profile_pairs = build_pair_pool_by_profile(
        prediction,
        pool_size=max(8, int(profile_pool_size)),
        profile_name=str(profile_name),
        source_limit=max(int(profile_source_limit), int(profile_pool_size)),
        head_keep=int(profile_head_keep),
        tail_start=int(profile_tail_start),
        coverage_bonus=float(profile_coverage_bonus),
        number_weight=float(profile_number_weight),
    )
    pair_7p2 = tuple(sorted(prediction.top1_pair))
    candidate_numbers = collect_candidate_numbers_from_pairs(
        prediction,
        ranked_pairs=ranked_profile_pairs,
        number_pool_limit=max(3, int(number_pool_limit)),
    )
    numbers_6p3 = best_exact_triple_from_numbers(
        prediction,
        candidate_numbers=candidate_numbers,
    )

    excluded_pairs = set(tuple(sorted(pair)) for pair in combinations(numbers_6p3, 2))
    if exclude_pair7_from_singles:
        excluded_pairs.add(pair_7p2)

    profiled_ranked_pairs = list(ranked_profile_pairs)
    for pair in ranked_pairs_from_prediction(prediction):
        normalized = tuple(sorted(pair))
        if normalized not in profiled_ranked_pairs:
            profiled_ranked_pairs.append(normalized)

    singles = choose_singles(
        profiled_ranked_pairs,
        singles_count=singles_count,
        excluded_pairs=excluded_pairs if exclude_selected_from_singles else None,
    )
    return Package88Plan(
        pair_7p2=pair_7p2,
        numbers_6p3=tuple(sorted(numbers_6p3)),
        singles_5pairs=singles,
        meta={
            "source_model": prediction.model_name,
            "strategy": f"profile_{profile_name}",
            "profile_name": str(profile_name),
            "profile_pool_size": max(8, int(profile_pool_size)),
            "profile_source_limit": max(int(profile_source_limit), int(profile_pool_size)),
            "profile_head_keep": int(profile_head_keep),
            "profile_tail_start": int(profile_tail_start),
            "profile_coverage_bonus": float(profile_coverage_bonus),
            "profile_number_weight": float(profile_number_weight),
            "exclude_pair7_from_singles": bool(exclude_pair7_from_singles),
            "exclude_selected_from_singles": bool(exclude_selected_from_singles),
        },
    )


def build_package88_plan_profile_singles(
    prediction: ModelPrediction,
    *,
    profile_name: str,
    singles_count: int = 5,
    exclude_pair7_from_singles: bool = True,
    exclude_selected_from_singles: bool = True,
    profile_pool_size: int = 10,
    profile_source_limit: int = 30,
    profile_head_keep: int = 4,
    profile_tail_start: int = 6,
    profile_coverage_bonus: float = 0.35,
    profile_number_weight: float = 0.2,
) -> Package88Plan:
    base = build_package88_plan_heuristic(
        prediction,
        singles_count=singles_count,
        exclude_pair7_from_singles=exclude_pair7_from_singles,
    )
    ranked_profile_pairs = build_pair_pool_by_profile(
        prediction,
        pool_size=max(8, int(profile_pool_size)),
        profile_name=str(profile_name),
        source_limit=max(int(profile_source_limit), int(profile_pool_size)),
        head_keep=int(profile_head_keep),
        tail_start=int(profile_tail_start),
        coverage_bonus=float(profile_coverage_bonus),
        number_weight=float(profile_number_weight),
    )
    profiled_ranked_pairs = list(ranked_profile_pairs)
    for pair in ranked_pairs_from_prediction(prediction):
        normalized = tuple(sorted(pair))
        if normalized not in profiled_ranked_pairs:
            profiled_ranked_pairs.append(normalized)

    excluded_pairs = set(tuple(sorted(pair)) for pair in combinations(base.numbers_6p3, 2))
    if exclude_pair7_from_singles:
        excluded_pairs.add(tuple(sorted(base.pair_7p2)))

    singles = choose_singles(
        profiled_ranked_pairs,
        singles_count=singles_count,
        excluded_pairs=excluded_pairs if exclude_selected_from_singles else None,
    )
    return Package88Plan(
        pair_7p2=base.pair_7p2,
        numbers_6p3=base.numbers_6p3,
        singles_5pairs=singles,
        meta={
            "source_model": prediction.model_name,
            "strategy": f"singles_{profile_name}",
            "profile_name": str(profile_name),
            "profile_pool_size": max(8, int(profile_pool_size)),
            "profile_source_limit": max(int(profile_source_limit), int(profile_pool_size)),
            "profile_head_keep": int(profile_head_keep),
            "profile_tail_start": int(profile_tail_start),
            "profile_coverage_bonus": float(profile_coverage_bonus),
            "profile_number_weight": float(profile_number_weight),
            "exclude_pair7_from_singles": bool(exclude_pair7_from_singles),
            "exclude_selected_from_singles": bool(exclude_selected_from_singles),
        },
    )


def resolve_package88_plan_params(
    package88_params: dict[str, object],
    method_name: str | None = None,
) -> dict[str, object]:
    resolved = {
        key: value
        for key, value in dict(package88_params).items()
        if key != "method_overrides"
    }
    overrides = dict(package88_params.get("method_overrides", {}))
    if method_name and method_name in overrides:
        resolved.update(dict(overrides[method_name]))
    return resolved


def build_package88_plan_search(
    prediction: ModelPrediction,
    *,
    singles_count: int = 5,
    coverage_bonus: float = 0.1,
    pair_candidate_limit: int = 10,
    number_pool_limit: int = 7,
    exclude_selected_from_singles: bool = True,
) -> Package88Plan:
    if not prediction.pair_scores or not prediction.number_scores:
        return build_package88_plan_heuristic(
            prediction,
            singles_count=singles_count,
            exclude_pair7_from_singles=True,
        )

    coverage_bonus = float(coverage_bonus)
    singles_count = max(1, int(singles_count))
    pair_expected = {
        pair: single_pair_expected_score(pair, prediction.number_scores)
        for pair in ALL_BACK_PAIRS
    }
    pair_probs = {
        pair: float(prediction.pair_scores.get(pair, 0.0))
        for pair in ALL_BACK_PAIRS
    }
    pair_candidates = sorted(
        ALL_BACK_PAIRS,
        key=lambda pair: (
            -(21.0 * pair_expected[pair] + coverage_bonus * pair_probs[pair]),
            pair,
        ),
    )[: max(3, int(pair_candidate_limit))]
    candidate_numbers = collect_candidate_numbers(
        prediction,
        number_pool_limit=max(3, int(number_pool_limit)),
        pair_candidate_limit=max(3, int(pair_candidate_limit)),
    )
    triple_candidates = tuple(combinations(candidate_numbers, 3))

    best_plan: Package88Plan | None = None
    best_objective = None
    best_expected_wbhr = None
    best_expected_pair_hit = None

    for pair_7p2 in pair_candidates:
        for triple_numbers in triple_candidates:
            triple_pairs = tuple(tuple(sorted(pair)) for pair in combinations(triple_numbers, 2))
            selected_pairs = set(triple_pairs)
            selected_pairs.add(tuple(sorted(pair_7p2)))

            singles_ranked = []
            for pair in ALL_BACK_PAIRS:
                if exclude_selected_from_singles and pair in selected_pairs:
                    continue
                singles_ranked.append(
                    (
                        pair_expected[pair] + coverage_bonus * pair_probs[pair],
                        pair,
                    )
                )
            singles_ranked.sort(key=lambda item: (-item[0], item[1]))
            chosen_singles = [pair for _score, pair in singles_ranked[:singles_count]]
            if len(chosen_singles) < singles_count:
                for pair in ALL_BACK_PAIRS:
                    if pair in chosen_singles:
                        continue
                    chosen_singles.append(pair)
                    if len(chosen_singles) >= singles_count:
                        break

            plan = Package88Plan(
                pair_7p2=tuple(sorted(pair_7p2)),
                numbers_6p3=tuple(sorted(triple_numbers)),
                singles_5pairs=tuple(tuple(sorted(pair)) for pair in chosen_singles[:singles_count]),
                meta={},
            )
            expected_wbhr = expected_package88_wbhr(plan, prediction)
            expected_pair_hit = expected_package88_pair_hit(plan, prediction)
            objective = expected_wbhr + coverage_bonus * expected_pair_hit

            if (
                best_objective is None
                or objective > best_objective
                or (
                    objective == best_objective
                    and expected_wbhr > float(best_expected_wbhr)
                )
            ):
                best_objective = objective
                best_expected_wbhr = expected_wbhr
                best_expected_pair_hit = expected_pair_hit
                best_plan = Package88Plan(
                    pair_7p2=plan.pair_7p2,
                    numbers_6p3=plan.numbers_6p3,
                    singles_5pairs=plan.singles_5pairs,
                    meta={
                        "source_model": prediction.model_name,
                        "strategy": "search",
                        "coverage_bonus": coverage_bonus,
                        "pair_candidate_limit": max(3, int(pair_candidate_limit)),
                        "number_pool_limit": max(3, int(number_pool_limit)),
                        "exclude_selected_from_singles": bool(exclude_selected_from_singles),
                        "expected_wbhr88": expected_wbhr,
                        "expected_pair_hit": expected_pair_hit,
                    },
                )

    if best_plan is None:
        return build_package88_plan_heuristic(
            prediction,
            singles_count=singles_count,
            exclude_pair7_from_singles=True,
        )
    return best_plan


def build_package88_plan(
    prediction: ModelPrediction,
    *,
    strategy: str = "heuristic",
    singles_count: int = 5,
    exclude_pair7_from_singles: bool = True,
    coverage_bonus: float = 0.1,
    pair_candidate_limit: int = 10,
    number_pool_limit: int = 7,
    exclude_selected_from_singles: bool = True,
    profile_pool_size: int = 10,
    profile_source_limit: int = 30,
    profile_head_keep: int = 4,
    profile_tail_start: int = 6,
    profile_coverage_bonus: float = 0.35,
    profile_number_weight: float = 0.2,
    optimize_pair7_limit: int = 5,
    optimize_triple_candidate_limit: int = 20,
    optimize_single_candidate_limit: int = 8,
    optimize_cover_source_limit: int = 18,
    optimize_init_strategy: str = "singles_cover",
    optimize_keep_pair7: bool = False,
    optimize_keep_triple: bool = False,
    optimize_avoid_pair7_in_triple: bool = True,
    optimize_pair_mass_weight: float = 0.2,
    optimize_top_pool_target: int = 10,
    optimize_top_pool_bonus: float = 0.015,
    optimize_unique_number_bonus: float = 0.02,
    optimize_min_unique_numbers: int = 8,
    optimize_max_pair_weight_ratio: float = 0.49,
    optimize_pair_concentration_penalty: float = 0.3,
    optimize_max_number_exposure_ratio: float = 0.75,
    optimize_number_concentration_penalty: float = 0.08,
) -> Package88Plan:
    if strategy == "heuristic":
        return build_package88_plan_heuristic(
            prediction,
            singles_count=singles_count,
            exclude_pair7_from_singles=exclude_pair7_from_singles,
        )
    if strategy == "heuristic_nodup":
        base = build_package88_plan_heuristic(
            prediction,
            singles_count=singles_count,
            exclude_pair7_from_singles=exclude_pair7_from_singles,
        )
        excluded_pairs = set(tuple(sorted(pair)) for pair in combinations(base.numbers_6p3, 2))
        if exclude_pair7_from_singles:
            excluded_pairs.add(tuple(sorted(base.pair_7p2)))
        singles = choose_singles(
            ranked_pairs_from_prediction(prediction),
            singles_count=singles_count,
            excluded_pairs=excluded_pairs,
        )
        return Package88Plan(
            pair_7p2=base.pair_7p2,
            numbers_6p3=base.numbers_6p3,
            singles_5pairs=singles,
            meta={
                "source_model": prediction.model_name,
                "strategy": "heuristic_nodup",
                "exclude_pair7_from_singles": bool(exclude_pair7_from_singles),
            },
        )
    if strategy == "marginal":
        pair_7p2 = ranked_pairs_by_single_expectation(prediction)[0]
        numbers_6p3 = tuple(sorted_top_numbers(prediction.number_scores, count=3))
        excluded_pairs = set(tuple(sorted(pair)) for pair in combinations(numbers_6p3, 2))
        excluded_pairs.add(tuple(sorted(pair_7p2)))
        singles = choose_singles(
            ranked_pairs_by_single_expectation(prediction),
            singles_count=singles_count,
            excluded_pairs=excluded_pairs if exclude_selected_from_singles else None,
        )
        return Package88Plan(
            pair_7p2=tuple(sorted(pair_7p2)),
            numbers_6p3=tuple(sorted(numbers_6p3)),
            singles_5pairs=singles,
            meta={
                "source_model": prediction.model_name,
                "strategy": "marginal",
            },
        )
    if strategy == "exact_triple":
        pair_7p2 = tuple(sorted(prediction.top1_pair))
        numbers_6p3 = best_exact_triple(
            prediction,
            number_pool_limit=number_pool_limit,
            pair_candidate_limit=pair_candidate_limit,
        )
        excluded_pairs = set(tuple(sorted(pair)) for pair in combinations(numbers_6p3, 2))
        if exclude_pair7_from_singles:
            excluded_pairs.add(tuple(sorted(pair_7p2)))
        singles = choose_singles(
            ranked_pairs_from_prediction(prediction),
            singles_count=singles_count,
            excluded_pairs=excluded_pairs if exclude_selected_from_singles else None,
        )
        return Package88Plan(
            pair_7p2=pair_7p2,
            numbers_6p3=tuple(sorted(numbers_6p3)),
            singles_5pairs=singles,
            meta={
                "source_model": prediction.model_name,
                "strategy": "exact_triple",
                "number_pool_limit": max(3, int(number_pool_limit)),
                "pair_candidate_limit": max(3, int(pair_candidate_limit)),
            },
        )
    if strategy == "optimize":
        return build_package88_plan_optimize(
            prediction,
            singles_count=singles_count,
            exclude_pair7_from_singles=exclude_pair7_from_singles,
            pair_candidate_limit=pair_candidate_limit,
            number_pool_limit=number_pool_limit,
            exclude_selected_from_singles=exclude_selected_from_singles,
            optimize_pair7_limit=optimize_pair7_limit,
            optimize_triple_candidate_limit=optimize_triple_candidate_limit,
            optimize_single_candidate_limit=optimize_single_candidate_limit,
            optimize_cover_source_limit=optimize_cover_source_limit,
            optimize_init_strategy=optimize_init_strategy,
            optimize_keep_pair7=optimize_keep_pair7,
            optimize_keep_triple=optimize_keep_triple,
            optimize_avoid_pair7_in_triple=optimize_avoid_pair7_in_triple,
            optimize_pair_mass_weight=optimize_pair_mass_weight,
            optimize_top_pool_target=optimize_top_pool_target,
            optimize_top_pool_bonus=optimize_top_pool_bonus,
            optimize_unique_number_bonus=optimize_unique_number_bonus,
            optimize_min_unique_numbers=optimize_min_unique_numbers,
            optimize_max_pair_weight_ratio=optimize_max_pair_weight_ratio,
            optimize_pair_concentration_penalty=optimize_pair_concentration_penalty,
            optimize_max_number_exposure_ratio=optimize_max_number_exposure_ratio,
            optimize_number_concentration_penalty=optimize_number_concentration_penalty,
        )
    if strategy.startswith("profile_"):
        return build_package88_plan_profile(
            prediction,
            profile_name=str(strategy).removeprefix("profile_"),
            singles_count=singles_count,
            exclude_pair7_from_singles=exclude_pair7_from_singles,
            number_pool_limit=number_pool_limit,
            exclude_selected_from_singles=exclude_selected_from_singles,
            profile_pool_size=profile_pool_size,
            profile_source_limit=profile_source_limit,
            profile_head_keep=profile_head_keep,
            profile_tail_start=profile_tail_start,
            profile_coverage_bonus=profile_coverage_bonus,
            profile_number_weight=profile_number_weight,
        )
    if strategy.startswith("singles_"):
        return build_package88_plan_profile_singles(
            prediction,
            profile_name=str(strategy).removeprefix("singles_"),
            singles_count=singles_count,
            exclude_pair7_from_singles=exclude_pair7_from_singles,
            exclude_selected_from_singles=exclude_selected_from_singles,
            profile_pool_size=profile_pool_size,
            profile_source_limit=profile_source_limit,
            profile_head_keep=profile_head_keep,
            profile_tail_start=profile_tail_start,
            profile_coverage_bonus=profile_coverage_bonus,
            profile_number_weight=profile_number_weight,
        )
    if strategy != "search":
        raise ValueError(f"unsupported package88 strategy: {strategy}")
    return build_package88_plan_search(
        prediction,
        singles_count=singles_count,
        coverage_bonus=coverage_bonus,
        pair_candidate_limit=pair_candidate_limit,
        number_pool_limit=number_pool_limit,
        exclude_selected_from_singles=exclude_selected_from_singles,
    )


def package88_pair_weights(plan: Package88Plan) -> dict[tuple[int, int], int]:
    weights: dict[tuple[int, int], int] = {}
    for pair in plan.singles_5pairs:
        normalized = tuple(sorted(pair))
        weights[normalized] = weights.get(normalized, 0) + 1

    for pair in combinations(plan.numbers_6p3, 2):
        normalized = tuple(sorted(pair))
        weights[normalized] = weights.get(normalized, 0) + 6

    pair_7p2 = tuple(sorted(plan.pair_7p2))
    weights[pair_7p2] = weights.get(pair_7p2, 0) + 21
    return weights


def expand_package88_bets(plan: Package88Plan) -> tuple[ExpandedPackage88Bet, ...]:
    expanded: list[ExpandedPackage88Bet] = []
    for pair in plan.singles_5pairs:
        expanded.append(ExpandedPackage88Bet(back_pair=tuple(sorted(pair)), source="single"))

    for pair in combinations(plan.numbers_6p3, 2):
        normalized = tuple(sorted(pair))
        for _ in range(6):
            expanded.append(ExpandedPackage88Bet(back_pair=normalized, source="6+3"))

    pair_7p2 = tuple(sorted(plan.pair_7p2))
    for _ in range(21):
        expanded.append(ExpandedPackage88Bet(back_pair=pair_7p2, source="7+2"))

    if len(expanded) != 44:
        raise ValueError(f"expected 44 expanded bets, got {len(expanded)}")
    return tuple(expanded)


def package88_contains_truth_pair(
    truth_pair: tuple[int, int],
    plan: Package88Plan,
) -> bool:
    truth = tuple(sorted(truth_pair))
    return truth in package88_pair_weights(plan)


def package88_plan_to_dict(plan: Package88Plan) -> dict[str, object]:
    weights = package88_pair_weights(plan)
    return {
        "pair_7p2": list(plan.pair_7p2),
        "numbers_6p3": list(plan.numbers_6p3),
        "pairs_6p3": [list(pair) for pair in combinations(plan.numbers_6p3, 2)],
        "singles_5pairs": [list(pair) for pair in plan.singles_5pairs],
        "pair_weights": [
            {"pair": list(pair), "weight": weight}
            for pair, weight in sorted(weights.items(), key=lambda item: (-item[1], item[0]))
        ],
        "meta": dict(plan.meta),
    }
