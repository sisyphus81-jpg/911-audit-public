from __future__ import annotations


def variant_catalog(pool_size: int) -> dict[str, dict[str, object]]:
    size = int(pool_size)
    variants = [
        {
            "name": "same_rank",
            "strategy": "same_rank",
            "candidate_front_count": size,
            "candidate_back_count": size,
        },
        {
            "name": "joint_top",
            "strategy": "joint_top",
            "candidate_front_count": 56,
            "candidate_back_count": 40,
            "score_back_weight": 3.0,
            "rank_penalty": 0.01,
        },
        {
            "name": "front10_back3",
            "strategy": "grid",
            "candidate_front_count": 10,
            "candidate_back_count": 3,
            "grid_front_count": 10,
            "grid_back_count": 3,
            "grid_order": "front_first",
        },
        {
            "name": "repeat_back1",
            "strategy": "repeat_back1",
            "candidate_front_count": size,
            "candidate_back_count": 1,
        },
        {
            "name": "repeat_front1",
            "strategy": "repeat_front1",
            "candidate_front_count": 1,
            "candidate_back_count": size,
        },
        {
            "name": "front1_top5_then_same",
            "strategy": "front_map",
            "candidate_front_count": size,
            "candidate_back_count": size,
            "front_rank_map": [1, 1, 1, 1, 1] + list(range(6, size + 1)),
        },
        {
            "name": "front_block_10_10_10",
            "strategy": "front_map",
            "candidate_front_count": size,
            "candidate_back_count": size,
            "front_rank_map": [1] * 10 + [2] * 10 + [3] * 10,
        },
        {
            "name": "front_taper_12_9_6_3",
            "strategy": "front_map",
            "candidate_front_count": size,
            "candidate_back_count": size,
            "front_rank_map": [1] * 12 + [2] * 9 + [3] * 6 + [4] * 3,
        },
        {
            "name": "front_repeat3",
            "strategy": "front_map",
            "candidate_front_count": size,
            "candidate_back_count": size,
            "front_rank_map": [min((index // 3) + 1, size) for index in range(size)],
        },
    ]
    return {str(item["name"]): dict(item) for item in variants}


def variant_list(pool_size: int, variant_names: list[str] | None = None) -> list[dict[str, object]]:
    catalog = variant_catalog(int(pool_size))
    if not variant_names:
        return list(catalog.values())

    selected: list[dict[str, object]] = []
    for raw_name in variant_names:
        name = str(raw_name).strip()
        if not name:
            continue
        if name not in catalog:
            raise ValueError(f"unknown ranking variant: {name}")
        selected.append(dict(catalog[name]))
    if not selected:
        raise ValueError("no ranking variants selected")
    return selected
