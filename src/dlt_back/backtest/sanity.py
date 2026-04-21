from __future__ import annotations

import random

from ..types import BackDraw


def shuffled_draws(draws: list[BackDraw], seed: int) -> list[BackDraw]:
    copied = [
        BackDraw(
            issue_id=draw.issue_id,
            draw_date=draw.draw_date,
            back_numbers=draw.back_numbers,
            source_path=draw.source_path,
            source_hash=draw.source_hash,
            rule_version_id=draw.rule_version_id,
        )
        for draw in draws
    ]
    shuffled_pairs = [draw.back_numbers for draw in copied]
    random.Random(seed).shuffle(shuffled_pairs)
    for index, pair in enumerate(shuffled_pairs):
        copied[index].back_numbers = tuple(sorted(pair))
    return copied


def reversed_draws(draws: list[BackDraw]) -> list[BackDraw]:
    return list(reversed(draws))
