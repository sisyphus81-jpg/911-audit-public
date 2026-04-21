from __future__ import annotations

from .schemas import CleanDraw, RawDraw
from .validator import DataValidator


class DataCleaner:
    def __init__(self, validator: DataValidator | None = None, rule_version: str = "dlt-phase1-default"):
        self.validator = validator or DataValidator()
        self.rule_version = rule_version

    def clean_draw(self, draw: RawDraw) -> CleanDraw:
        validation = self.validator.validate(draw)
        return CleanDraw(
            issue_id=draw.issue_id,
            draw_date=draw.draw_date,
            front_sorted=tuple(sorted(draw.front_sorted)),
            back_sorted=tuple(sorted(draw.back_sorted)),
            front_order=tuple(value for value in draw.front_order if value is not None),
            back_order=tuple(value for value in draw.back_order if value is not None),
            has_true_front_order=validation.has_true_front_order,
            has_true_back_order=validation.has_true_back_order,
            has_true_order=validation.has_true_order,
            order_source=draw.order_source,
            order_verified=validation.order_verified,
            pool_amount=draw.pool_amount,
            sales_amount=draw.sales_amount,
            ball_set_id=draw.ball_set_id,
            machine_set_id=draw.machine_set_id,
            machine_model=draw.machine_model,
            machine_id=draw.machine_id,
            prize_rule_mode=draw.prize_rule_mode,
            prize_level_count=draw.prize_level_count,
            prize_basic_payouts=dict(draw.prize_basic_payouts),
            prize_basic_counts=dict(draw.prize_basic_counts),
            prize_additional_payouts=dict(draw.prize_additional_payouts),
            prize_additional_counts=dict(draw.prize_additional_counts),
            source_url=draw.source_url,
            rule_version=self.rule_version,
            validation_errors=tuple(validation.errors),
            created_at=draw.created_at,
            updated_at=draw.updated_at,
        )

    def clean_draws(self, draws: list[RawDraw]) -> list[CleanDraw]:
        return [self.clean_draw(draw) for draw in draws]
