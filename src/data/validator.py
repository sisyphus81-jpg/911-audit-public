from __future__ import annotations

from dataclasses import dataclass, field

from .schemas import RawDraw


@dataclass(slots=True)
class ValidationResult:
    is_valid: bool
    errors: list[str] = field(default_factory=list)
    has_true_front_order: bool = False
    has_true_back_order: bool = False
    has_true_order: bool = False
    order_verified: bool = False


class DataValidator:
    def validate(self, draw: RawDraw) -> ValidationResult:
        errors: list[str] = []

        if len(set(draw.front_sorted)) != 5:
            errors.append("front_sorted contains duplicate values")
        if len(set(draw.back_sorted)) != 2:
            errors.append("back_sorted contains duplicate values")
        if tuple(sorted(draw.front_sorted)) != draw.front_sorted:
            errors.append("front_sorted is not ascending")
        if tuple(sorted(draw.back_sorted)) != draw.back_sorted:
            errors.append("back_sorted is not ascending")
        if not all(1 <= value <= 35 for value in draw.front_sorted):
            errors.append("front_sorted out of range")
        if not all(1 <= value <= 12 for value in draw.back_sorted):
            errors.append("back_sorted out of range")

        front_order_values = [value for value in draw.front_order if value is not None]
        back_order_values = [value for value in draw.back_order if value is not None]
        has_true_front_order = len(front_order_values) == 5
        has_true_back_order = len(back_order_values) == 2
        has_true_order = has_true_front_order or has_true_back_order

        order_verified = False
        if has_true_front_order:
            if len(set(front_order_values)) != 5:
                errors.append("front_order contains duplicate values")
            if sorted(front_order_values) != list(draw.front_sorted):
                errors.append("front_order does not match front_sorted")
            else:
                order_verified = True

        if has_true_back_order:
            if len(set(back_order_values)) != 2:
                errors.append("back_order contains duplicate values")
            if sorted(back_order_values) != list(draw.back_sorted):
                errors.append("back_order does not match back_sorted")
            else:
                order_verified = True

        if has_true_order and not order_verified:
            errors.append("true order exists but could not be verified")

        return ValidationResult(
            is_valid=not errors or all("order" in error for error in errors),
            errors=errors,
            has_true_front_order=has_true_front_order,
            has_true_back_order=has_true_back_order,
            has_true_order=has_true_order,
            order_verified=order_verified,
        )
