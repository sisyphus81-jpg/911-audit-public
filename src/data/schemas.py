from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any


def now_text() -> str:
    return datetime.now().isoformat(timespec="seconds")


@dataclass(slots=True)
class RawDraw:
    issue_id: str
    draw_date: str
    front_sorted: tuple[int, int, int, int, int]
    back_sorted: tuple[int, int]
    front_order: tuple[int | None, int | None, int | None, int | None, int | None] = (None, None, None, None, None)
    back_order: tuple[int | None, int | None] = (None, None)
    has_true_front_order: bool = False
    has_true_back_order: bool = False
    has_true_order: bool = False
    order_source: str | None = None
    order_verified: bool = False
    pool_amount: float | None = None
    sales_amount: float | None = None
    ball_set_id: int | None = None
    machine_set_id: int | None = None
    machine_model: str | None = None
    machine_id: str | None = None
    prize_rule_mode: str | None = None
    prize_level_count: int | None = None
    prize_basic_payouts: dict[str, float] = field(default_factory=dict)
    prize_basic_counts: dict[str, int] = field(default_factory=dict)
    prize_additional_payouts: dict[str, float] = field(default_factory=dict)
    prize_additional_counts: dict[str, int] = field(default_factory=dict)
    source_url: str | None = None
    crawl_time: str = field(default_factory=now_text)
    crawl_status: str = "success"
    parser_version: str = "phase1-spider-v1"
    raw_payload: str | None = None
    ext_tags: dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=now_text)
    updated_at: str = field(default_factory=now_text)


@dataclass(slots=True)
class CleanDraw:
    issue_id: str
    draw_date: str
    front_sorted: tuple[int, int, int, int, int]
    back_sorted: tuple[int, int]
    front_order: tuple[int, ...] = ()
    back_order: tuple[int, ...] = ()
    has_true_front_order: bool = False
    has_true_back_order: bool = False
    has_true_order: bool = False
    order_source: str | None = None
    order_verified: bool = False
    pool_amount: float | None = None
    sales_amount: float | None = None
    ball_set_id: int | None = None
    machine_set_id: int | None = None
    machine_model: str | None = None
    machine_id: str | None = None
    prize_rule_mode: str | None = None
    prize_level_count: int | None = None
    prize_basic_payouts: dict[str, float] = field(default_factory=dict)
    prize_basic_counts: dict[str, int] = field(default_factory=dict)
    prize_additional_payouts: dict[str, float] = field(default_factory=dict)
    prize_additional_counts: dict[str, int] = field(default_factory=dict)
    source_url: str | None = None
    rule_version: str = "dlt-phase1-default"
    validation_errors: tuple[str, ...] = ()
    created_at: str = field(default_factory=now_text)
    updated_at: str = field(default_factory=now_text)
