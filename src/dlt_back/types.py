from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


Pair = tuple[int, int]
Front = tuple[int, int, int, int, int]


@dataclass(slots=True)
class BackDraw:
    issue_id: str
    draw_date: str
    back_numbers: Pair
    source_path: str
    source_hash: str
    rule_version_id: str = "default"
    front_numbers: tuple[int, int, int, int, int] = ()
    front_order: tuple[int, ...] = ()
    back_order: tuple[int, ...] = ()
    has_true_front_order: bool = False
    has_true_back_order: bool = False
    has_true_order: bool = False
    sales_amount: float | None = None
    pool_amount: float | None = None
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


@dataclass(slots=True)
class PairScore:
    pair: Pair
    score: float


@dataclass(slots=True)
class FrontScore:
    front: Front
    score: float


@dataclass(slots=True)
class ModelPrediction:
    model_name: str
    top1_pair: Pair
    topk_pairs: tuple[PairScore, ...]
    number_scores: dict[int, float] = field(default_factory=dict)
    pair_scores: dict[Pair, float] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class FrontPrediction:
    model_name: str
    top1_front: Front
    topk_fronts: tuple[FrontScore, ...]
    number_scores: dict[int, float] = field(default_factory=dict)
    front_scores: dict[Front, float] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class BacktestRecord:
    issue_id: str
    draw_date: str
    rule_version_id: str
    truth_pair: Pair
    pred_pair: Pair
    bhr: float
    full_hit: bool
    topk_hit: bool
    selected_method: str | None = None
    true_pair_score: float | None = None
    number_brier: float | None = None
    package_hit: bool | None = None
    topk_pairs: tuple[PairScore, ...] = ()


@dataclass(slots=True)
class BacktestResult:
    method_name: str
    source_file: str
    source_hash: str
    params: dict[str, Any]
    min_train_draws: int
    topk: int
    draw_count: int
    records: list[BacktestRecord]


@dataclass(slots=True)
class Package88Plan:
    pair_7p2: Pair
    numbers_6p3: tuple[int, int, int]
    singles_5pairs: tuple[Pair, ...]
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class ExpandedPackage88Bet:
    back_pair: Pair
    source: str


@dataclass(slots=True)
class FullTicket:
    front_numbers: Front
    back_numbers: Pair
    back_rank: int | None = None
    front_rank: int | None = None
