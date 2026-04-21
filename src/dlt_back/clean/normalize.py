from __future__ import annotations

from pathlib import Path
from typing import Any

from ..types import BackDraw


def normalize_back_draw_rows(
    rows: list[dict[str, Any]],
    source_file: Path,
    source_hash: str,
) -> list[BackDraw]:
    by_issue: dict[str, BackDraw] = {}

    for row in rows:
        issue_id = str(row.get("issue_id", "")).strip()
        draw_date = str(row.get("draw_date", "")).strip()
        back_raw = row.get("back_sorted") or row.get("back_numbers")

        if not issue_id or not draw_date:
            continue
        if not isinstance(back_raw, (list, tuple)) or len(back_raw) != 2:
            continue

        try:
            back_numbers = tuple(sorted(int(value) for value in back_raw))
        except (TypeError, ValueError):
            continue

        if len(set(back_numbers)) != 2:
            continue
        if not all(1 <= value <= 12 for value in back_numbers):
            continue

        draw = BackDraw(
            issue_id=issue_id,
            draw_date=draw_date,
            back_numbers=back_numbers,
            source_path=str(source_file),
            source_hash=source_hash,
            front_numbers=tuple(int(value) for value in (row.get("front_sorted") or ())),
            front_order=tuple(int(value) for value in (row.get("front_order") or ())),
            back_order=tuple(int(value) for value in (row.get("back_order") or ())),
            has_true_front_order=bool(row.get("has_true_front_order", False)),
            has_true_back_order=bool(row.get("has_true_back_order", False)),
            has_true_order=bool(row.get("has_true_order", False)),
            sales_amount=float(row["sales_amount"]) if row.get("sales_amount") is not None else None,
            pool_amount=float(row["pool_amount"]) if row.get("pool_amount") is not None else None,
            ball_set_id=int(row["ball_set_id"]) if row.get("ball_set_id") is not None else None,
            machine_set_id=int(row["machine_set_id"]) if row.get("machine_set_id") is not None else None,
            machine_model=str(row["machine_model"]).strip() if row.get("machine_model") not in (None, "") else None,
            machine_id=str(row["machine_id"]).strip() if row.get("machine_id") not in (None, "") else None,
            prize_rule_mode=str(row["prize_rule_mode"]).strip() if row.get("prize_rule_mode") not in (None, "") else None,
            prize_level_count=int(row["prize_level_count"]) if row.get("prize_level_count") is not None else None,
            prize_basic_payouts={str(key): float(value) for key, value in (row.get("prize_basic_payouts") or {}).items()},
            prize_basic_counts={str(key): int(value) for key, value in (row.get("prize_basic_counts") or {}).items()},
            prize_additional_payouts={str(key): float(value) for key, value in (row.get("prize_additional_payouts") or {}).items()},
            prize_additional_counts={str(key): int(value) for key, value in (row.get("prize_additional_counts") or {}).items()},
        )

        existing = by_issue.get(issue_id)
        if existing and existing.back_numbers != draw.back_numbers:
            raise ValueError(f"conflicting back numbers for issue {issue_id}")
        by_issue[issue_id] = draw

    return sorted(
        by_issue.values(),
        key=lambda item: (int(item.issue_id), item.draw_date),
    )
