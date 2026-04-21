from __future__ import annotations

from typing import Any


def resolve_recency_layers(
    recency_layers: list[dict[str, Any]] | tuple[dict[str, Any], ...] | None,
    *,
    default_window: int,
) -> list[dict[str, float]]:
    if not recency_layers:
        return []

    normalized: list[dict[str, float]] = []
    for item in list(recency_layers):
        if not isinstance(item, dict):
            continue
        window = int(item.get("window", 0) or 0)
        weight = float(item.get("weight", 0.0) or 0.0)
        if window <= 0 or weight <= 0:
            continue
        normalized.append(
            {
                "window": float(window),
                "weight": float(weight),
            }
        )

    normalized.sort(key=lambda item: int(item["window"]))
    if not normalized:
        return []

    max_window = int(normalized[-1]["window"])
    if max_window < int(default_window):
        normalized.append({"window": float(default_window), "weight": 1.0})
        normalized.sort(key=lambda item: int(item["window"]))
    return normalized


def recency_layer_weight(
    age: int,
    recency_layers: list[dict[str, float]],
) -> float:
    for item in recency_layers:
        if int(age) <= int(item["window"]):
            return float(item["weight"])
    return 0.0


def max_recency_window(
    recency_layers: list[dict[str, float]],
    *,
    default_window: int,
) -> int:
    if not recency_layers:
        return int(default_window)
    return max(int(item["window"]) for item in recency_layers)
