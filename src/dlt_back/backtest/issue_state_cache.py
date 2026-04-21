from __future__ import annotations

import hashlib
import json
import math
import os
import pickle
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..models import predict_front_dirichlet, predict_pair_dirichlet
from ..types import BackDraw, FrontPrediction, ModelPrediction


STATE_CACHE_VERSION = 1


@dataclass(slots=True)
class FrontBackIssueState:
    truth_draw: BackDraw
    front_prediction: FrontPrediction
    back_prediction: ModelPrediction


def _normalize_cfg_payload(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _normalize_cfg_payload(item) for key, item in sorted(value.items(), key=lambda item: str(item[0]))}
    if isinstance(value, (list, tuple)):
        return [_normalize_cfg_payload(item) for item in value]
    return value


def _build_cache_path(
    *,
    cache_dir: Path,
    cache_name: str,
    source_hash: str,
    draw_count: int,
    min_train_draws: int,
    max_front_count: int,
    max_back_count: int,
    pair_cfg: dict[str, Any],
    front_cfg: dict[str, Any],
) -> Path:
    payload = {
        "version": STATE_CACHE_VERSION,
        "source_hash": str(source_hash),
        "draw_count": int(draw_count),
        "min_train_draws": int(min_train_draws),
        "max_front_count": int(max_front_count),
        "max_back_count": int(max_back_count),
        "pair_cfg": _normalize_cfg_payload(pair_cfg),
        "front_cfg": _normalize_cfg_payload(front_cfg),
    }
    digest = hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()[:16]
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir / f"{cache_name}_{digest}.pkl"


def _build_issue_state_chunk(
    *,
    draws: list[BackDraw],
    start_index: int,
    end_index: int,
    min_train_draws: int,
    pair_cfg: dict[str, Any],
    front_cfg: dict[str, Any],
    max_front_count: int,
    max_back_count: int,
) -> list[FrontBackIssueState]:
    if start_index >= end_index:
        return []

    history_back = [item.back_numbers for item in draws[:start_index]]
    history_front = [item.front_numbers for item in draws[:start_index] if len(item.front_numbers) == 5]
    states: list[FrontBackIssueState] = []

    for index in range(int(start_index), int(end_index)):
        truth_draw = draws[index]
        if len(history_front) >= int(min_train_draws):
            back_prediction = predict_pair_dirichlet(
                history_back,
                window=int(pair_cfg.get("window", 300)),
                decay=float(pair_cfg.get("decay", 0.01)),
                gamma=float(pair_cfg.get("gamma", 1.0)),
                topk=int(max_back_count),
                recency_layers=pair_cfg.get("recency_layers"),
            )
            front_prediction = predict_front_dirichlet(
                history_front,
                window=int(front_cfg.get("window", 300)),
                decay=float(front_cfg.get("decay", 0.01)),
                alpha=float(front_cfg.get("alpha", 1.0)),
                gap_beta=float(front_cfg.get("gap_beta", 0.2)),
                number_pool_size=int(front_cfg.get("number_pool_size", 8)),
                topk=int(max_front_count),
                recency_layers=front_cfg.get("recency_layers"),
            )
            states.append(
                FrontBackIssueState(
                    truth_draw=truth_draw,
                    front_prediction=front_prediction,
                    back_prediction=back_prediction,
                )
            )

        history_back.append(truth_draw.back_numbers)
        if len(truth_draw.front_numbers) == 5:
            history_front.append(truth_draw.front_numbers)

    return states


def _build_issue_state_chunk_entry(task: dict[str, Any]) -> list[FrontBackIssueState]:
    return _build_issue_state_chunk(**task)


def build_front_back_issue_states(
    *,
    draws: list[BackDraw],
    source_hash: str,
    min_train_draws: int,
    pair_cfg: dict[str, Any],
    front_cfg: dict[str, Any],
    max_front_count: int,
    max_back_count: int,
    cache_dir: Path | None = None,
    cache_name: str = "front_back_states",
    enable_cache: bool = True,
    workers: int = 1,
) -> list[FrontBackIssueState]:
    cache_path: Path | None = None
    if cache_dir is not None:
        cache_path = _build_cache_path(
            cache_dir=Path(cache_dir),
            cache_name=str(cache_name),
            source_hash=str(source_hash),
            draw_count=len(draws),
            min_train_draws=int(min_train_draws),
            max_front_count=int(max_front_count),
            max_back_count=int(max_back_count),
            pair_cfg=dict(pair_cfg),
            front_cfg=dict(front_cfg),
        )
        if enable_cache and cache_path.exists():
            with cache_path.open("rb") as handle:
                return pickle.load(handle)

    start_index = int(min_train_draws)
    if len(draws) <= start_index:
        return []

    max_workers = max(1, int(workers or 1))
    if max_workers <= 1:
        states = _build_issue_state_chunk(
            draws=draws,
            start_index=start_index,
            end_index=len(draws),
            min_train_draws=int(min_train_draws),
            pair_cfg=dict(pair_cfg),
            front_cfg=dict(front_cfg),
            max_front_count=int(max_front_count),
            max_back_count=int(max_back_count),
        )
    else:
        issue_count = len(draws) - start_index
        chunk_count = min(max_workers, max(1, issue_count))
        chunk_size = max(1, math.ceil(issue_count / chunk_count))
        tasks: list[dict[str, Any]] = []
        for chunk_start in range(start_index, len(draws), chunk_size):
            tasks.append(
                {
                    "draws": draws,
                    "start_index": int(chunk_start),
                    "end_index": int(min(len(draws), chunk_start + chunk_size)),
                    "min_train_draws": int(min_train_draws),
                    "pair_cfg": dict(pair_cfg),
                    "front_cfg": dict(front_cfg),
                    "max_front_count": int(max_front_count),
                    "max_back_count": int(max_back_count),
                }
            )
        try:
            with ProcessPoolExecutor(max_workers=max_workers) as executor:
                parts = list(executor.map(_build_issue_state_chunk_entry, tasks))
            states = [item for part in parts for item in part]
        except (PermissionError, OSError):
            states = _build_issue_state_chunk(
                draws=draws,
                start_index=start_index,
                end_index=len(draws),
                min_train_draws=int(min_train_draws),
                pair_cfg=dict(pair_cfg),
                front_cfg=dict(front_cfg),
                max_front_count=int(max_front_count),
                max_back_count=int(max_back_count),
            )

    if cache_path is not None and enable_cache:
        with cache_path.open("wb") as handle:
            pickle.dump(states, handle, protocol=pickle.HIGHEST_PROTOCOL)
    return states


def resolve_state_workers(
    config,
    *,
    default_value: int = 1,
) -> int:
    configured = config.get("backtest.state_cache_workers")
    if configured is not None:
        return max(1, int(configured))
    suggested = config.get("system.suggested_train_workers")
    if suggested is not None:
        return max(1, int(suggested))
    return max(1, int(default_value or os.cpu_count() or 1))
