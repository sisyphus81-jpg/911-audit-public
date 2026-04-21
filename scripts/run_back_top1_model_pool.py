from __future__ import annotations

import json
import warnings
from datetime import datetime
from pathlib import Path
from statistics import mean
import sys

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.run_back_top1_search import build_back_cases
from scripts.run_front_back_pool30_compare import METRIC_NAMES, _evaluate_ticket_block
from src.dlt_back.backtest.issue_state_cache import build_front_back_issue_states, resolve_state_workers
from src.dlt_back.clean import attach_rule_versions, normalize_back_draw_rows
from src.dlt_back.features.ml_matrix import build_next_feature_row, build_xgb_feature_rows
from src.dlt_back.generate import choose_recent_variant, init_histories
from src.dlt_back.io import file_sha256, load_clean_rows, resolve_source_file
from src.dlt_back.models import predict_front_dirichlet, predict_pair_dirichlet
from src.dlt_back.models.catboost_pair import build_catboost_classifier, predict_from_trained_catboost
from src.dlt_back.models.lightgbm_pair import build_lightgbm_classifier, predict_from_trained_lightgbm
from src.dlt_back.single_ticket import evaluate_single_case_rows, single_case_score
from src.utils import AppConfig, PathManager, setup_logging


def load_backtest_candidate_records(path: Path, *, candidate_name: str) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        payload = json.loads(line)
        rows.append(
            {
                "issue_id": str(payload["issue_id"]),
                "draw_date": str(payload["draw_date"]),
                "truth_back": tuple(int(v) for v in payload["truth_pair"]),
                "pred_back": tuple(int(v) for v in payload["pred_pair"]),
                "total_back_atomic_hit_count": float(payload["bhr"]) * 2.0,
                "total_back_full_hit_count": 1.0 if bool(payload["full_hit"]) else 0.0,
                "candidate_name": str(candidate_name),
            }
        )
    return rows


def build_pair_candidate_rows(
    *,
    draws,
    source_hash: str,
    min_train_draws: int,
    pair_cfg: dict[str, object],
    front_cfg: dict[str, object],
    candidate_name: str,
    workers: int,
    cache_dir: Path,
) -> list[dict[str, object]]:
    states = build_front_back_issue_states(
        draws=draws,
        source_hash=source_hash,
        min_train_draws=int(min_train_draws),
        pair_cfg=dict(pair_cfg),
        front_cfg=dict(front_cfg),
        max_front_count=1,
        max_back_count=1,
        cache_dir=cache_dir,
        cache_name=f"back_top1_model_pool_{candidate_name}",
        enable_cache=True,
        workers=int(workers),
    )
    result = evaluate_single_case_rows(
        case_name=str(candidate_name),
        states=states,
        initial_history_fronts=[draw.front_numbers for draw in draws[:min_train_draws] if len(draw.front_numbers) == 5],
        back_weight=3.0,
        evaluate_ticket_block=_evaluate_ticket_block,
        metric_names=METRIC_NAMES,
        single_space_cfg={"enabled": False},
    )
    rows: list[dict[str, object]] = []
    for row in result["issue_rows"]:
        rows.append(
            {
                "issue_id": str(row["issue_id"]),
                "draw_date": str(row["draw_date"]),
                "truth_back": tuple(int(v) for v in row["truth_back"]),
                "pred_back": tuple(int(v) for v in row["ticket_back"]),
                "total_back_atomic_hit_count": float(row["total_back_atomic_hit_count"]),
                "total_back_full_hit_count": float(row["total_back_full_hit_count"]),
                "candidate_name": str(candidate_name),
            }
        )
    return rows


def fit_lightgbm_next_pair(
    draws,
    *,
    min_train_draws: int,
    random_seed: int,
) -> tuple[int, int]:
    X, y, _issue_ids, _feature_names = build_xgb_feature_rows(draws, min_train_draws=int(min_train_draws))
    unique_classes = sorted(set(int(item) for item in y.tolist()))
    local_to_original = {local_index: original_index for local_index, original_index in enumerate(unique_classes)}
    original_to_local = {original_index: local_index for local_index, original_index in local_to_original.items()}
    encoded_y = np.asarray([original_to_local[int(item)] for item in y.tolist()], dtype=np.int32)
    model = build_lightgbm_classifier(
        random_state=int(random_seed),
        n_estimators=80,
        learning_rate=0.05,
        num_leaves=31,
        max_depth=6,
        subsample=0.9,
        colsample_bytree=0.8,
        reg_lambda=2.0,
        num_classes=len(unique_classes),
    )
    warnings.filterwarnings(
        "ignore",
        message="X does not have valid feature names, but LGBMClassifier was fitted with feature names",
    )
    model.fit(X, encoded_y)
    next_row, _feature_names, _next_date = build_next_feature_row(draws)
    prediction = predict_from_trained_lightgbm(
        model,
        next_row,
        topk=1,
        class_index_map=local_to_original,
        meta={},
    )
    return tuple(int(v) for v in prediction.top1_pair)


def fit_catboost_next_pair(
    draws,
    *,
    min_train_draws: int,
    random_seed: int,
) -> tuple[int, int]:
    X, y, _issue_ids, _feature_names = build_xgb_feature_rows(draws, min_train_draws=int(min_train_draws))
    unique_classes = sorted(set(int(item) for item in y.tolist()))
    local_to_original = {local_index: original_index for local_index, original_index in enumerate(unique_classes)}
    original_to_local = {original_index: local_index for local_index, original_index in local_to_original.items()}
    encoded_y = np.asarray([original_to_local[int(item)] for item in y.tolist()], dtype=np.int32)
    model = build_catboost_classifier(
        random_state=int(random_seed),
        iterations=100,
        depth=4,
        learning_rate=0.03,
        l2_leaf_reg=10.0,
    )
    model.fit(X, encoded_y)
    next_row, _feature_names, _next_date = build_next_feature_row(draws)
    prediction = predict_from_trained_catboost(
        model,
        next_row,
        topk=1,
        class_index_map=local_to_original,
        meta={},
    )
    return tuple(int(v) for v in prediction.top1_pair)


def summarize_rows(rows: list[dict[str, object]], *, tail: int | None = None) -> dict[str, float]:
    part = rows[-tail:] if tail is not None else rows
    return {
        "issue_count": float(len(part)),
        "back_atomic": float(sum(float(row["total_back_atomic_hit_count"]) for row in part)),
        "back_full": float(sum(float(row["total_back_full_hit_count"]) for row in part)),
        "bhr": float(mean(float(row["total_back_atomic_hit_count"]) / 2.0 for row in part)) if part else 0.0,
    }


def main() -> None:
    config = AppConfig(ROOT_DIR)
    paths = PathManager(config)
    paths.ensure_dirs()
    setup_logging(paths.logs_dir, level=str(config.get("app.log_level", "INFO")))

    source_path = resolve_source_file(
        ROOT_DIR,
        source_file=None,
        pattern=str(config.get("backtest.source_pattern", "data/raw/dlt_clean_*.json")),
    )
    source_hash = file_sha256(source_path)
    raw_rows = load_clean_rows(source_path)
    draws = normalize_back_draw_rows(raw_rows, source_path, source_hash)
    draws = attach_rule_versions(draws, config.get("backtest.rule_versions", []))

    random_seed = int(config.get("backtest.random_seed", 42))
    min_train_draws = int(config.get("backtest.min_train_draws", 300))
    workers = int(resolve_state_workers(config, default_value=1))
    pair_cfg = dict(config.get("backtest.pair", {}))
    front_cfg = dict(config.get("backtest.front", {}))
    cases = build_back_cases(pair_cfg, front_cfg)
    short_case = next(case for case in cases if str(case["name"]) == "short30_main080")

    candidate_rows_by_name: dict[str, list[dict[str, object]]] = {
        "short30_main080": build_pair_candidate_rows(
            draws=draws,
            source_hash=source_hash,
            min_train_draws=min_train_draws,
            pair_cfg=dict(short_case["pair_cfg"]),
            front_cfg=dict(short_case["front_cfg"]),
            candidate_name="short30_main080",
            workers=min(4, max(1, int(workers))),
            cache_dir=paths.processed_dir / "state_cache",
        ),
        "lightgbm_pair": load_backtest_candidate_records(
            paths.reports_dir / "backtests" / "lightgbm_backtest_20260413_035246" / "lightgbm_pair_records.jsonl",
            candidate_name="lightgbm_pair",
        ),
        "catboost_pair": load_backtest_candidate_records(
            paths.reports_dir / "backtests" / "catboost_backtest_20260413_035213" / "catboost_pair_records.jsonl",
            candidate_name="catboost_pair",
        ),
    }

    common_issue_ids = None
    for rows in candidate_rows_by_name.values():
        issue_ids = {str(row["issue_id"]) for row in rows}
        common_issue_ids = issue_ids if common_issue_ids is None else (common_issue_ids & issue_ids)
    assert common_issue_ids is not None
    ordered_issue_ids = sorted(common_issue_ids)

    aligned_rows_by_name: dict[str, list[dict[str, object]]] = {}
    for name, rows in candidate_rows_by_name.items():
        row_map = {str(row["issue_id"]): row for row in rows if str(row["issue_id"]) in common_issue_ids}
        aligned_rows_by_name[name] = [row_map[issue_id] for issue_id in ordered_issue_ids]

    search_rows: list[dict[str, object]] = []
    best_payload: dict[str, object] | None = None
    for score_mode in ("back_exact", "back_atomic"):
        for lookback in (12, 24, 36, 60, 100):
            for min_history in (3, 6, 12):
                histories_all, _histories_by_rule = init_histories(list(aligned_rows_by_name.keys()))
                chosen_rows: list[dict[str, object]] = []
                chosen_counts: dict[str, int] = {name: 0 for name in aligned_rows_by_name.keys()}
                for issue_index, issue_id in enumerate(ordered_issue_ids):
                    chosen_name, recent_avgs = choose_recent_variant(
                        histories_all,
                        fallback_name="short30_main080",
                        lookback=int(lookback),
                        min_history=int(min_history),
                    )
                    for name, rows in aligned_rows_by_name.items():
                        row = rows[issue_index]
                        score_value = single_case_score(
                            {
                                "total_back_atomic_hit_count": row["total_back_atomic_hit_count"],
                                "total_back_full_hit_count": row["total_back_full_hit_count"],
                                "total_front_hit_count": 0.0,
                                "ticket_profit": 0.0,
                                "sum_best_ticket_priority_score": 0.0,
                            },
                            score_mode=str(score_mode),
                            priority_bonus=0.0,
                        )
                        histories_all[name].append(score_value)
                        if name == chosen_name:
                            chosen_counts[name] += 1
                            chosen_rows.append(
                                {
                                    **row,
                                    "chosen_name": str(chosen_name),
                                    "recent_avgs": recent_avgs,
                                }
                            )

                summary = summarize_rows(chosen_rows)
                tail100 = summarize_rows(chosen_rows, tail=100)
                tail300 = summarize_rows(chosen_rows, tail=300)
                payload = {
                    "score_mode": str(score_mode),
                    "lookback": int(lookback),
                    "min_history": int(min_history),
                    "summary": summary,
                    "tail100": tail100,
                    "tail300": tail300,
                    "chosen_counts": dict(sorted(chosen_counts.items())),
                }
                search_rows.append(payload)
                if best_payload is None or (
                    float(summary["back_full"]),
                    float(summary["back_atomic"]),
                    float(tail100["back_full"]),
                    float(tail100["back_atomic"]),
                ) > (
                    float(best_payload["summary"]["back_full"]),
                    float(best_payload["summary"]["back_atomic"]),
                    float(best_payload["tail100"]["back_full"]),
                    float(best_payload["tail100"]["back_atomic"]),
                ):
                    best_payload = payload

    assert best_payload is not None

    histories_all, _histories_by_rule = init_histories(list(aligned_rows_by_name.keys()))
    selected_rows: list[dict[str, object]] = []
    for issue_index, issue_id in enumerate(ordered_issue_ids):
        chosen_name, recent_avgs = choose_recent_variant(
            histories_all,
            fallback_name="short30_main080",
            lookback=int(best_payload["lookback"]),
            min_history=int(best_payload["min_history"]),
        )
        for name, rows in aligned_rows_by_name.items():
            row = rows[issue_index]
            score_value = single_case_score(
                {
                    "total_back_atomic_hit_count": row["total_back_atomic_hit_count"],
                    "total_back_full_hit_count": row["total_back_full_hit_count"],
                    "total_front_hit_count": 0.0,
                    "ticket_profit": 0.0,
                    "sum_best_ticket_priority_score": 0.0,
                },
                score_mode=str(best_payload["score_mode"]),
                priority_bonus=0.0,
            )
            histories_all[name].append(score_value)
            if name == chosen_name:
                selected_rows.append({**row, "chosen_name": chosen_name, "recent_avgs": recent_avgs})

    latest_issue_id = draws[-1].issue_id
    prediction_issue_id = str(int(latest_issue_id) + 1).zfill(len(latest_issue_id))
    next_chosen_name, next_recent_avgs = choose_recent_variant(
        histories_all,
        fallback_name="short30_main080",
        lookback=int(best_payload["lookback"]),
        min_history=int(best_payload["min_history"]),
    )
    next_back_pair_map = {
        "short30_main080": predict_pair_dirichlet(
            [draw.back_numbers for draw in draws],
            window=int(short_case["pair_cfg"].get("window", 300)),
            decay=float(short_case["pair_cfg"].get("decay", 0.01)),
            gamma=float(short_case["pair_cfg"].get("gamma", 1.0)),
            topk=1,
            recency_layers=short_case["pair_cfg"].get("recency_layers"),
        ).top1_pair,
        "lightgbm_pair": fit_lightgbm_next_pair(draws, min_train_draws=min_train_draws, random_seed=random_seed),
        "catboost_pair": fit_catboost_next_pair(draws, min_train_draws=min_train_draws, random_seed=random_seed),
    }
    front_prediction = predict_front_dirichlet(
        [draw.front_numbers for draw in draws if len(draw.front_numbers) == 5],
        window=int(front_cfg.get("window", 300)),
        decay=float(front_cfg.get("decay", 0.01)),
        alpha=float(front_cfg.get("alpha", 1.0)),
        gap_beta=float(front_cfg.get("gap_beta", 0.2)),
        number_pool_size=int(front_cfg.get("number_pool_size", 8)),
        topk=1,
        recency_layers=front_cfg.get("recency_layers"),
    )

    candidate_summaries = {
        name: {
            "all": summarize_rows(rows),
            "tail100": summarize_rows(rows, tail=100),
            "tail300": summarize_rows(rows, tail=300),
        }
        for name, rows in aligned_rows_by_name.items()
    }

    payload = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "source_file": str(source_path),
        "source_hash": source_hash,
        "issue_count": len(ordered_issue_ids),
        "candidate_names": list(aligned_rows_by_name.keys()),
        "candidate_summaries": candidate_summaries,
        "search_rows": sorted(
            search_rows,
            key=lambda item: (
                float(item["summary"]["back_full"]),
                float(item["summary"]["back_atomic"]),
                float(item["tail100"]["back_full"]),
                float(item["tail100"]["back_atomic"]),
            ),
            reverse=True,
        ),
        "best_pool": best_payload,
        "next_prediction": {
            "issue_id": prediction_issue_id,
            "chosen_name": str(next_chosen_name),
            "recent_avgs": next_recent_avgs,
            "ticket1": {
                "front": list(front_prediction.top1_front),
                "back": list(next_back_pair_map[str(next_chosen_name)]),
            },
            "back_candidates": {name: list(pair) for name, pair in next_back_pair_map.items()},
        },
    }

    report_root = paths.reports_dir / "back_top1_model_pool"
    report_root.mkdir(parents=True, exist_ok=True)
    run_path = report_root / f"back_top1_model_pool_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    latest_path = report_root / "back_top1_model_pool_latest.json"
    run_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    latest_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    prediction_path = paths.reports_dir / "predictions" / f"predict_{prediction_issue_id}_back_top1_model_pool.json"
    prediction_path.write_text(
        json.dumps(
            {
                "created_at": payload["created_at"],
                "prediction_issue_id": prediction_issue_id,
                "chosen_name": payload["next_prediction"]["chosen_name"],
                "recent_avgs": payload["next_prediction"]["recent_avgs"],
                "ticket1": payload["next_prediction"]["ticket1"],
                "back_candidates": payload["next_prediction"]["back_candidates"],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
