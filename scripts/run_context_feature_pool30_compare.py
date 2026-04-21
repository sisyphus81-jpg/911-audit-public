from __future__ import annotations

import json
import sys
import warnings
from datetime import datetime
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.run_backtest import build_hybrid_params, load_draws
from scripts.run_raw_pair_pool_random_compare import (
    _distribution_summary,
    _p_value_random_ge,
    _percentile_rank,
    _pool_metrics,
    _simulate_random_totals,
)
from src.dlt_back.features.ml_matrix import build_xgb_feature_rows
from src.dlt_back.models import fit_lightgbm_pair_model, mix_pair_predictions, predict_pair_dirichlet
from src.dlt_back.models.lightgbm_pair import predict_from_trained_lightgbm
from src.utils import AppConfig, PathManager, setup_logging


METRIC_NAMES = (
    "total_atomic_hit_count",
    "total_pair_hit_count",
    "total_full_hit_count",
    "issues_with_any_hit",
    "issues_with_full_cover",
)


def summarize_issue_rows(
    *,
    method_name: str,
    issue_rows: list[dict[str, object]],
    random_totals: dict[str, object],
) -> dict[str, object]:
    totals = {name: 0 for name in METRIC_NAMES}
    for row in issue_rows:
        for name in METRIC_NAMES:
            totals[name] += int(row[name])

    issue_count = len(issue_rows)
    summary = {
        "method_name": method_name,
        "issue_count": issue_count,
        "total_atomic_hit_count": totals["total_atomic_hit_count"],
        "total_pair_hit_count": totals["total_pair_hit_count"],
        "total_full_hit_count": totals["total_full_hit_count"],
        "issues_with_any_hit": totals["issues_with_any_hit"],
        "issues_with_full_cover": totals["issues_with_full_cover"],
        "avg_atomic_hits_per_issue": round(totals["total_atomic_hit_count"] / max(1, issue_count), 6),
        "issue_full_cover_rate": round(totals["issues_with_full_cover"] / max(1, issue_count), 6),
        "random_summary": {
            name: _distribution_summary(values)
            for name, values in random_totals.items()
        },
    }

    comparison = {}
    for name in METRIC_NAMES:
        comparison[f"{name}_percentile_vs_random"] = _percentile_rank(random_totals[name], totals[name])
        comparison[f"p_value_random_{name}_ge_strategy"] = _p_value_random_ge(random_totals[name], totals[name])
    summary["comparison"] = comparison
    return summary


def main() -> None:
    warnings.filterwarnings(
        "ignore",
        message="X does not have valid feature names, but LGBMClassifier was fitted with feature names",
    )

    config = AppConfig(ROOT_DIR)
    paths = PathManager(config)
    paths.ensure_dirs()
    setup_logging(paths.logs_dir, level=str(config.get("app.log_level", "INFO")))

    draws, source_path, source_hash = load_draws(config, None)
    min_train = int(config.get("backtest.min_train_draws", 300))
    topk = 30
    random_seed = int(config.get("backtest.random_seed", 42))

    hybrid_params = build_hybrid_params(config)
    pair_params = dict(hybrid_params["pair_params"])
    lgb_params = dict(hybrid_params["lgb_params"])
    blend = float(hybrid_params["blend"])

    X_base, y_base, _, _ = build_xgb_feature_rows(
        draws,
        min_train_draws=min_train,
        include_context_features=False,
    )
    X_order, y_order, _, _ = build_xgb_feature_rows(
        draws,
        min_train_draws=min_train,
        include_order_features=True,
        include_external_metadata=False,
    )
    X_external, y_external, _, _ = build_xgb_feature_rows(
        draws,
        min_train_draws=min_train,
        include_order_features=False,
        include_external_metadata=True,
    )
    X_context, y_context, _, _ = build_xgb_feature_rows(
        draws,
        min_train_draws=min_train,
        include_context_features=True,
    )
    if not (len(X_base) == len(X_order) == len(X_external) == len(X_context)):
        raise ValueError("feature rows length mismatch")

    test_draws = draws[min_train:]
    warmup_rows = int(lgb_params.get("min_train_rows", 1))
    retrain_every = int(lgb_params.get("retrain_every", 100))

    issue_rows = {
        "pair_dirichlet_30注": [],
        "轻树模型_旧特征_30注": [],
        "轻树模型_顺序特征_30注": [],
        "轻树模型_外部特征_30注": [],
        "轻树模型_新特征_30注": [],
        "混合模型_旧特征_30注": [],
        "混合模型_顺序特征_30注": [],
        "混合模型_外部特征_30注": [],
        "混合模型_新特征_30注": [],
    }

    model_base = None
    model_order = None
    model_external = None
    model_context = None
    class_index_map_base: dict[int, int] = {}
    class_index_map_order: dict[int, int] = {}
    class_index_map_external: dict[int, int] = {}
    class_index_map_context: dict[int, int] = {}

    for index, draw in enumerate(test_draws):
        history_pairs = [item.back_numbers for item in draws[: min_train + index]]
        pair_prediction = predict_pair_dirichlet(
            history_pairs,
            window=int(pair_params["window"]),
            decay=float(pair_params["decay"]),
            gamma=float(pair_params["gamma"]),
            topk=topk,
        )

        if index < warmup_rows:
            continue

        if model_base is None or (index - warmup_rows) % retrain_every == 0:
            model_base, class_index_map_base = fit_lightgbm_pair_model(
                X_base[:index],
                y_base[:index],
                random_state=random_seed,
                lgb_params=lgb_params,
            )
            model_order, class_index_map_order = fit_lightgbm_pair_model(
                X_order[:index],
                y_order[:index],
                random_state=random_seed,
                lgb_params=lgb_params,
            )
            model_external, class_index_map_external = fit_lightgbm_pair_model(
                X_external[:index],
                y_external[:index],
                random_state=random_seed,
                lgb_params=lgb_params,
            )
            model_context, class_index_map_context = fit_lightgbm_pair_model(
                X_context[:index],
                y_context[:index],
                random_state=random_seed,
                lgb_params=lgb_params,
            )

        lgb_base_prediction = predict_from_trained_lightgbm(
            model_base,
            X_base[index],
            topk=topk,
            class_index_map=class_index_map_base,
            meta={"variant": "base"},
        )
        lgb_context_prediction = predict_from_trained_lightgbm(
            model_context,
            X_context[index],
            topk=topk,
            class_index_map=class_index_map_context,
            meta={"variant": "context"},
        )
        lgb_order_prediction = predict_from_trained_lightgbm(
            model_order,
            X_order[index],
            topk=topk,
            class_index_map=class_index_map_order,
            meta={"variant": "order"},
        )
        lgb_external_prediction = predict_from_trained_lightgbm(
            model_external,
            X_external[index],
            topk=topk,
            class_index_map=class_index_map_external,
            meta={"variant": "external"},
        )

        hybrid_base_prediction = mix_pair_predictions(
            pair_prediction,
            lgb_base_prediction,
            blend=blend,
            topk=topk,
            meta={"variant": "hybrid_base"},
        )
        hybrid_context_prediction = mix_pair_predictions(
            pair_prediction,
            lgb_context_prediction,
            blend=blend,
            topk=topk,
            meta={"variant": "hybrid_context"},
        )
        hybrid_order_prediction = mix_pair_predictions(
            pair_prediction,
            lgb_order_prediction,
            blend=blend,
            topk=topk,
            meta={"variant": "hybrid_order"},
        )
        hybrid_external_prediction = mix_pair_predictions(
            pair_prediction,
            lgb_external_prediction,
            blend=blend,
            topk=topk,
            meta={"variant": "hybrid_external"},
        )

        prediction_map = {
            "pair_dirichlet_30注": pair_prediction,
            "轻树模型_旧特征_30注": lgb_base_prediction,
            "轻树模型_顺序特征_30注": lgb_order_prediction,
            "轻树模型_外部特征_30注": lgb_external_prediction,
            "轻树模型_新特征_30注": lgb_context_prediction,
            "混合模型_旧特征_30注": hybrid_base_prediction,
            "混合模型_顺序特征_30注": hybrid_order_prediction,
            "混合模型_外部特征_30注": hybrid_external_prediction,
            "混合模型_新特征_30注": hybrid_context_prediction,
        }

        for name, prediction in prediction_map.items():
            top_pairs = [tuple(sorted(item.pair)) for item in prediction.topk_pairs[:topk]]
            metrics = _pool_metrics(tuple(sorted(draw.back_numbers)), top_pairs)
            issue_rows[name].append(
                {
                    "issue_id": draw.issue_id,
                    "truth_pair": list(draw.back_numbers),
                    **metrics,
                }
            )

    if not issue_rows["混合模型_新特征_30注"]:
        raise RuntimeError("no issue rows generated")

    random_totals = _simulate_random_totals(
        issue_count=len(issue_rows["混合模型_新特征_30注"]),
        pool_size=topk,
        simulations=2000,
        seed=random_seed,
        issue_sample_count=30000,
    )

    summary = {
        "run_id": f"context_pool30_compare_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
        "source_file": str(source_path),
        "source_hash": source_hash,
        "min_train_draws": min_train,
        "pool_size": topk,
        "issue_count": len(issue_rows["混合模型_新特征_30注"]),
        "variants": [
            summarize_issue_rows(
                method_name=name,
                issue_rows=rows,
                random_totals=random_totals,
            )
            for name, rows in issue_rows.items()
        ],
    }

    report_dir = paths.reports_dir / "raw_pool_compare"
    report_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = report_dir / f"context_feature_pool30_compare_{stamp}.json"
    latest_path = report_dir / "context_feature_pool30_compare_latest.json"
    text = json.dumps(summary, ensure_ascii=False, indent=2)
    output_path.write_text(text, encoding="utf-8")
    latest_path.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
