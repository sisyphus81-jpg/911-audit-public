from __future__ import annotations

import argparse
import json
import sys
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.run_backtest import (
    build_adaptive_pair_hybrid_params,
    build_adaptive_pair_pool_params,
    build_adaptive_params,
    build_hybrid_params,
    build_package88_params,
    build_predictors,
    load_draws,
    run_method,
)
from src.dlt_back.generate.topk_pairs import ALL_BACK_PAIRS, marginal_number_scores_from_pair_scores
from src.dlt_back.generate.pool_profiles import build_pair_pool_by_profile
from src.dlt_back.metrics.bhr import back_hit_rate, full_hit
from src.utils import AppConfig, PathManager, setup_logging


METRIC_NAMES = (
    "total_atomic_hit_count",
    "total_pair_hit_count",
    "total_full_hit_count",
    "issues_with_any_hit",
    "issues_with_full_cover",
)


def _pool_metrics(
    truth_pair: tuple[int, int],
    pool_pairs: list[tuple[int, int]],
) -> dict[str, int]:
    atomic_hit_count = 0
    pair_hit_count = 0
    full_hit_count = 0

    for pair in pool_pairs:
        hit_score = back_hit_rate(truth_pair, pair)
        if hit_score <= 0:
            continue
        pair_hit_count += 1
        atomic_hit_count += int(round(hit_score * 2.0))
        if full_hit(truth_pair, pair):
            full_hit_count += 1

    return {
        "total_atomic_hit_count": int(atomic_hit_count),
        "total_pair_hit_count": int(pair_hit_count),
        "total_full_hit_count": int(full_hit_count),
        "issues_with_any_hit": int(pair_hit_count > 0),
        "issues_with_full_cover": int(full_hit_count > 0),
    }

def _build_strategy_issue_rows(
    result,
    *,
    pool_size: int,
    pool_profile: str,
    profile_source_limit: int,
    profile_head_keep: int,
    profile_tail_start: int,
    profile_coverage_bonus: float,
    profile_number_weight: float,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for record in result.records:
        prediction = type("PredictionRow", (), {})()
        prediction.model_name = record.selected_method or result.method_name
        prediction.top1_pair = tuple(sorted(record.pred_pair))
        prediction.topk_pairs = record.topk_pairs
        prediction.pair_scores = {tuple(sorted(item.pair)): float(item.score) for item in record.topk_pairs}
        prediction.number_scores = marginal_number_scores_from_pair_scores(prediction.pair_scores)
        prediction.meta = {}

        topk_pairs = build_pair_pool_by_profile(
            prediction,
            pool_size=pool_size,
            profile_name=pool_profile,
            source_limit=profile_source_limit,
            head_keep=profile_head_keep,
            tail_start=profile_tail_start,
            coverage_bonus=profile_coverage_bonus,
            number_weight=profile_number_weight,
        )
        if len(topk_pairs) < pool_size:
            raise ValueError(
                f"{result.method_name} 在 {record.issue_id} 只有 {len(topk_pairs)} 个候选，少于要求的 {pool_size} 个"
            )
        metrics = _pool_metrics(tuple(sorted(record.truth_pair)), topk_pairs)
        rows.append(
            {
                "issue_id": record.issue_id,
                "draw_date": record.draw_date,
                "truth_pair": list(record.truth_pair),
                "pool_pairs": [list(pair) for pair in topk_pairs],
                **metrics,
            }
        )
    return rows


def _sum_issue_rows(issue_rows: list[dict[str, object]]) -> dict[str, int]:
    totals = {name: 0 for name in METRIC_NAMES}
    for row in issue_rows:
        for name in METRIC_NAMES:
            totals[name] += int(row[name])
    return totals


def _distribution_summary(values: np.ndarray) -> dict[str, float]:
    if values.size == 0:
        return {
            "mean": 0.0,
            "stdev": 0.0,
            "min": 0.0,
            "p05": 0.0,
            "p25": 0.0,
            "p50": 0.0,
            "p75": 0.0,
            "p95": 0.0,
            "max": 0.0,
        }
    return {
        "mean": round(float(np.mean(values)), 6),
        "stdev": round(float(np.std(values, ddof=1)), 6) if values.size > 1 else 0.0,
        "min": round(float(np.min(values)), 6),
        "p05": round(float(np.quantile(values, 0.05)), 6),
        "p25": round(float(np.quantile(values, 0.25)), 6),
        "p50": round(float(np.quantile(values, 0.50)), 6),
        "p75": round(float(np.quantile(values, 0.75)), 6),
        "p95": round(float(np.quantile(values, 0.95)), 6),
        "max": round(float(np.max(values)), 6),
    }


def _build_random_issue_samples(
    *,
    pool_size: int,
    sample_count: int,
    seed: int,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    truth_pair = tuple(sorted(ALL_BACK_PAIRS[0]))
    pair_count = len(ALL_BACK_PAIRS)
    issue_samples = np.zeros((sample_count, len(METRIC_NAMES)), dtype=np.int16)

    for index in range(sample_count):
        picked_indices = rng.choice(pair_count, size=pool_size, replace=False)
        pool_pairs = [tuple(sorted(ALL_BACK_PAIRS[int(item)])) for item in picked_indices]
        metrics = _pool_metrics(truth_pair, pool_pairs)
        issue_samples[index] = np.array([metrics[name] for name in METRIC_NAMES], dtype=np.int16)

    return issue_samples


def _simulate_random_totals(
    *,
    issue_count: int,
    pool_size: int,
    simulations: int,
    seed: int,
    issue_sample_count: int,
) -> dict[str, np.ndarray]:
    issue_samples = _build_random_issue_samples(
        pool_size=pool_size,
        sample_count=issue_sample_count,
        seed=seed,
    )
    rng = np.random.default_rng(seed + 1)
    totals = np.zeros((simulations, len(METRIC_NAMES)), dtype=np.int32)
    batch_size = 128

    for start in range(0, simulations, batch_size):
        end = min(simulations, start + batch_size)
        batch = end - start
        sample_indices = rng.integers(0, len(issue_samples), size=(batch, issue_count))
        totals[start:end] = issue_samples[sample_indices].sum(axis=1)

    return {
        name: totals[:, index]
        for index, name in enumerate(METRIC_NAMES)
    }


def _percentile_rank(values: np.ndarray, target: int) -> float:
    if values.size == 0:
        return 0.0
    return round(float(np.mean(values <= target)), 6)


def _p_value_random_ge(values: np.ndarray, target: int) -> float:
    if values.size == 0:
        return 1.0
    return round(float((np.sum(values >= target) + 1) / (values.size + 1)), 6)


def _render_markdown(payload: dict[str, object]) -> str:
    config = payload["config"]
    strategy = payload["strategy_summary"]
    random_summary = payload["random_summary"]
    comparison = payload["comparison"]
    rows = [
        "# 后区原始候选池 vs 随机对照",
        "",
        f"- 方法：`{config['method_name']}`",
        f"- 期数范围：`{config['start_issue']}-{config['end_issue']}`",
        f"- 候选池大小：`{config['pool_size']}`",
        f"- 候选池画像：`{config['pool_profile']}`",
        f"- 真测试期数：`{config['issue_count']}`",
        f"- 随机模拟次数：`{config['simulations']}`",
        "",
        "## 策略",
        f"- 总原子命中数：`{strategy['total_atomic_hit_count']}`",
        f"- 总配对命中数：`{strategy['total_pair_hit_count']}`",
        f"- 总全中对数：`{strategy['total_full_hit_count']}`",
        f"- 有任意命中的期数：`{strategy['issues_with_any_hit']}`",
        f"- 全中落在池内的期数：`{strategy['issues_with_full_cover']}`",
        f"- 每期平均原子命中：`{strategy['avg_atomic_hits_per_issue']}`",
        f"- 每期全中覆盖率：`{strategy['issue_full_cover_rate']}`",
        "",
        "## 随机均值",
        f"- 总原子命中均值：`{random_summary['total_atomic_hit_count']['mean']}`",
        f"- 总配对命中均值：`{random_summary['total_pair_hit_count']['mean']}`",
        f"- 总全中对数均值：`{random_summary['total_full_hit_count']['mean']}`",
        f"- 有任意命中的期数均值：`{random_summary['issues_with_any_hit']['mean']}`",
        f"- 全中落在池内的期数均值：`{random_summary['issues_with_full_cover']['mean']}`",
        "",
        "## 对照",
        f"- 原子命中分位：`{comparison['total_atomic_hit_count_percentile_vs_random']}`",
        f"- 原子命中 p 值：`{comparison['p_value_random_total_atomic_hit_count_ge_strategy']}`",
        f"- 配对命中分位：`{comparison['total_pair_hit_count_percentile_vs_random']}`",
        f"- 配对命中 p 值：`{comparison['p_value_random_total_pair_hit_count_ge_strategy']}`",
        f"- 全中对数分位：`{comparison['total_full_hit_count_percentile_vs_random']}`",
        f"- 全中对数 p 值：`{comparison['p_value_random_total_full_hit_count_ge_strategy']}`",
        f"- 全中覆盖期数分位：`{comparison['issues_with_full_cover_percentile_vs_random']}`",
        f"- 全中覆盖期数 p 值：`{comparison['p_value_random_issues_with_full_cover_ge_strategy']}`",
    ]
    return "\n".join(rows) + "\n"


def _save_outputs(
    payload: dict[str, object],
    issue_rows: list[dict[str, object]],
    *,
    report_dir: Path,
) -> tuple[Path, Path, Path, Path]:
    report_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base_name = (
        f"{payload['config']['method_name']}_"
        f"{payload['config']['pool_profile']}_"
        f"pool{payload['config']['pool_size']}"
    )
    json_path = report_dir / f"{base_name}_{timestamp}.json"
    latest_json = report_dir / f"{base_name}_latest.json"
    md_path = report_dir / f"{base_name}_{timestamp}.md"
    latest_md = report_dir / f"{base_name}_latest.md"
    rows_path = report_dir / f"{base_name}_{timestamp}_issue_rows.jsonl"
    latest_rows = report_dir / f"{base_name}_latest_issue_rows.jsonl"

    json_text = json.dumps(payload, ensure_ascii=False, indent=2)
    md_text = _render_markdown(payload)
    for path in (json_path, latest_json):
        path.write_text(json_text, encoding="utf-8")
    for path in (md_path, latest_md):
        path.write_text(md_text, encoding="utf-8")
    for path in (rows_path, latest_rows):
        with path.open("w", encoding="utf-8") as handle:
            for row in issue_rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    return json_path, latest_json, md_path, latest_md


def main() -> None:
    warnings.filterwarnings(
        "ignore",
        message="X does not have valid feature names, but LGBMClassifier was fitted with feature names",
    )

    parser = argparse.ArgumentParser(description="后区原始候选池和随机同池大小对照")
    parser.add_argument(
        "--method",
        choices=[
            "ewma",
            "hazard",
            "pair_dirichlet",
            "adaptive_simple",
            "hybrid_pair_lgb",
            "adaptive_pair_hybrid",
            "adaptive_pair_pool",
        ],
        default="adaptive_pair_pool",
    )
    parser.add_argument("--pool-size", type=int, default=30)
    parser.add_argument("--source-file", default=None)
    parser.add_argument("--min-train", type=int, default=None)
    parser.add_argument("--simulations", type=int, default=3000)
    parser.add_argument("--issue-samples", type=int, default=50000)
    parser.add_argument("--pool-profile", choices=["score", "cover", "tail", "single"], default="score")
    parser.add_argument("--profile-source-limit", type=int, default=30)
    parser.add_argument("--profile-head-keep", type=int, default=4)
    parser.add_argument("--profile-tail-start", type=int, default=6)
    parser.add_argument("--profile-coverage-bonus", type=float, default=0.35)
    parser.add_argument("--profile-number-weight", type=float, default=0.2)
    args = parser.parse_args()

    config = AppConfig(ROOT_DIR)
    paths = PathManager(config)
    paths.ensure_dirs()
    setup_logging(paths.logs_dir, level=str(config.get("app.log_level", "INFO")))

    if args.min_train is not None:
        config.set("backtest.min_train_draws", int(args.min_train))
    config.set("backtest.topk", max(int(args.pool_size), int(args.profile_source_limit)))

    draws, source_path, source_hash = load_draws(config, args.source_file)
    predictors = build_predictors(config)
    adaptive_params = build_adaptive_params(config)
    hybrid_params = build_hybrid_params(config)
    adaptive_pair_hybrid_params = build_adaptive_pair_hybrid_params(config)
    adaptive_pair_pool_params = build_adaptive_pair_pool_params(config)
    package88_params = build_package88_params(config)

    result = run_method(
        args.method,
        draws=draws,
        source_path=source_path,
        source_hash=source_hash,
        config=config,
        predictors=predictors,
        adaptive_params=adaptive_params,
        hybrid_params=hybrid_params,
        adaptive_pair_hybrid_params=adaptive_pair_hybrid_params,
        adaptive_pair_pool_params=adaptive_pair_pool_params,
        package88_params=package88_params,
    )

    issue_rows = _build_strategy_issue_rows(
        result,
        pool_size=int(args.pool_size),
        pool_profile=str(args.pool_profile),
        profile_source_limit=int(args.profile_source_limit),
        profile_head_keep=int(args.profile_head_keep),
        profile_tail_start=int(args.profile_tail_start),
        profile_coverage_bonus=float(args.profile_coverage_bonus),
        profile_number_weight=float(args.profile_number_weight),
    )
    strategy_totals = _sum_issue_rows(issue_rows)
    random_totals = _simulate_random_totals(
        issue_count=len(issue_rows),
        pool_size=int(args.pool_size),
        simulations=max(1, int(args.simulations)),
        seed=int(config.get("backtest.random_seed", 42)),
        issue_sample_count=max(1000, int(args.issue_samples)),
    )

    strategy_summary = {
        **strategy_totals,
        "avg_atomic_hits_per_issue": round(strategy_totals["total_atomic_hit_count"] / max(1, len(issue_rows)), 6),
        "avg_pair_hits_per_issue": round(strategy_totals["total_pair_hit_count"] / max(1, len(issue_rows)), 6),
        "issue_any_hit_rate": round(strategy_totals["issues_with_any_hit"] / max(1, len(issue_rows)), 6),
        "issue_full_cover_rate": round(strategy_totals["issues_with_full_cover"] / max(1, len(issue_rows)), 6),
    }
    random_summary = {
        name: _distribution_summary(values)
        for name, values in random_totals.items()
    }
    comparison = {
        f"{name}_percentile_vs_random": _percentile_rank(random_totals[name], int(strategy_totals[name]))
        for name in METRIC_NAMES
    }
    comparison.update(
        {
            f"p_value_random_{name}_ge_strategy": _p_value_random_ge(
                random_totals[name],
                int(strategy_totals[name]),
            )
            for name in METRIC_NAMES
        }
    )

    payload = {
        "run_id": f"raw_pair_pool_random_compare_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "config": {
            "method_name": args.method,
            "pool_size": int(args.pool_size),
            "pool_profile": str(args.pool_profile),
            "profile_source_limit": int(args.profile_source_limit),
            "profile_head_keep": int(args.profile_head_keep),
            "profile_tail_start": int(args.profile_tail_start),
            "profile_coverage_bonus": float(args.profile_coverage_bonus),
            "profile_number_weight": float(args.profile_number_weight),
            "simulations": int(args.simulations),
            "issue_samples": int(args.issue_samples),
            "issue_count": len(issue_rows),
            "min_train_draws": int(config.get("backtest.min_train_draws", 300)),
            "start_issue": issue_rows[0]["issue_id"] if issue_rows else None,
            "end_issue": issue_rows[-1]["issue_id"] if issue_rows else None,
            "source_file": str(source_path),
            "source_hash": source_hash,
        },
        "strategy_summary": strategy_summary,
        "random_summary": random_summary,
        "comparison": comparison,
        "method_params": result.params,
    }

    report_dir = ROOT_DIR / "data" / "reports" / "raw_pool_compare"
    saved = _save_outputs(payload, issue_rows, report_dir=report_dir)
    print(json.dumps({"saved": [str(path) for path in saved]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
