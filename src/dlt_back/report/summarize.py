from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from statistics import mean

import numpy as np

from ..baseline import monte_carlo_random88_pvalue, random88_expected_wbhr
from ..generate.topk_pairs import ALL_BACK_PAIRS
from ..types import BacktestRecord, BacktestResult


def random_baseline_bhr() -> float:
    return 1.0 / 6.0


def monte_carlo_random_pvalue(
    records: list[BacktestRecord],
    observed_bhr: float,
    *,
    runs: int,
    seed: int,
) -> float:
    if not records:
        return 1.0

    pair_to_index = {pair: index for index, pair in enumerate(ALL_BACK_PAIRS)}
    overlap = np.zeros((len(ALL_BACK_PAIRS), len(ALL_BACK_PAIRS)), dtype=float)
    for left_index, left_pair in enumerate(ALL_BACK_PAIRS):
        left_set = set(left_pair)
        for right_index, right_pair in enumerate(ALL_BACK_PAIRS):
            overlap[left_index, right_index] = len(left_set & set(right_pair)) / 2.0

    truth_indices = np.array([pair_to_index[tuple(sorted(record.truth_pair))] for record in records], dtype=int)
    rng = np.random.default_rng(seed)
    wins = 0
    for _ in range(max(1, int(runs))):
        pred_indices = rng.integers(0, len(ALL_BACK_PAIRS), size=len(records))
        bhr_value = float(np.mean(overlap[pred_indices, truth_indices]))
        if bhr_value >= observed_bhr:
            wins += 1
    return wins / max(1, int(runs))


def summarize_backtest(
    result: BacktestResult,
    *,
    monte_carlo_runs: int,
    random_seed: int,
) -> dict[str, object]:
    records = result.records
    bhr_values = [record.bhr for record in records]
    full_hits = [1.0 if record.full_hit else 0.0 for record in records]
    topk_hits = [1.0 if record.topk_hit else 0.0 for record in records]
    brier_values = [record.number_brier for record in records if record.number_brier is not None]
    true_pair_scores = [record.true_pair_score for record in records if record.true_pair_score is not None]
    package_hits = [1.0 if record.package_hit else 0.0 for record in records if record.package_hit is not None]

    observed_bhr = float(mean(bhr_values)) if bhr_values else 0.0
    primary_metric_name = str(result.params.get("primary_metric_name", "bhr"))
    primary_metric_label = str(result.params.get("primary_metric_label", primary_metric_name))
    random_strategy = str(result.params.get("random_baseline_strategy", "single_pair"))
    if random_strategy == "random88":
        baseline = float(result.params.get("random_baseline_value", random88_expected_wbhr()))
        pvalue = monte_carlo_random88_pvalue(
            observed_bhr,
            sample_size=len(records),
            runs=monte_carlo_runs,
            seed=random_seed,
        )
    else:
        baseline = float(result.params.get("random_baseline_value", random_baseline_bhr()))
        pvalue = monte_carlo_random_pvalue(
            records,
            observed_bhr,
            runs=monte_carlo_runs,
            seed=random_seed,
        )
    by_rule_version = summarize_segments(records, key_name="rule_version_id")
    by_year = summarize_segments(records, key_name="draw_year")
    prediction_diversity = summarize_prediction_diversity(records)

    summary = {
        "method_name": result.method_name,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "source_file": result.source_file,
        "source_hash": result.source_hash,
        "params": result.params,
        "primary_metric_name": primary_metric_name,
        "primary_metric_label": primary_metric_label,
        "min_train_draws": result.min_train_draws,
        "topk": result.topk,
        "draw_count": result.draw_count,
        "test_count": len(records),
        "bhr": observed_bhr,
        "random_baseline_bhr": baseline,
        "delta_vs_random": observed_bhr - baseline,
        "full_hit_rate": float(mean(full_hits)) if full_hits else 0.0,
        "topk_hit_rate": float(mean(topk_hits)) if topk_hits else 0.0,
        "avg_number_brier": float(mean(brier_values)) if brier_values else None,
        "avg_true_pair_log_loss": float(mean([-np.log(max(score, 1e-15)) for score in true_pair_scores])) if true_pair_scores else None,
        "last_100_bhr": rolling_tail_bhr(records, 100),
        "last_300_bhr": rolling_tail_bhr(records, 300),
        "last_500_bhr": rolling_tail_bhr(records, 500),
        "monte_carlo_pvalue_vs_random": pvalue,
        "prediction_diversity": prediction_diversity,
        "by_rule_version": by_rule_version,
        "by_year": by_year,
    }
    if primary_metric_name != "bhr":
        summary[f"{primary_metric_name}"] = observed_bhr
        summary[f"random_baseline_{primary_metric_name}"] = baseline
        summary[f"delta_vs_random_{primary_metric_name}"] = observed_bhr - baseline
        summary[f"last_100_{primary_metric_name}"] = summary["last_100_bhr"]
        summary[f"last_300_{primary_metric_name}"] = summary["last_300_bhr"]
        summary[f"last_500_{primary_metric_name}"] = summary["last_500_bhr"]
    if package_hits:
        summary["package_hit_rate"] = float(mean(package_hits))
    return summary


def summarize_segments(records: list[BacktestRecord], *, key_name: str) -> dict[str, dict[str, float]]:
    buckets: dict[str, list[BacktestRecord]] = {}
    for record in records:
        if key_name == "rule_version_id":
            key = record.rule_version_id
        elif key_name == "draw_year":
            key = record.draw_date[:4]
        else:
            raise ValueError(f"unsupported key_name: {key_name}")
        buckets.setdefault(key, []).append(record)

    summary: dict[str, dict[str, float]] = {}
    for key, bucket in sorted(buckets.items()):
        bhr_values = [record.bhr for record in bucket]
        full_hits = [1.0 if record.full_hit else 0.0 for record in bucket]
        topk_hits = [1.0 if record.topk_hit else 0.0 for record in bucket]
        item = {
            "count": float(len(bucket)),
            "bhr": float(mean(bhr_values)) if bhr_values else 0.0,
            "full_hit_rate": float(mean(full_hits)) if full_hits else 0.0,
            "topk_hit_rate": float(mean(topk_hits)) if topk_hits else 0.0,
        }
        package_hits = [1.0 if record.package_hit else 0.0 for record in bucket if record.package_hit is not None]
        if package_hits:
            item["package_hit_rate"] = float(mean(package_hits))
        summary[key] = item
    return summary


def rolling_tail_bhr(records: list[BacktestRecord], size: int) -> float | None:
    if len(records) < size:
        return None
    return float(mean(record.bhr for record in records[-size:]))


def summarize_prediction_diversity(records: list[BacktestRecord]) -> dict[str, object]:
    if not records:
        return {
            "unique_pair_count": 0,
            "unique_pair_ratio": 0.0,
            "pair_space_coverage": 0.0,
            "most_common_pair": None,
            "most_common_pair_count": 0,
            "most_common_pair_ratio": 0.0,
            "longest_same_pair_streak": 0,
            "pair_entropy": 0.0,
            "selected_method_counts": {},
            "selected_method_switches": 0,
        }

    counts: dict[tuple[int, int], int] = {}
    selected_method_counts: dict[str, int] = {}
    longest_streak = 0
    current_streak = 0
    previous_pair: tuple[int, int] | None = None
    previous_method: str | None = None
    selected_method_switches = 0

    for record in records:
        pair = tuple(sorted(record.pred_pair))
        counts[pair] = counts.get(pair, 0) + 1
        if record.selected_method:
            selected_method_counts[record.selected_method] = selected_method_counts.get(record.selected_method, 0) + 1
            if previous_method is not None and previous_method != record.selected_method:
                selected_method_switches += 1
            previous_method = record.selected_method

        if pair == previous_pair:
            current_streak += 1
        else:
            current_streak = 1
            previous_pair = pair
        longest_streak = max(longest_streak, current_streak)

    total = len(records)
    most_common_pair, most_common_count = max(counts.items(), key=lambda item: item[1])
    pair_entropy = 0.0
    for count in counts.values():
        probability = count / total
        pair_entropy -= probability * np.log2(probability)

    return {
        "unique_pair_count": len(counts),
        "unique_pair_ratio": len(counts) / total,
        "pair_space_coverage": len(counts) / len(ALL_BACK_PAIRS),
        "most_common_pair": list(most_common_pair),
        "most_common_pair_count": most_common_count,
        "most_common_pair_ratio": most_common_count / total,
        "longest_same_pair_streak": longest_streak,
        "pair_entropy": float(pair_entropy),
        "selected_method_counts": selected_method_counts,
        "selected_method_switches": selected_method_switches,
    }


def save_backtest_outputs(
    run_dir: Path,
    result: BacktestResult,
    summary: dict[str, object],
) -> tuple[Path, Path]:
    run_dir.mkdir(parents=True, exist_ok=True)
    summary_path = run_dir / f"{result.method_name}_summary.json"
    records_path = run_dir / f"{result.method_name}_records.jsonl"

    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    with records_path.open("w", encoding="utf-8") as handle:
        for record in result.records:
            handle.write(json.dumps(record_to_dict(record), ensure_ascii=False) + "\n")

    return summary_path, records_path


def record_to_dict(record: BacktestRecord) -> dict[str, object]:
    return {
        "issue_id": record.issue_id,
        "draw_date": record.draw_date,
        "rule_version_id": record.rule_version_id,
        "selected_method": record.selected_method,
        "truth_pair": list(record.truth_pair),
        "pred_pair": list(record.pred_pair),
        "bhr": record.bhr,
        "full_hit": record.full_hit,
        "topk_hit": record.topk_hit,
        "true_pair_score": record.true_pair_score,
        "number_brier": record.number_brier,
        "package_hit": record.package_hit,
        "topk_pairs": [
            {"pair": list(item.pair), "score": item.score}
            for item in record.topk_pairs
        ],
    }
