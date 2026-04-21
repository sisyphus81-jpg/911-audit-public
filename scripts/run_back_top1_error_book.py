from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.dlt_back.clean import attach_rule_versions, normalize_back_draw_rows
from src.dlt_back.io import file_sha256, load_clean_rows, resolve_source_file
from src.dlt_back.models import predict_pair_dirichlet, predict_pair_dual_layer
from src.utils import AppConfig, PathManager, setup_logging


def build_short30_main080_rows(draws) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    history_back: list[tuple[int, int]] = []
    for index, draw in enumerate(draws):
        if index >= 300:
            prediction = predict_pair_dirichlet(
                history_back,
                window=300,
                decay=0.01,
                gamma=1.0,
                topk=1,
                recency_layers=[
                    {"window": 30.0, "weight": 1.6},
                    {"window": 80.0, "weight": 1.0},
                    {"window": 300.0, "weight": 0.35},
                ],
            )
            rows.append(
                {
                    "issue_id": draw.issue_id,
                    "draw_date": draw.draw_date,
                    "truth_back": list(draw.back_numbers),
                    "pred_back": list(prediction.top1_pair),
                }
            )
        history_back.append(draw.back_numbers)
    return rows


def build_dual_layer_best_rows(draws) -> list[dict[str, object]]:
    latest = json.loads(
        (ROOT_DIR / "data" / "reports" / "back_top1_dual_layer_search" / "back_top1_dual_layer_search_latest.json").read_text(
            encoding="utf-8"
        )
    )
    params = dict(latest["best_case"]["params"])
    rows: list[dict[str, object]] = []
    history_back: list[tuple[int, int]] = []
    for index, draw in enumerate(draws):
        if index >= 300:
            prediction = predict_pair_dual_layer(
                history_back,
                pair_window=int(params["main_window"]),
                pair_decay=float(params["pair_decay"]),
                pair_gamma=float(params["pair_gamma"]),
                number_window=int(params["main_window"]),
                number_decay=float(params["number_decay"]),
                number_alpha=float(params["number_alpha"]),
                number_gap_beta=float(params["number_gap_beta"]),
                max_gap=int(params["max_gap"]),
                pair_blend=float(params["pair_blend"]),
                topk=1,
                recency_layers=list(params["recency_layers"]),
            )
            rows.append(
                {
                    "issue_id": draw.issue_id,
                    "draw_date": draw.draw_date,
                    "truth_back": list(draw.back_numbers),
                    "pred_back": list(prediction.top1_pair),
                }
            )
        history_back.append(draw.back_numbers)
    return rows


def summarize_rows(rows: list[dict[str, object]]) -> dict[str, object]:
    truth_counts: Counter[int] = Counter()
    pred_counts: Counter[int] = Counter()
    hit_counts: Counter[int] = Counter()
    missed_truth_counts: Counter[int] = Counter()
    false_positive_counts: Counter[int] = Counter()
    pair_miss_counts: Counter[str] = Counter()
    pair_false_counts: Counter[str] = Counter()
    exact_issue_count = 0
    one_hit_issue_count = 0
    zero_hit_issue_count = 0

    detailed_rows: list[dict[str, object]] = []
    for row in rows:
        truth = tuple(int(v) for v in row["truth_back"])
        pred = tuple(int(v) for v in row["pred_back"])
        truth_set = set(truth)
        pred_set = set(pred)
        hits = sorted(truth_set & pred_set)
        misses = sorted(truth_set - pred_set)
        falses = sorted(pred_set - truth_set)

        for number in truth:
            truth_counts.update([int(number)])
        for number in pred:
            pred_counts.update([int(number)])
        for number in hits:
            hit_counts.update([int(number)])
        for number in misses:
            missed_truth_counts.update([int(number)])
        for number in falses:
            false_positive_counts.update([int(number)])

        if len(hits) == 2:
            exact_issue_count += 1
        elif len(hits) == 1:
            one_hit_issue_count += 1
        else:
            zero_hit_issue_count += 1

        if misses:
            pair_miss_counts.update([" ".join(f"{int(v):02d}" for v in sorted(misses))])
        if falses:
            pair_false_counts.update([" ".join(f"{int(v):02d}" for v in sorted(falses))])

        detailed_rows.append(
            {
                "issue_id": row["issue_id"],
                "draw_date": row["draw_date"],
                "truth_back": list(truth),
                "pred_back": list(pred),
                "hit_count": len(hits),
                "hit_numbers": hits,
                "missed_truth_numbers": misses,
                "false_positive_numbers": falses,
            }
        )

    def rank_counter(counter: Counter[int]) -> list[dict[str, object]]:
        return [
            {"number": int(number), "count": int(count)}
            for number, count in sorted(counter.items(), key=lambda item: (-int(item[1]), int(item[0])))
        ]

    return {
        "issue_count": len(rows),
        "exact_issue_count": exact_issue_count,
        "one_hit_issue_count": one_hit_issue_count,
        "zero_hit_issue_count": zero_hit_issue_count,
        "truth_number_counts": rank_counter(truth_counts),
        "pred_number_counts": rank_counter(pred_counts),
        "hit_number_counts": rank_counter(hit_counts),
        "missed_truth_number_counts": rank_counter(missed_truth_counts),
        "false_positive_number_counts": rank_counter(false_positive_counts),
        "top_missed_truth_patterns": [
            {"pattern": pattern, "count": int(count)}
            for pattern, count in pair_miss_counts.most_common(10)
        ],
        "top_false_positive_patterns": [
            {"pattern": pattern, "count": int(count)}
            for pattern, count in pair_false_counts.most_common(10)
        ],
        "recent20_miss_rows": detailed_rows[-20:],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="后区第一注错题本")
    parser.add_argument("--target", default="short30_main080")
    args = parser.parse_args()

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
    rows = load_clean_rows(source_path)
    draws = normalize_back_draw_rows(rows, source_path, source_hash)
    draws = attach_rule_versions(draws, config.get("backtest.rule_versions", []))

    if str(args.target) == "dual_layer_best":
        issue_rows = build_dual_layer_best_rows(draws)
    else:
        issue_rows = build_short30_main080_rows(draws)

    payload = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "target": str(args.target),
        "all": summarize_rows(issue_rows),
        "recent100": summarize_rows(issue_rows[-100:]),
        "recent30": summarize_rows(issue_rows[-30:]),
        "recent10": summarize_rows(issue_rows[-10:]),
    }

    report_root = paths.reports_dir / "back_top1_error_book"
    report_root.mkdir(parents=True, exist_ok=True)
    latest_path = report_root / f"back_top1_error_book_{str(args.target)}_latest.json"
    latest_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
