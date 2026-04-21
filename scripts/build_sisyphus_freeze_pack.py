from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, OrderedDict
from datetime import datetime
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.run_window_combo_feature_top3_exact import hist_draws  # noqa: E402
from src.dlt_back.clean import attach_rule_versions, normalize_back_draw_rows  # noqa: E402
from src.dlt_back.generate.topk_pairs import ALL_BACK_PAIRS  # noqa: E402
from src.dlt_back.io import file_sha256, load_clean_rows, resolve_source_file  # noqa: E402
from src.dlt_back.models.front_dirichlet import predict_front_dirichlet  # noqa: E402
from src.dlt_back.models.pair_dirichlet import predict_pair_dirichlet  # noqa: E402
from src.utils import AppConfig, PathManager, setup_logging  # noqa: E402


FEATURE_REPORT = ROOT_DIR / "data" / "reports" / "window_combo_feature_top3_exact" / "window_combo_feature_top3_exact_latest.json"
ENTITY_REPORT = ROOT_DIR / "data" / "reports" / "window_combo_entity_feature_exact" / "window_combo_entity_feature_exact_latest.json"
ENTITY_ONLY_REPORT = ROOT_DIR / "data" / "reports" / "window_combo_entity_only_exact" / "window_combo_entity_only_exact_latest.json"
REPEAT_REPORT = ROOT_DIR / "data" / "reports" / "window_combo_repeat_feature_exact" / "window_combo_repeat_feature_exact_latest.json"
REPEAT_ONLY_REPORT = ROOT_DIR / "data" / "reports" / "window_combo_repeat_only_exact" / "window_combo_repeat_only_exact_latest.json"
SUMSPAN_REPORT = ROOT_DIR / "data" / "reports" / "window_combo_sumspan_feature_exact" / "window_combo_sumspan_feature_exact_latest.json"
TREND_REPORTS = {
    "independent": ROOT_DIR
    / "data"
    / "reports"
    / "window_combo_trend_feature_ablation_exact"
    / "independent"
    / "window_combo_trend_feature_ablation_exact_latest.json",
    "tail202": ROOT_DIR
    / "data"
    / "reports"
    / "window_combo_trend_feature_ablation_exact"
    / "tail202"
    / "window_combo_trend_feature_ablation_exact_latest.json",
    "tail202_entity012": ROOT_DIR
    / "data"
    / "reports"
    / "window_combo_trend_feature_ablation_exact"
    / "tail202_entity012"
    / "window_combo_trend_feature_ablation_exact_latest.json",
    "tail202_entity097": ROOT_DIR
    / "data"
    / "reports"
    / "window_combo_trend_feature_ablation_exact"
    / "tail202_entity097"
    / "window_combo_trend_feature_ablation_exact_latest.json",
}
PREDICTOR_ROOT = ROOT_DIR / "judge_agent" / "CodexPredictor"
LEGACY_SISYPHUS_ROOT = ROOT_DIR / "judge_agent" / "Sisyphus"

# Backward-compatible name for older helper scripts that import SISYPHUS_ROOT.
SISYPHUS_ROOT = PREDICTOR_ROOT
INVALID_SAMPLE_PATH = PREDICTOR_ROOT / "memory" / "invalid_samples.json"
TRUSTED_SIGNAL_REGISTRY_PATH = PREDICTOR_ROOT / "memory" / "trusted_signal_registry.json"
LEGACY_TRUSTED_SIGNAL_REGISTRY_PATH = LEGACY_SISYPHUS_ROOT / "memory" / "trusted_signal_registry.json"

WINDOW_VALUE_MAP = {
    "draw4": 4,
    "draw44": 44,
    "draw52": 52,
    "draw53": 53,
    "draw54": 54,
    "draw55": 55,
    "draw56": 56,
    "draw57": 57,
    "draw58": 58,
    "draw59": 59,
}


def load_json(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def load_trusted_signal_registry() -> dict[str, object]:
    if TRUSTED_SIGNAL_REGISTRY_PATH.exists():
        return load_json(TRUSTED_SIGNAL_REGISTRY_PATH)
    if LEGACY_TRUSTED_SIGNAL_REGISTRY_PATH.exists():
        return load_json(LEGACY_TRUSTED_SIGNAL_REGISTRY_PATH)
    return {
        "version": 1,
        "signals": [],
        "notes": "No trusted signal registry has been written yet.",
    }


def find_draw_index(draws, issue_id: str) -> int:
    for idx, draw in enumerate(draws):
        if str(draw.issue_id) == str(issue_id):
            return idx
    raise ValueError(f"issue {issue_id} not found")


def sorted_unique_digits(numbers: list[int] | tuple[int, ...]) -> list[int]:
    return sorted({int(value) % 10 for value in numbers})


def sorted_unique_values(numbers: list[int] | tuple[int, ...]) -> list[int]:
    return sorted({int(value) for value in numbers})


def longest_run(values: list[int]) -> int:
    if not values:
        return 0
    best = 1
    current = 1
    for left, right in zip(values, values[1:]):
        if right == left + 1:
            current += 1
            if current > best:
                best = current
        else:
            current = 1
    return best


def group_count(values: list[int]) -> int:
    if not values:
        return 0
    groups = 1
    for left, right in zip(values, values[1:]):
        if right != left + 1:
            groups += 1
    return groups


def front_entity_pattern(front: list[int] | tuple[int, ...]) -> str:
    values = sorted(int(v) for v in front)
    runs: list[int] = []
    current = 1
    for left, right in zip(values, values[1:]):
        if right == left + 1:
            current += 1
        else:
            runs.append(current)
            current = 1
    runs.append(current)
    runs.sort(reverse=True)
    return "+".join(str(v) for v in runs)


def has_cross_tail_bridge(front: list[int] | tuple[int, ...], back: list[int] | tuple[int, ...]) -> bool:
    front_digits = {int(value) % 10 for value in front}
    back_digits = {int(value) % 10 for value in back}
    for digit in range(9):
        if ((digit in front_digits) and ((digit + 1) in back_digits)) or (((digit + 1) in front_digits) and (digit in back_digits)):
            return True
    return False


def has_cross_entity_bridge(front: list[int] | tuple[int, ...], back: list[int] | tuple[int, ...]) -> bool:
    front_values = {int(value) for value in front}
    for value in back:
        iv = int(value)
        if (iv - 1) in front_values or (iv + 1) in front_values:
            return True
    return False


def pair_occurrence_counts(draws, lookback: int) -> Counter[tuple[int, int]]:
    window = draws[-lookback:] if len(draws) >= lookback else draws
    counter: Counter[tuple[int, int]] = Counter()
    for draw in window:
        counter[tuple(sorted(int(v) for v in draw.back_numbers))] += 1
    return counter


def number_occurrence_counts(draws, lookback: int) -> Counter[int]:
    window = draws[-lookback:] if len(draws) >= lookback else draws
    counter: Counter[int] = Counter()
    for draw in window:
        for value in draw.front_numbers:
            counter[int(value)] += 1
    return counter


def top_counter_rows(counter: Counter, limit: int = 10) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for key, count in counter.most_common(limit):
        rows.append({"value": list(key) if isinstance(key, tuple) else key, "count": int(count)})
    return rows


def distribution_rows(values: list[object], limit: int | None = None) -> list[dict[str, object]]:
    counter = Counter(values)
    items = sorted(counter.items(), key=lambda item: (-item[1], str(item[0])))
    if limit is not None:
        items = items[:limit]
    rows = []
    for key, count in items:
        rows.append({"value": key, "count": int(count)})
    return rows


def safe_load_json(path: Path) -> dict[str, object] | None:
    if not path.exists():
        return None
    return load_json(path)


COMPACT_RESULT_KEYS = [
    "window_combo_id",
    "window_combo_name",
    "window_keys",
    "combo_id",
    "combo_name",
    "feature_keys",
    "issue_count",
    "total_profit",
    "roi",
    "winning_ticket_count",
    "prize_counts_named",
    "atomic_counts",
    "total_front_hit_count",
    "total_back_atomic_hit_count",
    "total_back_full_hit_count",
    "high_grade_hit_count",
    "best_issue",
    "total_priority_score",
]


def compact_result_row(row: dict[str, object] | None) -> dict[str, object] | None:
    if not isinstance(row, dict):
        return None
    return {key: row.get(key) for key in COMPACT_RESULT_KEYS if key in row}


def compact_best(report: dict[str, object] | None, period: str) -> dict[str, object] | None:
    if not report:
        return None
    section = report.get(period)
    if not isinstance(section, dict):
        return None
    best = section.get("best")
    return compact_result_row(best if isinstance(best, dict) else None)


def top_front_by_window(front_rows: list[dict[str, object]], active_windows: list[str], limit: int = 8) -> dict[str, list[dict[str, object]]]:
    output: dict[str, list[dict[str, object]]] = {}
    for window in active_windows:
        rows = []
        for row in front_rows:
            window_scores = row.get("window_scores", {})
            if not isinstance(window_scores, dict):
                continue
            rows.append(
                {
                    "number": int(row["number"]),
                    "window_score": float(window_scores.get(window, 0.0)),
                    "aggregate_rank": int(row["rank"]),
                    "in_prev1": bool(row.get("in_prev1", False)),
                    "in_prev4_union": bool(row.get("in_prev4_union", False)),
                }
            )
        rows.sort(key=lambda item: (-item["window_score"], item["number"]))
        output[window] = rows[:limit]
    return output


def top_back_by_window(back_rows: list[dict[str, object]], active_windows: list[str], limit: int = 8) -> dict[str, list[dict[str, object]]]:
    output: dict[str, list[dict[str, object]]] = {}
    for window in active_windows:
        rows = []
        for row in back_rows:
            window_scores = row.get("window_scores", {})
            if not isinstance(window_scores, dict):
                continue
            rows.append(
                {
                    "pair": list(row["pair"]),
                    "window_score": float(window_scores.get(window, 0.0)),
                    "aggregate_rank": int(row["rank"]),
                    "is_prev1_pair": bool(row.get("is_prev1_pair", False)),
                }
            )
        rows.sort(key=lambda item: (-item["window_score"], item["pair"]))
        output[window] = rows[:limit]
    return output


def clean_release_candidates(front_rows: list[dict[str, object]], limit: int = 20) -> dict[str, object]:
    candidates = []
    for row in front_rows:
        if bool(row.get("in_prev1", False)):
            continue
        if bool(row.get("in_prev4_union", False)):
            continue
        candidates.append(
            {
                "number": int(row["number"]),
                "rank": int(row["rank"]),
                "aggregate_score": float(row["aggregate_score"]),
                "recent_count_prev4": int(row.get("recent_count_prev4", 0)),
                "recent_count_prev10": int(row.get("recent_count_prev10", 0)),
                "recent_count_prev30": int(row.get("recent_count_prev30", 0)),
                "segment_tags": row.get("segment_tags", {}),
            }
        )
    by_segment = {
        "digit": [item for item in candidates if item["segment_tags"].get("digit")],
        "middle": [
            item
            for item in candidates
            if not item["segment_tags"].get("digit")
            and not item["segment_tags"].get("seg20")
            and not item["segment_tags"].get("seg30")
        ],
        "seg20": [item for item in candidates if item["segment_tags"].get("seg20")],
        "seg30": [item for item in candidates if item["segment_tags"].get("seg30")],
    }
    return {
        "definition": "不在上一期、不在近4期并集的前区号码；用于审查去热/释放方向，不是候选票。",
        "top_clean_by_rank": candidates[:limit],
        "by_segment": {key: values[:limit] for key, values in by_segment.items()},
    }


def back_singleton_support(back_rows: list[dict[str, object]], top_pair_limit: int = 30) -> list[dict[str, object]]:
    support = {
        number: {
            "number": number,
            "aggregate_pair_score_sum": 0.0,
            "top30_pair_count": 0,
            "best_pair_rank": None,
            "best_pair": None,
            "prev1_pair_count": 0,
            "recent_count_prev4_sum": 0,
            "recent_count_prev10_sum": 0,
        }
        for number in range(1, 13)
    }
    for row in back_rows:
        pair = [int(v) for v in row["pair"]]
        rank = int(row["rank"])
        score = float(row["aggregate_score"])
        for number in pair:
            support[number]["aggregate_pair_score_sum"] += score
            if rank <= top_pair_limit:
                support[number]["top30_pair_count"] += 1
                support[number]["recent_count_prev4_sum"] += int(row.get("recent_count_prev4", 0))
                support[number]["recent_count_prev10_sum"] += int(row.get("recent_count_prev10", 0))
                if bool(row.get("is_prev1_pair", False)):
                    support[number]["prev1_pair_count"] += 1
            if support[number]["best_pair_rank"] is None or rank < support[number]["best_pair_rank"]:
                support[number]["best_pair_rank"] = rank
                support[number]["best_pair"] = pair
    rows = list(support.values())
    rows.sort(
        key=lambda item: (
            -float(item["aggregate_pair_score_sum"]),
            int(item["best_pair_rank"]) if item["best_pair_rank"] is not None else 999,
            int(item["number"]),
        )
    )
    for rank, item in enumerate(rows, start=1):
        item["singleton_support_rank"] = rank
        item["aggregate_pair_score_sum"] = round(float(item["aggregate_pair_score_sum"]), 12)
    return rows


def overlap_count(values: list[int] | tuple[int, ...], prior_values: set[int]) -> int:
    return int(sum(1 for value in values if int(value) in prior_values))


def repeat_profile(history_draws, lookback: int) -> dict[str, object]:
    start = max(1, len(history_draws) - lookback)
    front_prev1: list[int] = []
    front_prev2: list[int] = []
    front_prev4: list[int] = []
    back_prev1: list[int] = []
    back_prev2: list[int] = []
    back_prev4: list[int] = []
    for idx in range(start, len(history_draws)):
        draw = history_draws[idx]
        prev1_front = {int(v) for v in history_draws[idx - 1].front_numbers}
        prev1_back = {int(v) for v in history_draws[idx - 1].back_numbers}
        prev2_front = {
            int(v)
            for prior in history_draws[max(0, idx - 2) : idx]
            for v in prior.front_numbers
        }
        prev2_back = {
            int(v)
            for prior in history_draws[max(0, idx - 2) : idx]
            for v in prior.back_numbers
        }
        prev4_front = {
            int(v)
            for prior in history_draws[max(0, idx - 4) : idx]
            for v in prior.front_numbers
        }
        prev4_back = {
            int(v)
            for prior in history_draws[max(0, idx - 4) : idx]
            for v in prior.back_numbers
        }
        front_prev1.append(overlap_count(draw.front_numbers, prev1_front))
        front_prev2.append(overlap_count(draw.front_numbers, prev2_front))
        front_prev4.append(overlap_count(draw.front_numbers, prev4_front))
        back_prev1.append(overlap_count(draw.back_numbers, prev1_back))
        back_prev2.append(overlap_count(draw.back_numbers, prev2_back))
        back_prev4.append(overlap_count(draw.back_numbers, prev4_back))
    return {
        "lookback": lookback,
        "front_repeat_prev1_distribution": distribution_rows(front_prev1),
        "front_repeat_prev2_union_distribution": distribution_rows(front_prev2),
        "front_repeat_prev4_union_distribution": distribution_rows(front_prev4),
        "back_repeat_prev1_distribution": distribution_rows(back_prev1),
        "back_repeat_prev2_union_distribution": distribution_rows(back_prev2),
        "back_repeat_prev4_union_distribution": distribution_rows(back_prev4),
    }


def build_module_signal_snapshot(
    *,
    issue_id: str,
    history_draws,
    active_windows: list[str],
    front_rows: list[dict[str, object]],
    back_rows: list[dict[str, object]],
    structure_signals: dict[str, object],
    risk_signals: dict[str, object],
) -> dict[str, object]:
    feature_report = safe_load_json(FEATURE_REPORT)
    entity_report = safe_load_json(ENTITY_REPORT)
    entity_only_report = safe_load_json(ENTITY_ONLY_REPORT)
    repeat_report = safe_load_json(REPEAT_REPORT)
    repeat_only_report = safe_load_json(REPEAT_ONLY_REPORT)
    sumspan_report = safe_load_json(SUMSPAN_REPORT)
    trend_reports = {name: safe_load_json(path) for name, path in TREND_REPORTS.items()}

    prev1_front = list(history_draws[-1].front_numbers) if history_draws else []
    prev1_back = list(history_draws[-1].back_numbers) if history_draws else []
    prev2_front = sorted({int(v) for draw in history_draws[-2:] for v in draw.front_numbers})
    prev2_back = sorted({int(v) for draw in history_draws[-2:] for v in draw.back_numbers})
    prev4_front = sorted({int(v) for draw in history_draws[-4:] for v in draw.front_numbers})
    prev4_back = sorted({int(v) for draw in history_draws[-4:] for v in draw.back_numbers})
    repeat_only_selection = compact_best(repeat_only_report, "selection")
    repeat_only_validation = compact_best(repeat_only_report, "validation")
    repeat_only_selected_pair_validation = compact_result_row(
        repeat_only_report.get("selected_pair_validation") if repeat_only_report else None
    )
    trend_report_summaries = {
        name: {
            "selection_best": compact_best(report, "selection"),
            "validation_best": compact_best(report, "validation"),
            "selected_pair_validation": compact_result_row(
                report.get("selected_pair_validation") if report else None
            ),
        }
        for name, report in trend_reports.items()
    }

    return {
        "issue_id": str(issue_id),
        "history_cutoff_issue": str(history_draws[-1].issue_id),
        "history_cutoff_date": str(history_draws[-1].draw_date),
        "policy": [
            "本文件是预测前必须读取的已检验模组信号快照。",
            "模组只提供信号和风险，不直接出票。",
            "任何最终号码都必须由用户指定的预测员在 decision.md 中独立落地。",
            "本文件不得包含目标期开奖结果。",
        ],
        "module_status": {
            "base_window_tail_module": "must_read",
            "tail_structure_module": "must_read",
            "entity_real_run_module": "must_read",
            "repeat_module": "conditional_support_and_risk_not_core",
            "trend_module": "observation_only_not_core",
            "sumspan_module": "disabled_due_prior_negative_drag",
        },
        "report_best_summaries": {
            "base_tail_selection": compact_best(feature_report, "selection"),
            "base_tail_validation": compact_best(feature_report, "validation"),
            "entity_with_base_selection": compact_best(entity_report, "selection"),
            "entity_with_base_validation": compact_best(entity_report, "validation"),
            "entity_only_selection": compact_best(entity_only_report, "selection"),
            "entity_only_validation": compact_best(entity_only_report, "validation"),
            "repeat_with_base_selection": compact_best(repeat_report, "selection"),
            "repeat_with_base_validation": compact_best(repeat_report, "validation"),
            "repeat_only_selection": repeat_only_selection,
            "repeat_only_validation": repeat_only_validation,
            "repeat_only_selected_pair_validation": repeat_only_selected_pair_validation,
            "trend_short_lift_reports": trend_report_summaries,
            "sumspan_with_base_selection": compact_best(sumspan_report, "selection"),
            "sumspan_with_base_validation": compact_best(sumspan_report, "validation"),
        },
        "base_window_module": {
            "active_windows": list(active_windows),
            "aggregate_front_top15": front_rows[:15],
            "aggregate_back_top15": back_rows[:15],
            "front_top_by_window": top_front_by_window(front_rows, active_windows),
            "back_top_by_window": top_back_by_window(back_rows, active_windows),
        },
        "clean_release_module": clean_release_candidates(front_rows),
        "tail_structure_module": {
            "trusted_feature_keys": list(
                (compact_best(feature_report, "selection") or {}).get("feature_keys", [])
            ),
            "current_structure_distributions": {
                "recent30": structure_signals.get("recent30"),
                "recent100": structure_signals.get("recent100"),
            },
            "risk_signals": risk_signals,
        },
        "entity_real_run_module": {
            "trusted_with_base_selection_keys": list(
                (compact_best(entity_report, "selection") or {}).get("feature_keys", [])
            ),
            "trusted_with_base_validation_keys": list(
                (compact_best(entity_report, "validation") or {}).get("feature_keys", [])
            ),
            "independent_selection_keys": list(
                (compact_best(entity_only_report, "selection") or {}).get("feature_keys", [])
            ),
            "independent_validation_keys": list(
                (compact_best(entity_only_report, "validation") or {}).get("feature_keys", [])
            ),
            "current_entity_distributions": {
                "recent30": structure_signals.get("recent30"),
                "recent100": structure_signals.get("recent100"),
            },
            "guardrail": "真实连号/实体桥是结构加权，不是固定号码对模板。",
        },
        "repeat_module": {
            "status": "conditional_support_and_risk",
            "independent_experiment_conclusion": {
                "can_be_core": False,
                "reason": "Selection best was only mildly positive, and the same selected repeat combo lost money on 2026 validation.",
                "selection_best": repeat_only_selection,
                "validation_best": repeat_only_validation,
                "selected_pair_validation": repeat_only_selected_pair_validation,
                "stable_hint_feature_keys": ["front_repeat_prev2_union_count"],
                "drift_hint_feature_keys": [
                    "front_repeat_prev4_union_count",
                    "back_repeat_prev1_count",
                    "back_repeat_prev2_union_count",
                    "back_repeat_prev4_union_count",
                    "repeat_pattern_prev1",
                ],
                "usage_rule": "Use repeat as conditional support and hard risk review only; do not let it directly generate the final ticket.",
            },
            "current_previous_sets": {
                "prev1_front": [int(v) for v in prev1_front],
                "prev1_back": [int(v) for v in prev1_back],
                "prev2_front_union": prev2_front,
                "prev2_back_union": prev2_back,
                "prev4_front_union": prev4_front,
                "prev4_back_union": prev4_back,
            },
            "recent30_repeat_profile": repeat_profile(history_draws, 30),
            "recent100_repeat_profile": repeat_profile(history_draws, 100),
            "top_front_repeat_flags": [
                {
                    "number": int(row["number"]),
                    "rank": int(row["rank"]),
                    "in_prev1": bool(row.get("in_prev1", False)),
                    "in_prev4_union": bool(row.get("in_prev4_union", False)),
                    "recent_count_prev4": int(row.get("recent_count_prev4", 0)),
                    "recent_count_prev10": int(row.get("recent_count_prev10", 0)),
                    "recent_count_prev30": int(row.get("recent_count_prev30", 0)),
                }
                for row in front_rows[:20]
            ],
            "top_back_repeat_flags": [
                {
                    "pair": list(row["pair"]),
                    "rank": int(row["rank"]),
                    "is_prev1_pair": bool(row.get("is_prev1_pair", False)),
                    "recent_count_prev4": int(row.get("recent_count_prev4", 0)),
                    "recent_count_prev10": int(row.get("recent_count_prev10", 0)),
                    "recent_count_prev30": int(row.get("recent_count_prev30", 0)),
                }
                for row in back_rows[:20]
            ],
        },
        "trend_module": {
            "status": "observation_only_not_core",
            "definition": "draw4 短窗相对 draw52/draw57/draw53/draw56/draw54/draw55 长窗的短期抬升观察，不是长期未出补分。",
            "experiment_conclusion": {
                "can_be_core": False,
                "reason": "四条基座的三年选择期最强趋势组合原样放到 2026 验证均未转正，存在明显漂移。",
                "report_summaries": trend_report_summaries,
                "watch_hint_feature_keys": ["front_tail_digit_short_lift"],
                "high_drift_feature_keys": ["back_number_short_lift", "back_pair_short_lift"],
                "usage_rule": "Only observe in review; do not use trend to directly generate or score the final ticket until future no-leak validation proves it.",
            },
        },
        "back_singleton_module": {
            "definition": "把后区对子拆成单点支持度，避免强对子被否决时整对删除。",
            "singleton_support": back_singleton_support(back_rows),
        },
        "sumspan_module": {
            "status": "disabled",
            "reason": "此前和值/跨度模组加上基座后负面明显，用户已要求砍掉，不进入预测决策。",
        },
    }


def build_front_number_signals(history_draws, active_windows: list[str], pair_cfg: dict[str, object], front_cfg: dict[str, object]) -> list[dict[str, object]]:
    window_scores = {window: [0.0] * 35 for window in active_windows}
    aggregate = [0.0] * 35
    weight = 1.0 / max(1, len(active_windows))
    for window in active_windows:
        idx = hist_draws(len(history_draws), int(WINDOW_VALUE_MAP[window]))
        history_fronts = [history_draws[i].front_numbers for i in idx if len(history_draws[i].front_numbers) == 5]
        front_prediction = predict_front_dirichlet(
            history_fronts,
            window=max(1, len(history_fronts)),
            decay=float(front_cfg.get("decay", 0.01)),
            alpha=float(front_cfg.get("alpha", 1.0)),
            gap_beta=0.0,
            number_pool_size=int(front_cfg.get("number_pool_size", 8)),
            topk=1,
            recency_layers=None,
            include_history_fronts=False,
        )
        for number in range(1, 36):
            score = float(front_prediction.number_scores.get(number, 0.0))
            window_scores[window][number - 1] = score
            aggregate[number - 1] += weight * score

    prev1 = set(int(v) for v in history_draws[-1].front_numbers) if history_draws else set()
    prev4_union = set(int(v) for draw in (history_draws[-4:] if len(history_draws) >= 4 else history_draws) for v in draw.front_numbers)
    count4 = number_occurrence_counts(history_draws, 4)
    count10 = number_occurrence_counts(history_draws, 10)
    count30 = number_occurrence_counts(history_draws, 30)

    rows = []
    for number in range(1, 36):
        rows.append(
            {
                "number": number,
                "aggregate_score": round(float(aggregate[number - 1]), 12),
                "window_scores": {window: round(float(window_scores[window][number - 1]), 12) for window in active_windows},
                "recent_count_prev4": int(count4.get(number, 0)),
                "recent_count_prev10": int(count10.get(number, 0)),
                "recent_count_prev30": int(count30.get(number, 0)),
                "in_prev1": bool(number in prev1),
                "in_prev4_union": bool(number in prev4_union),
                "segment_tags": {
                    "digit": bool(1 <= number <= 9),
                    "seg20": bool(20 <= number <= 29),
                    "seg30": bool(30 <= number <= 35),
                },
            }
        )
    rows.sort(key=lambda row: (-row["aggregate_score"], row["number"]))
    for rank, row in enumerate(rows, start=1):
        row["rank"] = rank
    return rows


def build_back_pair_signals(history_draws, active_windows: list[str], pair_cfg: dict[str, object]) -> list[dict[str, object]]:
    window_scores = {window: OrderedDict((pair, 0.0) for pair in ALL_BACK_PAIRS) for window in active_windows}
    aggregate = OrderedDict((pair, 0.0) for pair in ALL_BACK_PAIRS)
    weight = 1.0 / max(1, len(active_windows))
    for window in active_windows:
        idx = hist_draws(len(history_draws), int(WINDOW_VALUE_MAP[window]))
        history_pairs = [history_draws[i].back_numbers for i in idx]
        pair_prediction = predict_pair_dirichlet(
            history_pairs,
            window=max(1, len(history_pairs)),
            decay=float(pair_cfg.get("decay", 0.01)),
            gamma=float(pair_cfg.get("gamma", 1.0)),
            topk=66,
            recency_layers=None,
        )
        for pair in ALL_BACK_PAIRS:
            score = float(pair_prediction.pair_scores.get(pair, 0.0))
            window_scores[window][pair] = score
            aggregate[pair] += weight * score

    prev1_pair = tuple(sorted(int(v) for v in history_draws[-1].back_numbers)) if history_draws else None
    count4 = pair_occurrence_counts(history_draws, 4)
    count10 = pair_occurrence_counts(history_draws, 10)
    count30 = pair_occurrence_counts(history_draws, 30)

    rows = []
    for pair in ALL_BACK_PAIRS:
        rows.append(
            {
                "pair": list(pair),
                "aggregate_score": round(float(aggregate[pair]), 12),
                "window_scores": {window: round(float(window_scores[window][pair]), 12) for window in active_windows},
                "recent_count_prev4": int(count4.get(pair, 0)),
                "recent_count_prev10": int(count10.get(pair, 0)),
                "recent_count_prev30": int(count30.get(pair, 0)),
                "is_prev1_pair": bool(pair == prev1_pair),
            }
        )
    rows.sort(key=lambda row: (-row["aggregate_score"], row["pair"]))
    for rank, row in enumerate(rows, start=1):
        row["rank"] = rank
    return rows


def build_structure_signals(history_draws, active_windows: list[str], tail_feature_keys: list[str], entity_selection_keys: list[str], entity_validation_keys: list[str]) -> dict[str, object]:
    recent30 = history_draws[-30:] if len(history_draws) >= 30 else history_draws
    recent100 = history_draws[-100:] if len(history_draws) >= 100 else history_draws

    def front_tail_run(draw) -> int:
        return longest_run(sorted_unique_digits(draw.front_numbers))

    def combined_tail_group(draw) -> int:
        return group_count(sorted_unique_digits(list(draw.front_numbers) + list(draw.back_numbers)))

    def combined_entity_run(draw) -> int:
        return longest_run(sorted_unique_values(list(draw.front_numbers) + list(draw.back_numbers)))

    def combined_entity_group(draw) -> int:
        return group_count(sorted_unique_values(list(draw.front_numbers) + list(draw.back_numbers)))

    def front_pattern(draw) -> str:
        return front_entity_pattern(list(draw.front_numbers))

    tail_bridge_recent30 = [has_cross_tail_bridge(list(draw.front_numbers), list(draw.back_numbers)) for draw in recent30]
    entity_bridge_recent30 = [has_cross_entity_bridge(list(draw.front_numbers), list(draw.back_numbers)) for draw in recent30]

    return {
        "active_windows": list(active_windows),
        "active_signal_families": {
            "tail_family": list(tail_feature_keys),
            "entity_family_A": list(entity_selection_keys),
            "entity_family_B": list(entity_validation_keys),
        },
        "recent30": {
            "front_tail_run_len_distribution": distribution_rows([front_tail_run(draw) for draw in recent30]),
            "combined_tail_group_count_distribution": distribution_rows([combined_tail_group(draw) for draw in recent30]),
            "combined_entity_run_len_distribution": distribution_rows([combined_entity_run(draw) for draw in recent30]),
            "combined_entity_group_count_distribution": distribution_rows([combined_entity_group(draw) for draw in recent30]),
            "front_entity_pattern_distribution": distribution_rows([front_pattern(draw) for draw in recent30], limit=10),
            "cross_zone_tail_bridge_true_count": int(sum(1 for value in tail_bridge_recent30 if value)),
            "cross_zone_entity_bridge_true_count": int(sum(1 for value in entity_bridge_recent30 if value)),
        },
        "recent100": {
            "front_tail_run_len_distribution": distribution_rows([front_tail_run(draw) for draw in recent100]),
            "combined_tail_group_count_distribution": distribution_rows([combined_tail_group(draw) for draw in recent100]),
            "combined_entity_run_len_distribution": distribution_rows([combined_entity_run(draw) for draw in recent100]),
            "combined_entity_group_count_distribution": distribution_rows([combined_entity_group(draw) for draw in recent100]),
            "front_entity_pattern_distribution": distribution_rows([front_pattern(draw) for draw in recent100], limit=10),
        },
    }


def build_risk_signals(history_draws, front_rows: list[dict[str, object]], back_rows: list[dict[str, object]]) -> dict[str, object]:
    top_front = front_rows[:10]
    top_back = back_rows[:5]
    top_front_prev4_union_hits = sum(1 for row in top_front if row["in_prev4_union"])
    top_back_prev10_exact_hits = sum(1 for row in top_back if row["recent_count_prev10"] > 0)
    front_total = sum(max(0.0, row["aggregate_score"]) for row in front_rows)
    back_top5_total = sum(max(0.0, row["aggregate_score"]) for row in top_back)
    back_total = sum(max(0.0, row["aggregate_score"]) for row in back_rows)
    top_back_ratio = (max(0.0, top_back[0]["aggregate_score"]) / back_top5_total) if back_top5_total > 0 else 0.0
    top_front_share = (sum(max(0.0, row["aggregate_score"]) for row in top_front) / front_total) if front_total > 0 else 0.0

    objective_flags: list[str] = []
    if top_back_ratio >= 0.45:
        objective_flags.append("后区头部对子集中度偏高。")
    if top_front_prev4_union_hits >= 7:
        objective_flags.append("前区前十强号与近4期并集重叠偏高。")
    if top_front_share >= 0.55:
        objective_flags.append("前区头部号码分数过于集中。")
    if top_back_prev10_exact_hits <= 1:
        objective_flags.append("后区头部对子近期重复支撑偏弱。")

    return {
        "top_front_prev4_union_hits": int(top_front_prev4_union_hits),
        "top_back_prev10_exact_hits": int(top_back_prev10_exact_hits),
        "top_front_score_share": round(float(top_front_share), 12),
        "top_back_top1_over_top5_ratio": round(float(top_back_ratio), 12),
        "objective_flags": objective_flags,
    }


def build_history_summary(history_draws, active_windows: list[str], tail_feature_keys: list[str], entity_selection_keys: list[str], entity_validation_keys: list[str], source_path: Path, source_hash: str) -> dict[str, object]:
    recent4 = history_draws[-4:] if len(history_draws) >= 4 else history_draws
    recent10 = history_draws[-10:] if len(history_draws) >= 10 else history_draws
    recent30 = history_draws[-30:] if len(history_draws) >= 30 else history_draws
    digit_rate = sum(sum(1 for n in draw.front_numbers if 1 <= int(n) <= 9) for draw in recent30) / max(1, len(recent30) * 5)
    seg20_rate = sum(sum(1 for n in draw.front_numbers if 20 <= int(n) <= 29) for draw in recent30) / max(1, len(recent30) * 5)
    seg30_rate = sum(sum(1 for n in draw.front_numbers if 30 <= int(n) <= 35) for draw in recent30) / max(1, len(recent30) * 5)
    return {
        "history_issue_count": len(history_draws),
        "history_cutoff_issue": str(history_draws[-1].issue_id),
        "history_cutoff_date": str(history_draws[-1].draw_date),
        "recent4_issues": [str(draw.issue_id) for draw in recent4],
        "recent10_issues": [str(draw.issue_id) for draw in recent10],
        "recent30_issues": [str(draw.issue_id) for draw in recent30],
        "current_stage_summary": {
            "front_digit_rate_recent30": round(float(digit_rate), 12),
            "front_20_rate_recent30": round(float(seg20_rate), 12),
            "front_30_rate_recent30": round(float(seg30_rate), 12),
        },
        "active_windows": list(active_windows),
        "active_signal_families": {
            "tail_family": list(tail_feature_keys),
            "entity_family_A": list(entity_selection_keys),
            "entity_family_B": list(entity_validation_keys),
        },
        "source_file": str(source_path),
        "source_hash": source_hash,
    }


def ensure_invalid_registry() -> list[dict[str, object]]:
    if INVALID_SAMPLE_PATH.exists():
        return json.loads(INVALID_SAMPLE_PATH.read_text(encoding="utf-8"))
    INVALID_SAMPLE_PATH.parent.mkdir(parents=True, exist_ok=True)
    return []


def invalidate_issue(issue_id: str, reason: str) -> None:
    issue_dir = PREDICTOR_ROOT / "issues" / str(issue_id)
    issue_dir.mkdir(parents=True, exist_ok=True)
    (issue_dir / "INVALID.txt").write_text(reason, encoding="utf-8")
    registry = ensure_invalid_registry()
    if not any(str(item.get("issue_id")) == str(issue_id) for item in registry):
        registry.append({"issue_id": str(issue_id), "reason": reason, "marked_at": datetime.now().isoformat(timespec="seconds")})
        write_json(INVALID_SAMPLE_PATH, registry)


def build_freeze_pack(issue_id: str, source_file: str | None = None) -> Path:
    config = AppConfig(ROOT_DIR)
    paths = PathManager(config)
    setup_logging(paths.logs_dir, level=str(config.get("app.log_level", "INFO")))
    source_path = resolve_source_file(
        ROOT_DIR,
        source_file=source_file,
        pattern=str(config.get("backtest.source_pattern", "data/raw/dlt_clean_*.json")),
    )
    source_hash = file_sha256(source_path)
    rows = load_clean_rows(source_path)
    draws = attach_rule_versions(
        normalize_back_draw_rows(rows, source_path, source_hash),
        list(config.get("backtest.rule_versions", [])),
    )
    target_index = find_draw_index(draws, issue_id)
    if target_index <= 0:
        raise ValueError(f"issue {issue_id} has no history to freeze")
    history_draws = draws[:target_index]
    target_draw = draws[target_index]

    feature_report = load_json(FEATURE_REPORT)
    entity_report = load_json(ENTITY_REPORT)
    feature_best = dict(feature_report["selection"]["best"])
    entity_selection_best = dict(entity_report["selection"]["best"])
    entity_validation_best = dict(entity_report["validation"]["best"])
    active_windows = list(feature_best["window_keys"])
    tail_feature_keys = list(feature_best["feature_keys"])
    entity_selection_keys = list(entity_selection_best["feature_keys"])
    entity_validation_keys = list(entity_validation_best["feature_keys"])
    pair_cfg = dict(config.get("backtest.pair", {}))
    front_cfg = dict(config.get("backtest.front", {}))

    front_rows = build_front_number_signals(history_draws, active_windows, pair_cfg, front_cfg)
    back_rows = build_back_pair_signals(history_draws, active_windows, pair_cfg)
    structure_signals = build_structure_signals(
        history_draws,
        active_windows,
        tail_feature_keys,
        entity_selection_keys,
        entity_validation_keys,
    )
    risk_signals = build_risk_signals(history_draws, front_rows, back_rows)
    module_signal_snapshot = build_module_signal_snapshot(
        issue_id=str(issue_id),
        history_draws=history_draws,
        active_windows=active_windows,
        front_rows=front_rows,
        back_rows=back_rows,
        structure_signals=structure_signals,
        risk_signals=risk_signals,
    )
    history_summary = build_history_summary(
        history_draws,
        active_windows,
        tail_feature_keys,
        entity_selection_keys,
        entity_validation_keys,
        source_path,
        source_hash,
    )
    trusted_signal_registry = load_trusted_signal_registry()

    issue_dir = SISYPHUS_ROOT / "issues" / str(issue_id)
    issue_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "issue_id": str(issue_id),
        "target_draw_date": str(target_draw.draw_date),
        "history_cutoff_issue": str(history_draws[-1].issue_id),
        "history_cutoff_date": str(history_draws[-1].draw_date),
        "generation_time": datetime.now().isoformat(timespec="seconds"),
        "allowed_read_scope": str(PREDICTOR_ROOT),
        "freeze_mode": "training",
        "training_phase": "historical_replay",
        "notes": "本冻结包只含信号，不含完整候选票，不含当期结果，不含未来验证结论。",
    }

    write_json(issue_dir / "meta.json", meta)
    write_json(issue_dir / "front_number_signals.json", front_rows)
    write_json(issue_dir / "back_pair_signals.json", back_rows)
    write_json(issue_dir / "structure_signals.json", structure_signals)
    write_json(issue_dir / "risk_signals.json", risk_signals)
    write_json(issue_dir / "module_signal_snapshot.json", module_signal_snapshot)
    write_json(issue_dir / "history_summary.json", history_summary)
    write_json(issue_dir / "trusted_signal_registry.json", trusted_signal_registry)
    (issue_dir / "notes.txt").write_text(
        "\n".join(
            [
                "本冻结包不提供完整候选票。",
                "预测前必须读取 module_signal_snapshot.json。",
                "预测员必须基于信号自己出票，当前 Codex 工程组不负责最终预测。",
                "decision.md 落盘前，不准揭示当期开奖结果。",
            ]
        ),
        encoding="utf-8",
    )
    return issue_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Build one signal-only historical freeze pack for the designated predictor.")
    parser.add_argument("--issue-id", required=True)
    parser.add_argument("--source-file", default=None)
    parser.add_argument("--invalidate-23001", action="store_true", default=False)
    args = parser.parse_args()

    if args.invalidate_23001:
        invalidate_issue("23001", "旧信息层越权给了完整候选票，训练样本作废，不得进入经验库。")

    issue_dir = build_freeze_pack(issue_id=str(args.issue_id), source_file=args.source_file)
    print(json.dumps({"issue_dir": str(issue_dir)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
