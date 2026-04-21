from __future__ import annotations

import argparse
from collections import Counter
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import requests
from bs4 import BeautifulSoup

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.dlt_back.clean import attach_rule_versions, normalize_back_draw_rows
from src.dlt_back.backtest.issue_state_cache import build_front_back_issue_states, resolve_state_workers
from src.dlt_back.generate import (
    ALL_BACK_PAIRS,
    build_ranked_full_tickets,
    choose_recent_variant,
    choice_value,
    init_histories,
    resolve_adaptive_ranking_config,
)
from src.dlt_back.io import file_sha256, load_clean_rows, resolve_source_file
from src.dlt_back.metrics import (
    PRIZE_LEVEL_LABELS,
    back_hit_count,
    combined_priority_score,
    evaluate_basic_ticket_prize,
    front_hit_count,
    infer_prize_rule_mode,
)
from src.dlt_back.models import predict_front_dirichlet, predict_pair_dirichlet
from src.dlt_back.window_pool import evaluate_window_case_pool, evaluate_window_case_rows, resolve_window_pool_config
from src.utils import AppConfig, PathManager, setup_logging


METRIC_NAMES = (
    "total_back_atomic_hit_count",
    "total_back_full_hit_count",
    "issues_with_back_full_cover",
    "total_front_hit_count",
    "total_priority_score",
    "sum_best_ticket_priority_score",
)
TICKET_PRICE = 2.0
REQUEST_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/123.0.0.0 Safari/537.36"
    )
}


def _issue_metrics(
    truth_front: tuple[int, int, int, int, int],
    truth_back: tuple[int, int],
    tickets,
    *,
    back_weight: float,
) -> dict[str, float]:
    total_back_atomic_hit_count = 0
    total_back_full_hit_count = 0
    total_front_hit_count = 0
    total_priority_score = 0.0
    best_ticket_priority_score = 0.0

    for ticket in tickets:
        back_hits = back_hit_count(truth_back, ticket.back_numbers)
        front_hits = front_hit_count(truth_front, ticket.front_numbers)
        priority_score = combined_priority_score(
            truth_front,
            truth_back,
            ticket.front_numbers,
            ticket.back_numbers,
            back_weight=back_weight,
        )

        total_back_atomic_hit_count += int(back_hits)
        total_back_full_hit_count += int(back_hits == 2)
        total_front_hit_count += int(front_hits)
        total_priority_score += float(priority_score)
        if priority_score > best_ticket_priority_score:
            best_ticket_priority_score = float(priority_score)

    return {
        "total_back_atomic_hit_count": float(total_back_atomic_hit_count),
        "total_back_full_hit_count": float(total_back_full_hit_count),
        "issues_with_back_full_cover": float(total_back_full_hit_count > 0),
        "total_front_hit_count": float(total_front_hit_count),
        "total_priority_score": float(total_priority_score),
        "sum_best_ticket_priority_score": float(best_ticket_priority_score),
    }


def _evaluate_ticket_block(
    truth_draw,
    tickets,
    *,
    back_weight: float,
    payout_fallback_cache: dict[str, dict[str, float]],
    include_details: bool,
) -> dict[str, object]:
    metrics = _issue_metrics(
        truth_draw.front_numbers,
        truth_draw.back_numbers,
        tickets,
        back_weight=float(back_weight),
    )
    winning_ticket_rows: list[dict[str, object]] = []
    issue_prize_counts: Counter[str] = Counter()
    issue_atomic_counts: Counter[str] = Counter()
    issue_revenue = 0.0
    unpriced_prize_ticket_count = 0

    for ticket_index, ticket in enumerate(tickets, start=1):
        prize_item = evaluate_basic_ticket_prize(
            truth_draw,
            ticket.front_numbers,
            ticket.back_numbers,
        )
        if prize_item["prize_level"] is not None and not bool(prize_item["payout_known"]):
            fallback_payouts = _fetch_basic_payouts_from_500(
                truth_draw.issue_id,
                payout_fallback_cache,
            )
            if str(prize_item["prize_level"]) in fallback_payouts:
                truth_draw.prize_basic_payouts[str(prize_item["prize_level"])] = float(
                    fallback_payouts[str(prize_item["prize_level"])]
                )
                prize_item = evaluate_basic_ticket_prize(
                    truth_draw,
                    ticket.front_numbers,
                    ticket.back_numbers,
                )
        if prize_item["prize_level"] is None:
            continue
        issue_prize_counts.update([str(prize_item["prize_level"])])
        issue_atomic_counts.update([str(prize_item["atomic"])])
        issue_revenue += float(prize_item["payout"])
        if not bool(prize_item["payout_known"]):
            unpriced_prize_ticket_count += 1
        if include_details:
            winning_ticket_rows.append(
                {
                    "ticket_index": ticket_index,
                    "front": list(ticket.front_numbers),
                    "back": list(ticket.back_numbers),
                    "front_rank": ticket.front_rank,
                    "back_rank": ticket.back_rank,
                    **prize_item,
                }
            )

    ticket_cost = float(len(tickets)) * TICKET_PRICE
    ticket_profit = issue_revenue - ticket_cost
    return {
        "ticket_count": int(len(tickets)),
        "ticket_cost": round(ticket_cost, 2),
        "ticket_revenue": round(issue_revenue, 2),
        "ticket_profit": round(ticket_profit, 2),
        "winning_ticket_count": len(winning_ticket_rows) if include_details else int(sum(issue_prize_counts.values())),
        "unpriced_prize_ticket_count": int(unpriced_prize_ticket_count),
        "prize_counts": dict(sorted(issue_prize_counts.items(), key=lambda item: int(item[0]))),
        "atomic_counts": dict(sorted(issue_atomic_counts.items())),
        "winning_tickets": winning_ticket_rows if include_details else [],
        "tickets": [
            {
                "front": list(ticket.front_numbers),
                "back": list(ticket.back_numbers),
                "front_rank": ticket.front_rank,
                "back_rank": ticket.back_rank,
            }
            for ticket in tickets
        ]
        if include_details
        else [],
        **metrics,
    }


def _sample_random_front(rng: np.random.Generator) -> tuple[int, int, int, int, int]:
    return tuple(sorted(int(value) for value in rng.choice(np.arange(1, 36), size=5, replace=False)))


def _build_random_issue_samples(
    *,
    pool_size: int,
    sample_count: int,
    seed: int,
    back_weight: float,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    truth_front = (1, 2, 3, 4, 5)
    truth_back = (1, 2)
    samples = np.zeros((sample_count, len(METRIC_NAMES)), dtype=float)

    for sample_index in range(sample_count):
        back_indices = rng.choice(len(ALL_BACK_PAIRS), size=pool_size, replace=False)
        front_seen: set[tuple[int, int, int, int, int]] = set()
        tickets = []
        for ticket_index in range(pool_size):
            front = _sample_random_front(rng)
            while front in front_seen:
                front = _sample_random_front(rng)
            front_seen.add(front)
            tickets.append(
                type(
                    "Ticket",
                    (),
                    {
                        "front_numbers": front,
                        "back_numbers": tuple(sorted(ALL_BACK_PAIRS[int(back_indices[ticket_index])])),
                    },
                )()
            )

        metrics = _issue_metrics(
            truth_front,
            truth_back,
            tickets,
            back_weight=back_weight,
        )
        samples[sample_index] = np.array([metrics[name] for name in METRIC_NAMES], dtype=float)

    return samples


def _simulate_random_totals(
    *,
    issue_count: int,
    pool_size: int,
    simulations: int,
    seed: int,
    issue_sample_count: int,
    back_weight: float,
) -> dict[str, np.ndarray]:
    issue_samples = _build_random_issue_samples(
        pool_size=pool_size,
        sample_count=issue_sample_count,
        seed=seed,
        back_weight=back_weight,
    )
    rng = np.random.default_rng(seed + 1)
    totals = np.zeros((simulations, len(METRIC_NAMES)), dtype=float)
    batch_size = 128

    for start in range(0, simulations, batch_size):
        end = min(simulations, start + batch_size)
        batch = end - start
        sample_indices = rng.integers(0, len(issue_samples), size=(batch, issue_count))
        totals[start:end] = issue_samples[sample_indices].sum(axis=1)

    return {name: totals[:, index] for index, name in enumerate(METRIC_NAMES)}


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


def _percentile_rank(values: np.ndarray, target: float) -> float:
    if values.size == 0:
        return 0.0
    return round(float(np.mean(values <= target)), 6)


def _p_value_random_ge(values: np.ndarray, target: float) -> float:
    if values.size == 0:
        return 1.0
    return round(float((np.sum(values >= target) + 1) / (values.size + 1)), 6)


def _save_outputs(
    payload: dict[str, object],
    issue_rows: list[dict[str, object]],
    *,
    report_dir: Path,
) -> tuple[Path, Path, Path]:
    report_dir.mkdir(parents=True, exist_ok=True)
    json_path = report_dir / "front_back_pool30_compare.json"
    rows_path = report_dir / "front_back_pool30_issue_rows.jsonl"
    md_path = report_dir / "front_back_pool30_compare.md"

    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    with rows_path.open("w", encoding="utf-8") as handle:
        for row in issue_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    lines = [
        "# 前后区 30 注整票对照",
        "",
        f"- 方法：`{payload['config']['back_method']} + {payload['config']['front_method']}`",
        f"- 测试期数：`{payload['config']['issue_count']}`",
        f"- 票数：`{payload['config']['pool_size']}`",
        f"- 后区优先权重：`{payload['config']['back_weight']}`",
        "",
        "## 策略总账",
        f"- 后区总单号命中：`{payload['strategy_summary']['total_back_atomic_hit_count']}`",
        f"- 后区全中票数：`{payload['strategy_summary']['total_back_full_hit_count']}`",
        f"- 后区全中覆盖期数：`{payload['strategy_summary']['issues_with_back_full_cover']}`",
        f"- 前区总命中：`{payload['strategy_summary']['total_front_hit_count']}`",
        f"- 综合优先总分：`{payload['strategy_summary']['total_priority_score']}`",
        f"- 每期最强单票综合分总和：`{payload['strategy_summary']['sum_best_ticket_priority_score']}`",
        f"- 总投注金额：`{payload['finance_summary']['total_cost']}` 元",
        f"- 总回款：`{payload['finance_summary']['total_revenue']}` 元",
        f"- 总盈亏：`{payload['finance_summary']['total_profit']}` 元",
        f"- 收益率：`{payload['finance_summary']['roi']}`",
        f"- 中奖总注数：`{payload['finance_summary']['winning_ticket_count']}`",
        "",
        "## 随机均值",
        f"- 后区总单号命中均值：`{payload['random_summary']['total_back_atomic_hit_count']['mean']}`",
        f"- 后区全中票数均值：`{payload['random_summary']['total_back_full_hit_count']['mean']}`",
        f"- 后区全中覆盖期数均值：`{payload['random_summary']['issues_with_back_full_cover']['mean']}`",
        f"- 前区总命中均值：`{payload['random_summary']['total_front_hit_count']['mean']}`",
        f"- 综合优先总分均值：`{payload['random_summary']['total_priority_score']['mean']}`",
        f"- 每期最强单票综合分总和均值：`{payload['random_summary']['sum_best_ticket_priority_score']['mean']}`",
        "",
        "## 对照",
        f"- 后区总单号命中 p 值：`{payload['comparison']['p_value_random_total_back_atomic_hit_count_ge_strategy']}`",
        f"- 后区全中覆盖期数 p 值：`{payload['comparison']['p_value_random_issues_with_back_full_cover_ge_strategy']}`",
        f"- 前区总命中 p 值：`{payload['comparison']['p_value_random_total_front_hit_count_ge_strategy']}`",
        f"- 综合优先总分 p 值：`{payload['comparison']['p_value_random_total_priority_score_ge_strategy']}`",
        "",
        "## 奖级统计",
    ]
    for prize_level, count in payload["finance_summary"]["prize_counts"].items():
        prize_name = PRIZE_LEVEL_LABELS.get(prize_level, prize_level)
        lines.append(f"- {prize_name}：`{count}` 注")
    if payload["finance_summary"]["unpriced_prize_ticket_count"] > 0:
        lines.extend(
            [
                "",
                "## 注意",
                f"- 有 `{payload['finance_summary']['unpriced_prize_ticket_count']}` 张中奖票缺少精确单注奖金，当前盈亏按下限算",
            ]
        )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return json_path, rows_path, md_path


def _summarize_finance(issue_rows: list[dict[str, object]]) -> dict[str, object]:
    prize_counts: Counter[str] = Counter()
    atomic_counts: Counter[str] = Counter()
    total_cost = 0.0
    total_revenue = 0.0
    winning_ticket_count = 0
    issues_with_any_prize = 0
    positive_profit_issue_count = 0
    unpriced_prize_ticket_count = 0
    best_issue: dict[str, object] | None = None
    worst_issue: dict[str, object] | None = None

    for row in issue_rows:
        total_cost += float(row["ticket_cost"])
        total_revenue += float(row["ticket_revenue"])
        if int(row["winning_ticket_count"]) > 0:
            issues_with_any_prize += 1
        if float(row["ticket_profit"]) > 0:
            positive_profit_issue_count += 1
        winning_ticket_count += int(row["winning_ticket_count"])
        unpriced_prize_ticket_count += int(row["unpriced_prize_ticket_count"])
        prize_counts.update(row["prize_counts"])
        atomic_counts.update(row["atomic_counts"])
        if best_issue is None or float(row["ticket_profit"]) > float(best_issue["ticket_profit"]):
            best_issue = {
                "issue_id": row["issue_id"],
                "draw_date": row["draw_date"],
                "ticket_profit": row["ticket_profit"],
                "ticket_revenue": row["ticket_revenue"],
            }
        if worst_issue is None or float(row["ticket_profit"]) < float(worst_issue["ticket_profit"]):
            worst_issue = {
                "issue_id": row["issue_id"],
                "draw_date": row["draw_date"],
                "ticket_profit": row["ticket_profit"],
                "ticket_revenue": row["ticket_revenue"],
            }

    total_profit = total_revenue - total_cost
    return {
        "ticket_price": TICKET_PRICE,
        "pool_size": int(issue_rows[0]["ticket_count"]) if issue_rows else 0,
        "issue_count": len(issue_rows),
        "total_cost": round(float(total_cost), 2),
        "total_revenue": round(float(total_revenue), 2),
        "total_profit": round(float(total_profit), 2),
        "roi": round(float(total_profit / total_cost), 6) if total_cost else 0.0,
        "winning_ticket_count": int(winning_ticket_count),
        "issues_with_any_prize": int(issues_with_any_prize),
        "positive_profit_issue_count": int(positive_profit_issue_count),
        "prize_counts": dict(sorted(prize_counts.items(), key=lambda item: int(item[0]))),
        "prize_counts_named": {
            PRIZE_LEVEL_LABELS.get(key, key): value
            for key, value in sorted(prize_counts.items(), key=lambda item: int(item[0]))
        },
        "atomic_counts": dict(sorted(atomic_counts.items())),
        "unpriced_prize_ticket_count": int(unpriced_prize_ticket_count),
        "profit_is_lower_bound": bool(unpriced_prize_ticket_count > 0),
        "best_issue": best_issue,
        "worst_issue": worst_issue,
    }


def _parse_money_text(value: str) -> float | None:
    text = str(value).replace(",", "").strip()
    if not text or text in {"-", "--", "---"}:
        return None
    for part in text.split():
        try:
            return float(part)
        except ValueError:
            continue
    return None


def _fetch_basic_payouts_from_500(
    issue_id: str,
    cache: dict[str, dict[str, float]],
) -> dict[str, float]:
    if issue_id in cache:
        return cache[issue_id]

    prize_name_to_id = {
        "一等奖": "1",
        "二等奖": "2",
        "三等奖": "3",
        "四等奖": "4",
        "五等奖": "5",
        "六等奖": "6",
        "七等奖": "7",
        "八等奖": "8",
        "九等奖": "9",
    }
    try:
        response = requests.get(
            f"https://www.500.com/kaijiang/dlt/{issue_id}.html",
            timeout=20,
            verify=False,
            headers=REQUEST_HEADERS,
        )
        response.raise_for_status()
        response.encoding = response.apparent_encoding or "utf-8"
        soup = BeautifulSoup(response.text, "html.parser")
        target_table = None
        for table in soup.select("table"):
            text = table.get_text(" ", strip=True)
            if "每注奖金" in text and ("奖项" in text or "奖级" in text):
                target_table = table
                break
        if target_table is None:
            cache[issue_id] = {}
            return {}

        payouts: dict[str, float] = {}
        current_prize_name: str | None = None
        for row in target_table.select("tr"):
            cells = [cell.get_text(" ", strip=True) for cell in row.select("th,td")]
            if len(cells) < 4:
                continue
            if "奖项" in cells[0] or "奖级" in cells[0]:
                continue

            first_cell = cells[0]
            mode_cell = cells[1] if len(cells) > 1 else ""
            if first_cell in prize_name_to_id:
                current_prize_name = first_cell
            elif "追加" in first_cell:
                continue
            if current_prize_name is None:
                continue
            if mode_cell != "基本":
                continue
            payout_value = _parse_money_text(cells[3] if len(cells) >= 4 else "")
            if payout_value is None and len(cells) >= 5:
                payout_value = _parse_money_text(cells[3])
            if payout_value is None and len(cells) >= 4:
                payout_value = _parse_money_text(cells[-2])
            if payout_value is None:
                continue
            payouts[prize_name_to_id[current_prize_name]] = float(payout_value)

        cache[issue_id] = payouts
        return payouts
    except Exception:
        cache[issue_id] = {}
        return {}


def main() -> None:
    parser = argparse.ArgumentParser(description="前后区 30 注整票真对照")
    parser.add_argument("--source-file", default=None)
    parser.add_argument("--pool-size", type=int, default=30)
    parser.add_argument("--simulations", type=int, default=3000)
    parser.add_argument("--issue-sample-count", type=int, default=4096)
    parser.add_argument("--back-weight", type=float, default=3.0)
    args = parser.parse_args()

    config = AppConfig(ROOT_DIR)
    paths = PathManager(config)
    paths.ensure_dirs()
    setup_logging(paths.logs_dir, level=str(config.get("app.log_level", "INFO")))

    source_path = resolve_source_file(
        ROOT_DIR,
        source_file=args.source_file,
        pattern=str(config.get("backtest.source_pattern", "data/raw/dlt_clean_*.json")),
    )
    source_hash = file_sha256(source_path)
    rows = load_clean_rows(source_path)
    draws = normalize_back_draw_rows(rows, source_path, source_hash)
    draws = attach_rule_versions(draws, config.get("backtest.rule_versions", []))

    min_train_draws = int(config.get("backtest.min_train_draws", 300))
    pair_cfg = config.get("backtest.pair", {})
    front_cfg = config.get("backtest.front", {})
    state_cache_workers = resolve_state_workers(config, default_value=1)
    ticket_ranking_cfg = config.get("backtest.ticket_ranking", {})
    window_pool_cfg = resolve_window_pool_config(
        config.get("backtest.window_pool", {}),
        base_pair_cfg=dict(pair_cfg),
        base_front_cfg=dict(front_cfg),
    )
    ticket_strategy = str(ticket_ranking_cfg.get("strategy", "same_rank"))
    adaptive_ranking_cfg: dict[str, object] | None = None
    adaptive_histories_all: dict[str, list[float]] | None = None
    adaptive_histories_by_rule: dict[str, dict[str, list[float]]] | None = None
    chosen_counts: Counter[str] = Counter()
    tier7_chosen_counts: Counter[str] = Counter()
    window_pool_summary: dict[str, object] | None = None
    if ticket_strategy == "adaptive_recent":
        adaptive_ranking_cfg = resolve_adaptive_ranking_config(
            ticket_ranking_cfg,
            pool_size=int(args.pool_size),
        )
        adaptive_histories_all, adaptive_histories_by_rule = init_histories(
            list(adaptive_ranking_cfg["variant_names"])
        )
        candidate_front_count = max(
            int(args.pool_size),
            max(int(item.get("candidate_front_count", args.pool_size)) for item in adaptive_ranking_cfg["variants"]),
        )
        candidate_back_count = max(
            int(args.pool_size),
            max(int(item.get("candidate_back_count", args.pool_size)) for item in adaptive_ranking_cfg["variants"]),
        )
    else:
        candidate_front_count = max(int(args.pool_size), int(ticket_ranking_cfg.get("candidate_front_count", args.pool_size)))
        candidate_back_count = max(int(args.pool_size), int(ticket_ranking_cfg.get("candidate_back_count", args.pool_size)))

    issue_rows: list[dict[str, object]] = []
    if adaptive_ranking_cfg is not None and bool(window_pool_cfg["enabled"]):
        case_results_by_name: dict[str, dict[str, object]] = {}
        case_table: list[dict[str, object]] = []
        for case in window_pool_cfg["cases"]:
            case_name = str(case["name"])
            issue_states = build_front_back_issue_states(
                draws=draws,
                source_hash=source_hash,
                min_train_draws=int(min_train_draws),
                pair_cfg=dict(case["pair_cfg"]),
                front_cfg=dict(case["front_cfg"]),
                max_front_count=int(candidate_front_count),
                max_back_count=int(candidate_back_count),
                cache_dir=paths.processed_dir / "state_cache",
                cache_name=f"front_back_pool30_{case_name}",
                enable_cache=bool(config.get("backtest.state_cache_enabled", True)),
                workers=int(state_cache_workers),
            )
            case_result = evaluate_window_case_rows(
                case_name=case_name,
                states=issue_states,
                adaptive_ranking_cfg=adaptive_ranking_cfg,
                ticket_count=int(args.pool_size),
                back_weight=float(args.back_weight),
                evaluate_ticket_block=_evaluate_ticket_block,
                metric_names=METRIC_NAMES,
            )
            case_results_by_name[case_name] = case_result
            case_table.append(
                {
                    "case_name": case_name,
                    "total_profit": float(_summarize_finance(case_result["issue_rows"])["total_profit"]),
                    "roi": float(_summarize_finance(case_result["issue_rows"])["roi"]),
                    "total_back_atomic_hit_count": float(case_result["strategy_summary"]["total_back_atomic_hit_count"]),
                    "issues_with_back_full_cover": float(case_result["strategy_summary"]["issues_with_back_full_cover"]),
                    "total_front_hit_count": float(case_result["strategy_summary"]["total_front_hit_count"]),
                    "next_variant": str(case_result["next_prediction"]["chosen_variant"]),
                }
            )
        pool_result = evaluate_window_case_pool(
            case_results_by_name=case_results_by_name,
            case_names=list(window_pool_cfg["case_names"]),
            lookback=int(window_pool_cfg["lookback"]),
            min_history=int(window_pool_cfg["min_history"]),
            priority_bonus=float(window_pool_cfg["priority_bonus"]),
            same_rule_only=bool(window_pool_cfg["same_rule_only"]),
            fallback_name=str(window_pool_cfg["fallback_name"]),
            metric_names=METRIC_NAMES,
        )
        issue_rows = list(pool_result["issue_rows"])
        strategy_summary = dict(pool_result["strategy_summary"])
        finance_summary = _summarize_finance(issue_rows)
        window_pool_summary = {
            "enabled": True,
            "case_names": list(window_pool_cfg["case_names"]),
            "fallback_name": str(window_pool_cfg["fallback_name"]),
            "lookback": int(window_pool_cfg["lookback"]),
            "min_history": int(window_pool_cfg["min_history"]),
            "priority_bonus": float(window_pool_cfg["priority_bonus"]),
            "same_rule_only": bool(window_pool_cfg["same_rule_only"]),
            "chosen_counts": dict(pool_result["chosen_counts"]),
            "tier7_chosen_counts": dict(pool_result["tier7_chosen_counts"]),
            "next_prediction": dict(pool_result["next_prediction"]),
            "case_table": case_table,
        }
    else:
        totals = {name: 0.0 for name in METRIC_NAMES}
        payout_fallback_cache: dict[str, dict[str, float]] = {}
        issue_states = build_front_back_issue_states(
            draws=draws,
            source_hash=source_hash,
            min_train_draws=int(min_train_draws),
            pair_cfg=pair_cfg,
            front_cfg=front_cfg,
            max_front_count=int(candidate_front_count),
            max_back_count=int(candidate_back_count),
            cache_dir=paths.processed_dir / "state_cache",
            cache_name="front_back_pool30",
            enable_cache=bool(config.get("backtest.state_cache_enabled", True)),
            workers=int(state_cache_workers),
        )

        for state in issue_states:
            truth_draw = state.truth_draw
            back_prediction = state.back_prediction
            front_prediction = state.front_prediction
            selected_variant_name = ticket_strategy
            selection_recent_avgs: dict[str, float | None] = {}
            selected_variant_cfg = {
                "name": ticket_strategy,
                "strategy": ticket_strategy,
                "candidate_front_count": int(candidate_front_count),
                "candidate_back_count": int(candidate_back_count),
                "score_back_weight": float(ticket_ranking_cfg.get("score_back_weight", args.back_weight)),
                "rank_penalty": float(ticket_ranking_cfg.get("rank_penalty", 0.01)),
                "front_cap": ticket_ranking_cfg.get("front_cap"),
                "back_cap": ticket_ranking_cfg.get("back_cap"),
                "front_number_penalty": float(ticket_ranking_cfg.get("front_number_penalty", 0.0)),
                "back_number_penalty": float(ticket_ranking_cfg.get("back_number_penalty", 0.0)),
                "grid_front_count": int(ticket_ranking_cfg.get("grid_front_count", 10)),
                "grid_back_count": int(ticket_ranking_cfg.get("grid_back_count", 3)),
                "grid_order": str(ticket_ranking_cfg.get("grid_order", "front_first")),
            }

            if adaptive_ranking_cfg is not None:
                assert adaptive_histories_all is not None
                assert adaptive_histories_by_rule is not None
                rule_mode = str(truth_draw.prize_rule_mode)
                score_histories = adaptive_histories_by_rule[rule_mode] if bool(adaptive_ranking_cfg["same_rule_only"]) else adaptive_histories_all
                selected_variant_name, selection_recent_avgs = choose_recent_variant(
                    score_histories,
                    fallback_name=str(adaptive_ranking_cfg["fallback_name"]),
                    lookback=int(adaptive_ranking_cfg["lookback"]),
                    min_history=int(adaptive_ranking_cfg["min_history"]),
                )

                variant_results: dict[str, dict[str, object]] = {}
                selected_issue_result: dict[str, object] | None = None
                for variant in adaptive_ranking_cfg["variants"]:
                    variant_tickets = build_ranked_full_tickets(
                        front_prediction,
                        back_prediction,
                        ticket_count=int(args.pool_size),
                        strategy=str(variant.get("strategy", "same_rank")),
                        candidate_front_count=int(variant.get("candidate_front_count", args.pool_size)),
                        candidate_back_count=int(variant.get("candidate_back_count", args.pool_size)),
                        score_back_weight=float(variant.get("score_back_weight", args.back_weight)),
                        rank_penalty=float(variant.get("rank_penalty", 0.01)),
                        front_cap=variant.get("front_cap"),
                        back_cap=variant.get("back_cap"),
                        front_number_penalty=float(variant.get("front_number_penalty", 0.0)),
                        back_number_penalty=float(variant.get("back_number_penalty", 0.0)),
                        grid_front_count=int(variant.get("grid_front_count", 10)),
                        grid_back_count=int(variant.get("grid_back_count", 3)),
                        grid_order=str(variant.get("grid_order", "front_first")),
                        front_rank_map=variant.get("front_rank_map"),
                    )
                    variant_result = _evaluate_ticket_block(
                        truth_draw,
                        variant_tickets,
                        back_weight=float(args.back_weight),
                        payout_fallback_cache=payout_fallback_cache,
                        include_details=str(variant["name"]) == selected_variant_name,
                    )
                    variant_results[str(variant["name"])] = variant_result
                    if str(variant["name"]) == selected_variant_name:
                        selected_issue_result = variant_result
                        selected_variant_cfg = dict(variant)

                assert selected_issue_result is not None
                for name, variant_result in variant_results.items():
                    score_value = choice_value(
                        ticket_profit=float(variant_result["ticket_profit"]),
                        sum_best_ticket_priority_score=float(variant_result["sum_best_ticket_priority_score"]),
                        priority_bonus=float(adaptive_ranking_cfg["priority_bonus"]),
                    )
                    adaptive_histories_all[name].append(score_value)
                    adaptive_histories_by_rule[str(truth_draw.prize_rule_mode)][name].append(score_value)
                chosen_counts.update([selected_variant_name])
                if str(truth_draw.prize_rule_mode) == "tier7":
                    tier7_chosen_counts.update([selected_variant_name])
                issue_result = selected_issue_result
            else:
                tickets = build_ranked_full_tickets(
                    front_prediction,
                    back_prediction,
                    ticket_count=int(args.pool_size),
                    strategy=ticket_strategy,
                    candidate_front_count=int(candidate_front_count),
                    candidate_back_count=int(candidate_back_count),
                    score_back_weight=float(ticket_ranking_cfg.get("score_back_weight", args.back_weight)),
                    rank_penalty=float(ticket_ranking_cfg.get("rank_penalty", 0.01)),
                    front_cap=ticket_ranking_cfg.get("front_cap"),
                    back_cap=ticket_ranking_cfg.get("back_cap"),
                    front_number_penalty=float(ticket_ranking_cfg.get("front_number_penalty", 0.0)),
                    back_number_penalty=float(ticket_ranking_cfg.get("back_number_penalty", 0.0)),
                    grid_front_count=int(ticket_ranking_cfg.get("grid_front_count", 10)),
                    grid_back_count=int(ticket_ranking_cfg.get("grid_back_count", 3)),
                    grid_order=str(ticket_ranking_cfg.get("grid_order", "front_first")),
                    front_rank_map=ticket_ranking_cfg.get("front_rank_map"),
                )
                issue_result = _evaluate_ticket_block(
                    truth_draw,
                    tickets,
                    back_weight=float(args.back_weight),
                    payout_fallback_cache=payout_fallback_cache,
                    include_details=True,
                )

            for name in METRIC_NAMES:
                totals[name] += float(issue_result[name])
            issue_rows.append(
                {
                    "issue_id": truth_draw.issue_id,
                    "draw_date": truth_draw.draw_date,
                    "prize_rule_mode": truth_draw.prize_rule_mode,
                    "truth_front": list(truth_draw.front_numbers),
                    "truth_back": list(truth_draw.back_numbers),
                    "front_top1": list(front_prediction.top1_front),
                    "back_top1": list(back_prediction.top1_pair),
                    "selected_variant_name": selected_variant_name,
                    "selected_variant_config": selected_variant_cfg,
                    "selection_recent_avgs": selection_recent_avgs,
                    **issue_result,
                }
            )
        strategy_summary = {name: round(float(totals[name]), 6) for name in METRIC_NAMES}
        strategy_summary["avg_front_hits_per_issue"] = round(
            float(totals["total_front_hit_count"]) / max(1, len(issue_rows)),
            6,
        )
        strategy_summary["avg_back_atomic_hits_per_issue"] = round(
            float(totals["total_back_atomic_hit_count"]) / max(1, len(issue_rows)),
            6,
        )
        strategy_summary["back_full_cover_rate"] = round(
            float(totals["issues_with_back_full_cover"]) / max(1, len(issue_rows)),
            6,
        )
        finance_summary = _summarize_finance(issue_rows)

    random_totals = _simulate_random_totals(
        issue_count=len(issue_rows),
        pool_size=int(args.pool_size),
        simulations=int(args.simulations),
        seed=int(config.get("backtest.random_seed", 42)),
        issue_sample_count=int(args.issue_sample_count),
        back_weight=float(args.back_weight),
    )

    random_summary = {name: _distribution_summary(values) for name, values in random_totals.items()}
    comparison = {
        f"{name}_percentile_vs_random": _percentile_rank(random_totals[name], float(strategy_summary[name]))
        for name in METRIC_NAMES
    }
    comparison.update(
        {
            f"p_value_random_{name}_ge_strategy": _p_value_random_ge(random_totals[name], float(strategy_summary[name]))
            for name in METRIC_NAMES
        }
    )

    adaptive_summary: dict[str, object] | None = None
    if adaptive_ranking_cfg is not None:
        if window_pool_summary is not None:
            selected_variant_counts: Counter[str] = Counter(str(row["selected_variant_name"]) for row in issue_rows)
            selected_variant_tier7_counts: Counter[str] = Counter(
                str(row["selected_variant_name"])
                for row in issue_rows
                if str(row["prize_rule_mode"]) == "tier7"
            )
            next_issue_id = str(window_pool_summary["next_prediction"]["issue_id"])
            next_rule_mode = str(window_pool_summary["next_prediction"]["rule_mode"])
            next_variant = str(window_pool_summary["next_prediction"]["chosen_variant"])
            next_recent_avgs = dict(window_pool_summary["next_prediction"]["variant_recent_avgs"])
            adaptive_summary = {
                "variant_names": list(adaptive_ranking_cfg["variant_names"]),
                "fallback_name": str(adaptive_ranking_cfg["fallback_name"]),
                "lookback": int(adaptive_ranking_cfg["lookback"]),
                "min_history": int(adaptive_ranking_cfg["min_history"]),
                "priority_bonus": float(adaptive_ranking_cfg["priority_bonus"]),
                "same_rule_only": bool(adaptive_ranking_cfg["same_rule_only"]),
                "chosen_counts": dict(sorted(selected_variant_counts.items())),
                "tier7_chosen_counts": dict(sorted(selected_variant_tier7_counts.items())),
                "next_prediction": {
                    "issue_id": next_issue_id,
                    "rule_mode": next_rule_mode,
                    "chosen_variant": next_variant,
                    "recent_avgs": next_recent_avgs,
                },
            }
        else:
            assert adaptive_histories_all is not None
            assert adaptive_histories_by_rule is not None
            next_issue_id = str(int(draws[-1].issue_id) + 1).zfill(len(draws[-1].issue_id))
            next_rule_mode = infer_prize_rule_mode(next_issue_id)
            next_score_histories = adaptive_histories_by_rule[next_rule_mode] if bool(adaptive_ranking_cfg["same_rule_only"]) else adaptive_histories_all
            next_variant, next_recent_avgs = choose_recent_variant(
                next_score_histories,
                fallback_name=str(adaptive_ranking_cfg["fallback_name"]),
                lookback=int(adaptive_ranking_cfg["lookback"]),
                min_history=int(adaptive_ranking_cfg["min_history"]),
            )
            adaptive_summary = {
                "variant_names": list(adaptive_ranking_cfg["variant_names"]),
                "fallback_name": str(adaptive_ranking_cfg["fallback_name"]),
                "lookback": int(adaptive_ranking_cfg["lookback"]),
                "min_history": int(adaptive_ranking_cfg["min_history"]),
                "priority_bonus": float(adaptive_ranking_cfg["priority_bonus"]),
                "same_rule_only": bool(adaptive_ranking_cfg["same_rule_only"]),
                "chosen_counts": dict(sorted(chosen_counts.items())),
                "tier7_chosen_counts": dict(sorted(tier7_chosen_counts.items())),
                "next_prediction": {
                    "issue_id": next_issue_id,
                    "rule_mode": next_rule_mode,
                    "chosen_variant": next_variant,
                    "recent_avgs": next_recent_avgs,
                },
            }

    payload = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "config": {
            "source_file": str(source_path),
            "source_hash": source_hash,
            "issue_count": len(issue_rows),
            "pool_size": int(args.pool_size),
            "simulations": int(args.simulations),
            "issue_sample_count": int(args.issue_sample_count),
            "back_weight": float(args.back_weight),
            "back_method": "pair_dirichlet_window_pool" if window_pool_summary is not None else "pair_dirichlet",
            "front_method": "front_dirichlet_window_pool" if window_pool_summary is not None else "front_dirichlet",
            "back_params": {
                "window": int(pair_cfg.get("window", 300)),
                "decay": float(pair_cfg.get("decay", 0.01)),
                "gamma": float(pair_cfg.get("gamma", 1.0)),
            },
            "front_params": {
                "window": int(front_cfg.get("window", 300)),
                "decay": float(front_cfg.get("decay", 0.01)),
                "alpha": float(front_cfg.get("alpha", 1.0)),
                "gap_beta": float(front_cfg.get("gap_beta", 0.2)),
                "number_pool_size": int(front_cfg.get("number_pool_size", 8)),
            },
            "ticket_ranking": {
                "strategy": ticket_strategy,
                "candidate_front_count": int(candidate_front_count),
                "candidate_back_count": int(candidate_back_count),
                "score_back_weight": float(ticket_ranking_cfg.get("score_back_weight", args.back_weight)),
                "rank_penalty": float(ticket_ranking_cfg.get("rank_penalty", 0.01)),
                "front_cap": ticket_ranking_cfg.get("front_cap"),
                "back_cap": ticket_ranking_cfg.get("back_cap"),
                "front_number_penalty": float(ticket_ranking_cfg.get("front_number_penalty", 0.0)),
                "back_number_penalty": float(ticket_ranking_cfg.get("back_number_penalty", 0.0)),
                "grid_front_count": int(ticket_ranking_cfg.get("grid_front_count", 10)),
                "grid_back_count": int(ticket_ranking_cfg.get("grid_back_count", 3)),
                "grid_order": str(ticket_ranking_cfg.get("grid_order", "front_first")),
            },
        },
        "strategy_summary": strategy_summary,
        "finance_summary": finance_summary,
        "random_summary": random_summary,
        "comparison": comparison,
    }
    if adaptive_summary is not None:
        payload["adaptive_ranking"] = adaptive_summary
    if window_pool_summary is not None:
        payload["window_pool"] = window_pool_summary

    root_dir = paths.reports_dir / "front_back_pool_compare"
    run_dir = root_dir / f"front_back_pool30_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    json_path, rows_path, md_path = _save_outputs(payload, issue_rows, report_dir=run_dir)
    latest_json = root_dir / "front_back_pool30_compare_latest.json"
    latest_md = root_dir / "front_back_pool30_compare_latest.md"
    latest_rows = root_dir / "front_back_pool30_issue_rows_latest.jsonl"
    latest_json.write_text(json_path.read_text(encoding="utf-8"), encoding="utf-8")
    latest_md.write_text(md_path.read_text(encoding="utf-8"), encoding="utf-8")
    latest_rows.write_text(rows_path.read_text(encoding="utf-8"), encoding="utf-8")

    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
