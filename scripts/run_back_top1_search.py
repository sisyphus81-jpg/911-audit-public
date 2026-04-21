from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.run_front_back_pool30_compare import (
    METRIC_NAMES,
    _distribution_summary,
    _evaluate_ticket_block,
    _p_value_random_ge,
    _simulate_random_totals,
    _summarize_finance,
)
from src.dlt_back.backtest.issue_state_cache import build_front_back_issue_states, resolve_state_workers
from src.dlt_back.clean import attach_rule_versions, normalize_back_draw_rows
from src.dlt_back.io import file_sha256, load_clean_rows, resolve_source_file
from src.dlt_back.models import predict_front_dirichlet, predict_pair_dirichlet
from src.dlt_back.single_ticket import evaluate_single_case_rows
from src.utils import AppConfig, PathManager, setup_logging


def make_layers(
    *,
    main_window: int,
    short_window: int | None = None,
    short_weight: float = 1.6,
    main_weight: float = 1.0,
    mid_window: int = 300,
    mid_weight: float = 0.35,
) -> list[dict[str, float]]:
    layers: list[dict[str, float]] = []
    if short_window is not None:
        layers.append({"window": float(short_window), "weight": float(short_weight)})
    layers.append({"window": float(main_window), "weight": float(main_weight)})
    layers.append({"window": float(mid_window), "weight": float(mid_weight)})
    return layers


def build_back_cases(base_pair_cfg: dict[str, object], base_front_cfg: dict[str, object]) -> list[dict[str, object]]:
    def pair_case(
        name: str,
        *,
        decay: float,
        gamma: float = 1.0,
        recency_layers: list[dict[str, float]] | None = None,
    ) -> dict[str, object]:
        return {
            "name": name,
            "pair_cfg": {
                **dict(base_pair_cfg),
                "decay": float(decay),
                "gamma": float(gamma),
                "recency_layers": list(recency_layers or []),
            },
            "front_cfg": dict(base_front_cfg),
        }

    return [
        pair_case("base_d000", decay=0.0),
        pair_case("base_d005", decay=0.005),
        pair_case("base_d010", decay=0.01),
        pair_case("base_d015", decay=0.015),
        pair_case("main150_d005", decay=0.005, recency_layers=make_layers(main_window=150)),
        pair_case("main150_d010", decay=0.01, recency_layers=make_layers(main_window=150)),
        pair_case("main120_d005", decay=0.005, recency_layers=make_layers(main_window=120)),
        pair_case("main120_d010", decay=0.01, recency_layers=make_layers(main_window=120)),
        pair_case("main100_d005", decay=0.005, recency_layers=make_layers(main_window=100)),
        pair_case("main100_d010", decay=0.01, recency_layers=make_layers(main_window=100)),
        pair_case("main080_d010", decay=0.01, recency_layers=make_layers(main_window=80)),
        pair_case("short30_main150", decay=0.01, recency_layers=make_layers(main_window=150, short_window=30)),
        pair_case("short50_main120", decay=0.01, recency_layers=make_layers(main_window=120, short_window=50)),
        pair_case("short30_main120", decay=0.01, recency_layers=make_layers(main_window=120, short_window=30)),
        pair_case("short50_main100", decay=0.01, recency_layers=make_layers(main_window=100, short_window=50)),
        pair_case("short30_main100", decay=0.01, recency_layers=make_layers(main_window=100, short_window=30)),
        pair_case("short20_main080", decay=0.01, recency_layers=make_layers(main_window=80, short_window=20)),
        pair_case("short30_main080", decay=0.01, recency_layers=make_layers(main_window=80, short_window=30)),
    ]


def recent_summary(issue_rows: list[dict[str, object]], recent_n: int) -> dict[str, float]:
    rows = issue_rows[-recent_n:] if recent_n > 0 else issue_rows
    return {
        "back_atomic": float(sum(float(row["total_back_atomic_hit_count"]) for row in rows)),
        "back_full": float(sum(float(row["total_back_full_hit_count"]) for row in rows)),
        "front_hits": float(sum(float(row["total_front_hit_count"]) for row in rows)),
        "profit": round(float(sum(float(row["ticket_profit"]) for row in rows)), 2),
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
    rows = load_clean_rows(source_path)
    draws = normalize_back_draw_rows(rows, source_path, source_hash)
    draws = attach_rule_versions(draws, config.get("backtest.rule_versions", []))

    min_train_draws = int(config.get("backtest.min_train_draws", 300))
    pair_cfg = dict(config.get("backtest.pair", {}))
    front_cfg = dict(config.get("backtest.front", {}))
    workers = int(resolve_state_workers(config, default_value=1))
    cases = build_back_cases(pair_cfg, front_cfg)

    case_rows: list[dict[str, object]] = []
    best_case_payload: dict[str, object] | None = None

    for case in cases:
        states = build_front_back_issue_states(
            draws=draws,
            source_hash=source_hash,
            min_train_draws=int(min_train_draws),
            pair_cfg=dict(case["pair_cfg"]),
            front_cfg=dict(case["front_cfg"]),
            max_front_count=1,
            max_back_count=1,
            cache_dir=paths.processed_dir / "state_cache",
            cache_name=f"back_top1_search_{case['name']}",
            enable_cache=bool(config.get("backtest.state_cache_enabled", True)),
            workers=int(workers),
        )
        result = evaluate_single_case_rows(
            case_name=str(case["name"]),
            states=states,
            initial_history_fronts=[draw.front_numbers for draw in draws[:min_train_draws] if len(draw.front_numbers) == 5],
            back_weight=3.0,
            evaluate_ticket_block=_evaluate_ticket_block,
            metric_names=METRIC_NAMES,
            single_space_cfg={"enabled": False},
        )
        finance = _summarize_finance(result["issue_rows"])
        row = {
            "case_name": str(case["name"]),
            "pair_params": {
                "decay": float(case["pair_cfg"].get("decay", 0.01)),
                "gamma": float(case["pair_cfg"].get("gamma", 1.0)),
                "recency_layers": list(case["pair_cfg"].get("recency_layers", [])),
            },
            "total_back_atomic_hit_count": float(result["strategy_summary"]["total_back_atomic_hit_count"]),
            "total_back_full_hit_count": float(result["strategy_summary"]["total_back_full_hit_count"]),
            "total_front_hit_count": float(result["strategy_summary"]["total_front_hit_count"]),
            "avg_back_atomic_hits_per_issue": float(result["strategy_summary"]["avg_back_atomic_hits_per_issue"]),
            "back_full_cover_rate": float(result["strategy_summary"]["back_full_cover_rate"]),
            "total_profit": float(finance["total_profit"]),
            "roi": float(finance["roi"]),
            "recent10": recent_summary(result["issue_rows"], 10),
            "recent30": recent_summary(result["issue_rows"], 30),
            "next_prediction": dict(result["next_prediction"]),
        }
        case_rows.append(row)
        if best_case_payload is None:
            best_case_payload = {"case": row, "result": result}
        else:
            best_row = best_case_payload["case"]
            if (
                row["total_back_full_hit_count"],
                row["total_back_atomic_hit_count"],
                row["recent30"]["back_full"],
                row["recent10"]["back_full"],
            ) > (
                best_row["total_back_full_hit_count"],
                best_row["total_back_atomic_hit_count"],
                best_row["recent30"]["back_full"],
                best_row["recent10"]["back_full"],
            ):
                best_case_payload = {"case": row, "result": result}

    case_rows.sort(
        key=lambda item: (
            float(item["total_back_full_hit_count"]),
            float(item["total_back_atomic_hit_count"]),
            float(item["recent30"]["back_full"]),
            float(item["recent10"]["back_full"]),
        ),
        reverse=True,
    )

    random_totals = _simulate_random_totals(
        issue_count=len(best_case_payload["result"]["issue_rows"]),
        pool_size=1,
        simulations=3000,
        seed=int(config.get("backtest.random_seed", 42)),
        issue_sample_count=4096,
        back_weight=3.0,
    )
    best_case = dict(best_case_payload["case"])
    best_case["random_compare"] = {
        "total_back_atomic_hit_count": {
            "strategy": float(best_case["total_back_atomic_hit_count"]),
            "random_mean": _distribution_summary(random_totals["total_back_atomic_hit_count"])["mean"],
            "p_value_random_ge_strategy": _p_value_random_ge(
                random_totals["total_back_atomic_hit_count"],
                float(best_case["total_back_atomic_hit_count"]),
            ),
        },
        "total_back_full_hit_count": {
            "strategy": float(best_case["total_back_full_hit_count"]),
            "random_mean": _distribution_summary(random_totals["total_back_full_hit_count"])["mean"],
            "p_value_random_ge_strategy": _p_value_random_ge(
                random_totals["total_back_full_hit_count"],
                float(best_case["total_back_full_hit_count"]),
            ),
        },
    }

    latest_issue_id = draws[-1].issue_id
    prediction_issue_id = str(int(latest_issue_id) + 1).zfill(len(latest_issue_id))
    best_pair_cfg = next(
        dict(case["pair_cfg"])
        for case in cases
        if str(case["name"]) == str(best_case["case_name"])
    )
    back_history = [draw.back_numbers for draw in draws]
    front_history = [draw.front_numbers for draw in draws if len(draw.front_numbers) == 5]
    back_prediction = predict_pair_dirichlet(
        back_history,
        window=int(best_pair_cfg.get("window", 300)),
        decay=float(best_pair_cfg.get("decay", 0.01)),
        gamma=float(best_pair_cfg.get("gamma", 1.0)),
        topk=1,
        recency_layers=best_pair_cfg.get("recency_layers"),
    )
    front_prediction = predict_front_dirichlet(
        front_history,
        window=int(front_cfg.get("window", 300)),
        decay=float(front_cfg.get("decay", 0.01)),
        alpha=float(front_cfg.get("alpha", 1.0)),
        gap_beta=float(front_cfg.get("gap_beta", 0.2)),
        number_pool_size=int(front_cfg.get("number_pool_size", 8)),
        topk=1,
        recency_layers=front_cfg.get("recency_layers"),
    )

    payload = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "source_file": str(source_path),
        "source_hash": source_hash,
        "issue_count": len(best_case_payload["result"]["issue_rows"]),
        "search_goal": "back_top1_exact_first",
        "case_count": len(case_rows),
        "best_case": best_case,
        "case_table": case_rows,
        "prediction_issue_id": prediction_issue_id,
        "prediction_ticket1": {
            "front": list(front_prediction.top1_front),
            "back": list(back_prediction.top1_pair),
        },
    }

    report_root = paths.reports_dir / "back_top1_search"
    report_root.mkdir(parents=True, exist_ok=True)
    run_path = report_root / f"back_top1_search_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    latest_path = report_root / "back_top1_search_latest.json"
    run_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    latest_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    prediction_path = paths.reports_dir / "predictions" / f"predict_{prediction_issue_id}_back_top1_search_best.json"
    prediction_path.write_text(
        json.dumps(
            {
                "created_at": payload["created_at"],
                "prediction_issue_id": prediction_issue_id,
                "best_case_name": best_case["case_name"],
                "best_case_pair_params": best_case["pair_params"],
                "ticket1": payload["prediction_ticket1"],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
