from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.prepare_sisyphus_training_batch import issue_range, write_text
from scripts.build_sisyphus_freeze_pack import PREDICTOR_ROOT
from src.dlt_back.clean import attach_rule_versions, normalize_back_draw_rows
from src.dlt_back.io import file_sha256, load_clean_rows, resolve_source_file
from src.utils import AppConfig


def load_draws(source_file: str | None = None):
    config = AppConfig(ROOT_DIR)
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
    return draws


def find_draw(draws, issue_id: str):
    for draw in draws:
        if str(draw.issue_id) == str(issue_id):
            return draw
    raise ValueError(f"issue {issue_id} not found")


def build_actual_result(draw) -> dict[str, object]:
    return {
        "issue_id": str(draw.issue_id),
        "draw_date": str(draw.draw_date),
        "front_numbers": [int(v) for v in draw.front_numbers],
        "back_numbers": [int(v) for v in draw.back_numbers],
        "prize_rule_mode": getattr(draw, "prize_rule_mode", None),
        "prize_level_count": getattr(draw, "prize_level_count", None),
        "sales_amount": getattr(draw, "sales_amount", None),
        "jackpot_amount": getattr(draw, "jackpot_amount", None),
    }


def build_review_request(issue_id: str) -> str:
    return "\n".join(
        [
            f"# 预测员复盘工单：{issue_id}",
            "",
            "这是用户指定预测员的复盘工单。只有 decision.md 已经落盘后，才允许处理本工单。",
            "本次任务：",
            f"1. 读取 `issues\\{issue_id}\\decision.md`。",
            f"2. 读取 `issues\\{issue_id}\\actual_result.json`。",
            "3. 按固定复盘模板写入 `issues\\{issue_id}\\review.md`。",
            "4. 明确区分：选号问题、结构问题、风险判断问题、风格判断问题。",
            "5. 更新 `memory\\experience_summary.md`。",
            "6. 如本期样本无效或材料缺失，直接写明原因，不准编造。",
        ]
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare actual results and review requests for a main Codex predictor training batch.")
    parser.add_argument("--start-issue", required=True)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--source-file", default=None)
    args = parser.parse_args()

    if args.count <= 0:
        raise ValueError("count must be positive")

    draws = load_draws(args.source_file)
    issues = issue_range(args.start_issue, args.count)
    prepared: list[dict[str, str]] = []
    for issue_id in issues:
        issue_dir = PREDICTOR_ROOT / "issues" / issue_id
        if not (issue_dir / "decision.md").exists():
            continue
        draw = find_draw(draws, issue_id)
        actual_path = issue_dir / "actual_result.json"
        review_request_path = PREDICTOR_ROOT / "reviews" / f"{issue_id}_review_request.md"
        write_text(actual_path, json.dumps(build_actual_result(draw), ensure_ascii=False, indent=2))
        write_text(review_request_path, build_review_request(issue_id))
        prepared.append(
            {
                "issue_id": issue_id,
                "actual_result_path": str(actual_path),
                "review_request_path": str(review_request_path),
            }
        )

    manifest = {
        "batch_name": f"codex_predictor_review_{args.start_issue}_{issues[-1]}",
        "start_issue": args.start_issue,
        "end_issue": issues[-1],
        "issue_count": len(issues),
        "prepared_count": len(prepared),
        "prepared": prepared,
    }
    manifest_path = PREDICTOR_ROOT / "reviews" / f"batch_{args.start_issue}_{issues[-1]}_review.json"
    write_text(manifest_path, json.dumps(manifest, ensure_ascii=False, indent=2))
    print(json.dumps({"manifest_path": str(manifest_path), "prepared_count": len(prepared)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
