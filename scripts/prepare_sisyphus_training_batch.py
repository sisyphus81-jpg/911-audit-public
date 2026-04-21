from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.build_sisyphus_freeze_pack import PREDICTOR_ROOT, build_freeze_pack, invalidate_issue


def issue_range(start_issue: str, count: int) -> list[str]:
    start = int(start_issue)
    return [str(start + offset) for offset in range(count)]


def write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def build_request(issue_id: str) -> str:
    return "\n".join(
        [
            f"# 预测员工单：{issue_id}",
            "",
            "这是用户指定预测员的预测工单，不是当前 Codex 工程组的最终预测任务。",
            "预测前只能读取当期冻结包、CodexPredictor 记忆、规则和已经完成的历史复盘。",
            "如果某期带 `INVALID.txt`，必须忽略，不能写入经验。",
            "",
            "本次任务：",
            f"1. 读取 `issues\\{issue_id}\\` 下的冻结包。",
            f"2. 必须读取 `issues\\{issue_id}\\module_signal_snapshot.json`，这是已检验模组的当期信号快照。",
            "3. 只基于冻结包里的信号，自己生成最终一注。",
            "4. 不准打开 actual_result.json，不准运行 review 脚本。",
            f"5. 按固定决策模板写入 `issues\\{issue_id}\\decision.md`。",
            "6. 如果冻结包内含 `trusted_signal_registry.json`，只能把其中内容当作已验证信号说明，不能当成最终票。",
            "7. decision.md 落盘前，不准读取目标期及之后的开奖数据。",
            "",
            "提醒：",
            "- 预测前不准看未来。",
            "- 不准跳过 module_signal_snapshot.json。",
            "- 必须审查 clean_release_module 和 back_singleton_module。",
            "- 不准把信号当成最终答案。",
            "- 每期只出一注。",
            "- 已经看过开奖结果的期号不能重做干净预测。",
        ]
    )


def build_manifest(start_issue: str, issues: list[str]) -> dict[str, object]:
    return {
        "batch_name": f"codex_predictor_training_{start_issue}_{issues[-1]}",
        "start_issue": start_issue,
        "end_issue": issues[-1],
        "issue_count": len(issues),
        "issues": issues,
        "mode": "historical_replay_training",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare a batch of main Codex predictor training freeze packs and decision requests.")
    parser.add_argument("--start-issue", required=True)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--source-file", default=None)
    parser.add_argument("--invalidate-23001", action="store_true", default=False)
    args = parser.parse_args()

    if args.count <= 0:
        raise ValueError("count must be positive")

    if args.invalidate_23001:
        invalidate_issue("23001", "旧信息层越权给了完整候选票，训练样本作废，不得进入经验库。")

    issues = issue_range(args.start_issue, args.count)
    prepared: list[dict[str, str]] = []
    for issue_id in issues:
        issue_dir = build_freeze_pack(issue_id=issue_id, source_file=args.source_file)
        request_path = PREDICTOR_ROOT / "requests" / f"{issue_id}_request.md"
        write_text(request_path, build_request(issue_id))
        prepared.append(
            {
                "issue_id": issue_id,
                "issue_dir": str(issue_dir),
                "request_path": str(request_path),
            }
        )

    batch_manifest = build_manifest(args.start_issue, issues)
    batch_manifest["prepared"] = prepared
    manifest_path = PREDICTOR_ROOT / "requests" / f"batch_{args.start_issue}_{issues[-1]}_training.json"
    write_text(manifest_path, json.dumps(batch_manifest, ensure_ascii=False, indent=2))
    print(json.dumps({"manifest_path": str(manifest_path), "issue_count": len(issues)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
