from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import datetime
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]

ALLOWED_OUTPUTS = {
    "CHATGPT_INDEX.md",
    "REPO_SNAPSHOT.json",
    "MANIFEST_files.txt",
    "MANIFEST_sha256.txt",
}

PINNED_CONTEXT_FILES = {
    "CHATGPT_INDEX.md",
    "REPO_SNAPSHOT.json",
    "MANIFEST_files.txt",
    "MANIFEST_sha256.txt",
    "README_FOR_GPT.md",
    "开发记录.txt",
    "规则书.txt",
    "项目总览.md",
    "scripts/update_chatgpt_context.py",
}

MUST_READ = [
    "规则书.txt",
    "开发记录.txt",
    "项目总览.md",
    "README_FOR_GPT.md",
    "CHATGPT_INDEX.md",
]

ENTRYPOINTS = [
    "scripts/run_right_tail_mainline_v1.py",
    "scripts/run_gptpro_v2_audit.py",
]

FORMAL_DATA = [
    "data/raw/dlt_clean_20260420_26041_merged.json",
    "data/raw/dlt_clean_20260420_26041_merged.csv",
]

QUARANTINE_DATA = [
    "data/quarantine/dlt_clean_20260420_26042_dummy_for_prediction.json",
]

V1_REPORTS = [
    "reports/v1/right_tail_mainline_v1/right_tail_mainline_v1_backtest_latest.md",
    "reports/v1/right_tail_mainline_v1/right_tail_mainline_v1_backtest_latest.json",
    "reports/v1/right_tail_mainline_v1/right_tail_mainline_v1_predict_latest.md",
    "reports/v1/right_tail_mainline_v1/right_tail_mainline_v1_predict_latest.json",
]

V2_REPORTS = [
    "reports/v2/dummy_guard_audit_latest.md",
    "reports/v2/dummy_guard_audit_latest.json",
    "reports/v2/layer2_recall_cost_curve_latest.md",
    "reports/v2/layer2_recall_cost_curve_latest.json",
    "reports/v2/blocker_ablation_soft_rerank_latest.md",
    "reports/v2/blocker_ablation_soft_rerank_latest.json",
]


def run_git(args: list[str]) -> str:
    result = subprocess.run(
        ["git", "-C", str(ROOT_DIR), *args],
        check=True,
        capture_output=True,
    )
    return result.stdout.decode("utf-8", errors="replace").strip()


def git_tracked_files() -> list[str]:
    raw = subprocess.check_output(
        ["git", "-C", str(ROOT_DIR), "-c", "core.quotePath=false", "ls-files", "-z"]
    )
    paths = [item for item in raw.decode("utf-8", errors="replace").split("\0") if item]
    for relative_path in PINNED_CONTEXT_FILES:
        if (ROOT_DIR / relative_path).exists() and relative_path not in paths:
            paths.append(relative_path)
    return sorted(path.replace("\\", "/") for path in paths)


def write_text(relative_path: str, content: str) -> None:
    if relative_path not in ALLOWED_OUTPUTS:
        raise ValueError(f"refusing to update non-context file: {relative_path}")
    (ROOT_DIR / relative_path).write_text(content, encoding="utf-8", newline="\n")


def render_chatgpt_index(updated_at: str, branch: str, commit: str) -> str:
    return f"""# CHATGPT_INDEX

更新时间：{updated_at}
当前分支：{branch}
当前 commit：{commit}

## 每次开工必读

1. 规则书.txt
2. 开发记录.txt
3. 项目总览.md
4. README_FOR_GPT.md
5. CHATGPT_INDEX.md

## 当前主线入口

- scripts/run_right_tail_mainline_v1.py
- scripts/run_gptpro_v2_audit.py

## 当前权威数据

- data/raw/dlt_clean_20260420_26041_merged.json
- data/raw/dlt_clean_20260420_26041_merged.csv

## dummy / quarantine

- data/quarantine/dlt_clean_20260420_26042_dummy_for_prediction.json

正式 train/backtest/predict 不准读取 quarantine。

## 当前关键报告

### v1
- reports/v1/right_tail_mainline_v1/right_tail_mainline_v1_backtest_latest.md
- reports/v1/right_tail_mainline_v1/right_tail_mainline_v1_backtest_latest.json
- reports/v1/right_tail_mainline_v1/right_tail_mainline_v1_predict_latest.md
- reports/v1/right_tail_mainline_v1/right_tail_mainline_v1_predict_latest.json

### v2
- reports/v2/dummy_guard_audit_latest.md
- reports/v2/dummy_guard_audit_latest.json
- reports/v2/layer2_recall_cost_curve_latest.md
- reports/v2/layer2_recall_cost_curve_latest.json
- reports/v2/blocker_ablation_soft_rerank_latest.md
- reports/v2/blocker_ablation_soft_rerank_latest.json

## 给 ChatGPT 的读取建议

不要先搜索。
优先按路径读取：

1. CHATGPT_INDEX.md
2. 规则书.txt
3. 开发记录.txt
4. 项目总览.md
5. README_FOR_GPT.md
6. MANIFEST_files.txt
7. MANIFEST_sha256.txt

如果搜索不到中文文件名，直接按路径读取。

重点：这个文件必须永远保持在根目录，名字不要变。

## 更新索引命令

```powershell
python scripts/update_chatgpt_context.py
git add CHATGPT_INDEX.md REPO_SNAPSHOT.json MANIFEST_files.txt MANIFEST_sha256.txt
git commit -m "Update ChatGPT context index"
git push
```

## 生成 ChatGPT 上下文包

```powershell
python scripts/build_chatgpt_context_pack.py
```
"""


def render_repo_snapshot(updated_at: str, branch: str, commit: str) -> str:
    payload = {
        "updated_at": updated_at,
        "branch": branch,
        "commit": commit,
        "project": "911",
        "current_mainline": "RightTail Mainline v1",
        "must_read": MUST_READ,
        "entrypoints": ENTRYPOINTS,
        "formal_data": FORMAL_DATA,
        "quarantine_data": QUARANTINE_DATA,
        "do_not_run_without_user_authorization": [
            "scripts/run_right_tail_mainline_v1.py",
            "scripts/run_gptpro_v2_audit.py",
            "any script that overwrites latest reports",
        ],
    }
    return json.dumps(payload, ensure_ascii=False, indent=2) + "\n"


def update_manifests(paths: list[str]) -> None:
    write_text("MANIFEST_files.txt", "\n".join(paths) + "\n")
    rows: list[str] = []
    for relative_path in paths:
        if relative_path == "MANIFEST_sha256.txt":
            continue
        file_path = ROOT_DIR / relative_path
        if not file_path.is_file():
            continue
        digest = hashlib.sha256(file_path.read_bytes()).hexdigest()
        rows.append(f"{digest}  {relative_path}")
    write_text("MANIFEST_sha256.txt", "\n".join(rows) + "\n")


def main() -> int:
    updated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    branch = run_git(["branch", "--show-current"]) or "main"
    commit = run_git(["rev-parse", "HEAD"])

    write_text("CHATGPT_INDEX.md", render_chatgpt_index(updated_at, branch, commit))
    write_text("REPO_SNAPSHOT.json", render_repo_snapshot(updated_at, branch, commit))
    update_manifests(git_tracked_files())

    print(f"updated CHATGPT context index for {branch}@{commit}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
