from __future__ import annotations

import json
import subprocess
import zipfile
from datetime import datetime
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT_DIR / "dist" / "chatgpt_context"

INCLUDE_FILES = [
    "CHATGPT_INDEX.md",
    "REPO_SNAPSHOT.json",
    "MANIFEST_files.txt",
    "MANIFEST_sha256.txt",
    "README_FOR_GPT.md",
    "项目总览.md",
    "规则书.txt",
    "开发记录.txt",
    "requirements.txt",
    "scripts/run_right_tail_mainline_v1.py",
    "scripts/run_gptpro_v2_audit.py",
    "scripts/run_right_tail_predraw_entry_audit.py",
    "scripts/run_right_tail_structure_exhaustive_miner.py",
    "tests/test_gptpro_v2_audit_contracts.py",
    "reports/v2/dummy_guard_audit_latest.md",
    "reports/v2/dummy_guard_audit_latest.json",
    "reports/v2/layer2_recall_cost_curve_latest.md",
    "reports/v2/layer2_recall_cost_curve_latest.json",
    "reports/v2/blocker_ablation_soft_rerank_latest.md",
    "reports/v2/blocker_ablation_soft_rerank_latest.json",
    "reports/v1/right_tail_mainline_v1/right_tail_mainline_v1_backtest_latest.md",
    "reports/v1/right_tail_mainline_v1/right_tail_mainline_v1_backtest_latest.json",
    "reports/v1/right_tail_mainline_v1/right_tail_mainline_v1_predict_latest.md",
    "reports/v1/right_tail_mainline_v1/right_tail_mainline_v1_predict_latest.json",
]

READING_ORDER = [
    "CHATGPT_INDEX.md",
    "开发记录.txt",
    "规则书.txt",
    "项目总览.md",
    "README_FOR_GPT.md",
    "REPO_SNAPSHOT.json",
    "MANIFEST_files.txt",
    "MANIFEST_sha256.txt",
]

FORBIDDEN_PREFIXES = (
    "data/raw/",
    "data/quarantine/",
    "logs/",
    "stdout_stderr/",
)

FORBIDDEN_DETAIL_SUFFIXES = (
    ".jsonl",
    ".csv",
)

MAX_FILE_BYTES = 2 * 1024 * 1024


def run_git(args: list[str]) -> str:
    result = subprocess.run(
        ["git", "-C", str(ROOT_DIR), *args],
        check=True,
        capture_output=True,
    )
    return result.stdout.decode("utf-8", errors="replace").strip()


def validate_include_files() -> list[Path]:
    paths: list[Path] = []
    for relative_path in INCLUDE_FILES:
        normalized = relative_path.replace("\\", "/")
        if normalized.startswith(FORBIDDEN_PREFIXES):
            raise ValueError(f"refusing to pack forbidden data path: {relative_path}")
        if normalized.startswith("reports/") and normalized.endswith(FORBIDDEN_DETAIL_SUFFIXES):
            raise ValueError(f"refusing to pack report detail file: {relative_path}")

        path = ROOT_DIR / relative_path
        if not path.is_file():
            raise FileNotFoundError(f"required context file is missing: {relative_path}")
        if path.stat().st_size > MAX_FILE_BYTES:
            raise ValueError(f"context file is too large for quick pack: {relative_path}")
        paths.append(path)
    return paths


def render_readme(branch: str, commit: str, commit_short: str, packed_at: str) -> str:
    file_list = "\n".join(f"- {relative_path}" for relative_path in INCLUDE_FILES)
    reading_order = "\n".join(f"{index}. {path}" for index, path in enumerate(READING_ORDER, start=1))
    return f"""# ChatGPT Context Pack

仓库名：sisyphus81-jpg/911

分支：{branch}

commit：{commit}

打包时间：{packed_at}

## 包内文件列表

{file_list}

## 给 ChatGPT 的读取顺序

{reading_order}

## 说明

这是只读上下文包，不是完整项目，不包含大数据，不可当完整复现包。

本包用于让 ChatGPT 在没有 GitHub 连接器搜索索引的情况下，快速按固定路径读取项目上下文、主线入口、轻量报告和审计约束。

`PACK_SNAPSHOT.json` 记录实际打包时的 HEAD，是判断本 zip 对应 commit 的唯一权威来源。包内 `CHATGPT_INDEX.md` 和 `REPO_SNAPSHOT.json` 记录的是索引生成时的 commit，允许滞后于实际打包 HEAD。
"""


def render_pack_snapshot(branch: str, commit: str, commit_short: str, packed_at: str) -> str:
    payload = {
        "repository": "sisyphus81-jpg/911",
        "branch": branch,
        "commit": commit,
        "commit_short": commit_short,
        "packed_at": packed_at,
        "authoritative_commit_source": "PACK_SNAPSHOT.json",
        "notes": [
            "This file is generated dynamically inside the context pack.",
            "CHATGPT_INDEX.md and REPO_SNAPSHOT.json may record an older index-generation commit.",
            "The pack is read-only context, not a complete reproducibility package.",
        ],
    }
    return json.dumps(payload, ensure_ascii=False, indent=2) + "\n"


def build_context_pack() -> Path:
    branch = run_git(["branch", "--show-current"]) or "main"
    commit = run_git(["rev-parse", "HEAD"])
    commit_short = run_git(["rev-parse", "--short", "HEAD"])
    packed_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    files = validate_include_files()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    zip_path = OUTPUT_DIR / f"chatgpt_context_{commit_short}.zip"

    readme = render_readme(branch, commit, commit_short, packed_at)
    pack_snapshot = render_pack_snapshot(branch, commit, commit_short, packed_at)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        archive.writestr("CONTEXT_PACK_README.md", readme)
        archive.writestr("PACK_SNAPSHOT.json", pack_snapshot)
        for path in files:
            archive.write(path, path.relative_to(ROOT_DIR).as_posix())

    return zip_path


def main() -> int:
    zip_path = build_context_pack()
    relative = zip_path.relative_to(ROOT_DIR).as_posix()
    print("已生成 ChatGPT 上下文包：")
    print(relative)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
