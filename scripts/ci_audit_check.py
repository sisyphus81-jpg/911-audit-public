from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]

REQUIRED_FILES = [
    ".github/workflows/audit-check.yml",
    "CHATGPT_INDEX.md",
    "REPO_SNAPSHOT.json",
    "scripts/ci_audit_check.py",
    "scripts/update_chatgpt_context.py",
    "scripts/build_chatgpt_context_pack.py",
    "scripts/sync_public_audit_mirror.py",
    "scripts/run_gptpro_v2_audit.py",
    "scripts/run_right_tail_mainline_v1.py",
    "scripts/run_right_tail_predraw_entry_audit.py",
    "scripts/run_right_tail_structure_exhaustive_miner.py",
    "scripts/run_front4_skeleton_rank_diagnostics.py",
    "scripts/run_front4_iterative_blocker_sweeper.py",
    "scripts/run_candidate_pool_topk_ceiling_review.py",
    "scripts/run_window_combo_entity_feature_ablation_exact.py",
    "src/data/cleaner.py",
    "src/dlt_back/clean/normalize.py",
    "config/app.yaml",
    "config/backtest.yaml",
    "data/raw/dlt_clean_20260420_26041_merged.csv",
    "data/raw/dlt_clean_20260420_26041_merged.json",
    "data/quarantine/dlt_clean_20260420_26042_dummy_for_prediction.json",
    "reports/v1/right_tail_mainline_v1/right_tail_mainline_v1_backtest_latest.json",
    "reports/v1/right_tail_mainline_v1/right_tail_mainline_v1_predict_latest.json",
    "reports/v1/right_tail_samples/front4_2025_apply_iterative_blocker_latest.json",
    "reports/v1/right_tail_samples/front4_2025_correct_flow_backtest_latest.json",
    "reports/v2/dummy_guard_audit_latest.json",
    "reports/v2/dummy_guard_audit_latest.md",
    "reports/v2/layer2_recall_cost_curve_latest.json",
    "reports/v2/layer2_recall_cost_curve_latest.md",
    "reports/v2/layer2_recall_cost_curve_rows_latest.jsonl",
    "reports/v2/blocker_ablation_soft_rerank_latest.json",
    "reports/v2/blocker_ablation_soft_rerank_latest.md",
    "reports/v2/blocker_ablation_soft_rerank_rows_latest.jsonl",
    "tests/test_gptpro_v2_audit_contracts.py",
    "README_FOR_GPT.md",
    "SYNC_POLICY.md",
    "PACKING_REPORT.md",
    "REPRODUCTION_MAP.csv",
    "MANIFEST_files.txt",
    "MANIFEST_sha256.txt",
    "DEVELOPMENT_RECORD_SANITIZATION.md",
    "开发记录.txt",
    "规则书.txt",
    "项目总览.md",
]

REPRODUCTION_COLUMNS = [
    "report_path",
    "script_path",
    "command_used",
    "input_files",
    "output_files",
    "config_files",
    "random_seed",
    "device_cpu_or_gpu",
    "created_at",
    "runtime_sec",
    "git_commit",
    "notes",
]

EXPECTED_TOP_LEVELS = [500, 1000, 2000, 3000, 5000, 8000, 10000, 15000, 20000]

FORBIDDEN_PATH_PARTS = [
    "/.venv/",
    "/venv/",
    "/envs/",
    "/__pycache__/",
    "/node_modules/",
    "/.mypy_cache/",
    "/.pytest_cache/",
    "/.ruff_cache/",
    "/.cache/",
]
FORBIDDEN_BASENAMES = {
    ".env",
    ".env.local",
    ".env.production",
    ".env.development",
    ".npmrc",
    ".pypirc",
    ".netrc",
}
FORBIDDEN_SUFFIXES = {
    ".pyc",
    ".pyo",
    ".pkl",
    ".pickle",
    ".npz",
    ".pt",
    ".pth",
    ".ckpt",
    ".onnx",
    ".safetensors",
    ".h5",
    ".bin",
}

TEXT_SUFFIXES = {
    ".bat",
    ".cfg",
    ".csv",
    ".ini",
    ".json",
    ".jsonl",
    ".log",
    ".md",
    ".ps1",
    ".py",
    ".toml",
    ".txt",
    ".yaml",
    ".yml",
}
MAX_SECRET_SCAN_BYTES = 1 * 1024 * 1024
MAX_SOURCE_SECRET_SCAN_BYTES = 10 * 1024 * 1024
SOURCE_SECRET_SCAN_PREFIXES = (
    ".github/",
    "config/",
    "scripts/",
    "src/",
    "tests/",
)

SECRET_PATTERNS = [
    ("openai_key", re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b")),
    ("github_token", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9_]{20,}\b")),
    ("github_pat", re.compile(r"\bgithub_pat_[A-Za-z0-9_]{22,}\b")),
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("private_key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
    ("bearer_token", re.compile(r"\bbearer\s+[A-Za-z0-9._~+/=-]{30,}\b", re.IGNORECASE)),
    (
        "secret_assignment",
        re.compile(
            r"\b(?:api[_-]?key|access[_-]?token|refresh[_-]?token|client[_-]?secret|password|passwd|pwd)"
            r"\b\s*[:=]\s*['\"]?[A-Za-z0-9._~+/=-]{16,}['\"]?",
            re.IGNORECASE,
        ),
    ),
]


class AuditFailure(Exception):
    pass


def run_git_ls_files() -> list[str]:
    try:
        result = subprocess.run(
            ["git", "-C", str(ROOT_DIR), "ls-files"],
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
    except Exception:
        return [
            path.relative_to(ROOT_DIR).as_posix()
            for path in ROOT_DIR.rglob("*")
            if path.is_file() and ".git" not in path.parts
        ]
    return [line.strip().replace("\\", "/") for line in result.stdout.splitlines() if line.strip()]


def require_file(relative_path: str) -> Path:
    path = ROOT_DIR / relative_path
    if not path.is_file():
        raise AuditFailure(f"missing required file: {relative_path}")
    return path


def load_json(relative_path: str) -> object:
    with require_file(relative_path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def check_required_files() -> None:
    missing = [path for path in REQUIRED_FILES if not (ROOT_DIR / path).is_file()]
    if missing:
        raise AuditFailure("missing required files:\n" + "\n".join(f"- {path}" for path in missing))


def check_forbidden_paths(files: list[str]) -> None:
    violations: list[str] = []
    for file_name in files:
        normalized = "/" + file_name.replace("\\", "/")
        base_name = Path(file_name).name.lower()
        suffix = Path(file_name).suffix.lower()
        if base_name in FORBIDDEN_BASENAMES:
            violations.append(file_name)
        elif any(part in normalized for part in FORBIDDEN_PATH_PARTS):
            violations.append(file_name)
        elif suffix in FORBIDDEN_SUFFIXES:
            violations.append(file_name)
    if violations:
        raise AuditFailure("forbidden tracked paths:\n" + "\n".join(f"- {path}" for path in violations[:200]))


def check_dummy_isolation(files: list[str]) -> None:
    expected = "data/quarantine/dlt_clean_20260420_26042_dummy_for_prediction.json"
    dummy_files = [
        file_name
        for file_name in files
        if "dlt_clean_20260420_26042_dummy_for_prediction" in file_name
    ]
    unexpected = [file_name for file_name in dummy_files if file_name != expected]
    if unexpected:
        raise AuditFailure("dummy file outside quarantine:\n" + "\n".join(f"- {path}" for path in unexpected))
    if expected not in files:
        raise AuditFailure(f"missing quarantined dummy file: {expected}")


def check_secret_patterns(files: list[str]) -> None:
    hits: list[str] = []
    skipped_large: list[str] = []
    for file_name in files:
        path = ROOT_DIR / file_name
        if path.suffix.lower() not in TEXT_SUFFIXES or not path.is_file():
            continue
        size = path.stat().st_size
        max_bytes = (
            MAX_SOURCE_SECRET_SCAN_BYTES
            if file_name.startswith(SOURCE_SECRET_SCAN_PREFIXES)
            else MAX_SECRET_SCAN_BYTES
        )
        if size > max_bytes:
            skipped_large.append(file_name)
            continue
        try:
            handle = path.open("r", encoding="utf-8", errors="replace")
        except OSError:
            continue
        with handle:
            for line_number, line in enumerate(handle, start=1):
                for pattern_name, pattern in SECRET_PATTERNS:
                    if pattern.search(line):
                        hits.append(f"{file_name}:{line_number}:{pattern_name}")
                        break
    if hits:
        raise AuditFailure("high-confidence secret pattern hits:\n" + "\n".join(f"- {hit}" for hit in hits[:200]))
    if skipped_large:
        print(f"secret scan skipped {len(skipped_large)} large generated text files")


def check_reproduction_map() -> None:
    path = require_file("REPRODUCTION_MAP.csv")
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != REPRODUCTION_COLUMNS:
            raise AuditFailure(f"unexpected REPRODUCTION_MAP.csv columns: {reader.fieldnames}")
        rows = list(reader)
    if len(rows) < 5:
        raise AuditFailure("REPRODUCTION_MAP.csv has too few rows")
    missing_scripts = sorted({row["script_path"] for row in rows if row["script_path"] and not (ROOT_DIR / row["script_path"]).exists()})
    if missing_scripts:
        raise AuditFailure("REPRODUCTION_MAP.csv references missing scripts:\n" + "\n".join(f"- {path}" for path in missing_scripts))


def check_chatgpt_context_files() -> None:
    index_text = require_file("CHATGPT_INDEX.md").read_text(encoding="utf-8")
    snapshot = load_json("REPO_SNAPSHOT.json")
    manifest_text = require_file("MANIFEST_files.txt").read_text(encoding="utf-8")
    for relative_path in [
        "CHATGPT_INDEX.md",
        "REPO_SNAPSHOT.json",
        "MANIFEST_files.txt",
        "MANIFEST_sha256.txt",
        "README_FOR_GPT.md",
        "开发记录.txt",
        "规则书.txt",
        "项目总览.md",
    ]:
        if relative_path not in index_text and relative_path != "REPO_SNAPSHOT.json":
            raise AuditFailure(f"CHATGPT_INDEX.md does not mention {relative_path}")
        if relative_path not in manifest_text:
            raise AuditFailure(f"MANIFEST_files.txt does not include {relative_path}")
    if not isinstance(snapshot, dict) or snapshot.get("branch") != "main":
        raise AuditFailure("REPO_SNAPSHOT.json branch is not main")
    if snapshot.get("must_read") != ["规则书.txt", "开发记录.txt", "项目总览.md", "README_FOR_GPT.md", "CHATGPT_INDEX.md"]:
        raise AuditFailure("REPO_SNAPSHOT.json must_read is not the expected fixed path list")


def check_manifest_sha256() -> None:
    manifest_path = require_file("MANIFEST_sha256.txt")
    lines = [line for line in manifest_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    seen: set[str] = set()
    for line in lines:
        try:
            expected, relative = line.split("  ", 1)
        except ValueError as exc:
            raise AuditFailure(f"bad manifest line: {line}") from exc
        if relative in seen:
            raise AuditFailure(f"duplicate manifest entry: {relative}")
        seen.add(relative)
        path = ROOT_DIR / relative
        if not path.is_file():
            raise AuditFailure(f"manifest references missing file: {relative}")
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != expected:
            raise AuditFailure(f"sha256 mismatch for {relative}: expected {expected}, got {actual}")


def check_report_payloads() -> None:
    dummy = load_json("reports/v2/dummy_guard_audit_latest.json")
    if not isinstance(dummy, dict) or dummy.get("status") != "PASS":
        raise AuditFailure("dummy_guard_audit_latest.json status is not PASS")
    checks = dummy.get("checks", {})
    for key in [
        "target_issue_entered_history_dataframe",
        "prediction_mode_uses_target_issue_as_history",
        "formal_latest_reports_use_dummy_source",
    ]:
        if checks.get(key) is not False:
            raise AuditFailure(f"dummy audit check should be false: {key}={checks.get(key)!r}")

    layer2 = load_json("reports/v2/layer2_recall_cost_curve_latest.json")
    summaries = layer2.get("level_summaries") if isinstance(layer2, dict) else None
    if not isinstance(summaries, list):
        raise AuditFailure("layer2 report missing level_summaries")
    levels = [int(row["top_level"]) for row in summaries]
    if levels != EXPECTED_TOP_LEVELS:
        raise AuditFailure(f"unexpected layer2 top levels: {levels}")
    for key in [
        "exact_true_front4_protected_count",
        "truth_front4_present_in_surviving_front5_count",
        "surviving_front4_count",
        "avg_surviving_front5_count",
        "avg_surviving_ticket_count",
        "miss_issue_ids",
        "best_possible_hit_pattern",
    ]:
        if key not in summaries[0]:
            raise AuditFailure(f"layer2 summary missing key: {key}")

    blocker = load_json("reports/v2/blocker_ablation_soft_rerank_latest.json")
    modes = {row.get("mode"): row for row in blocker.get("summaries", [])}
    for mode in ["no_blocker", "latest_iterative_hard_blocker", "soft_penalty_reranker"]:
        if mode not in modes:
            raise AuditFailure(f"blocker ablation missing mode: {mode}")
    soft = modes["soft_penalty_reranker"]
    if int(soft.get("all_killed_count", -1)) != 0:
        raise AuditFailure("soft_penalty_reranker has all_killed_count != 0")
    contract = blocker.get("soft_penalty_reranker_contract", {})
    if contract.get("only_decreases_scores") is not True or contract.get("hard_kill_allowed") is not False:
        raise AuditFailure("soft_penalty_reranker contract failed")


def check_formal_latest_sources() -> None:
    for relative in [
        "reports/v1/right_tail_mainline_v1/right_tail_mainline_v1_backtest_latest.json",
        "reports/v1/right_tail_mainline_v1/right_tail_mainline_v1_predict_latest.json",
    ]:
        payload = load_json(relative)
        source_file = str(payload.get("source_file", ""))
        if "dummy_for_prediction" in source_file or "26042_dummy" in source_file:
            raise AuditFailure(f"formal latest report uses dummy source: {relative}")
        if relative.endswith("predict_latest.json"):
            source_latest = str(payload.get("source_latest_issue", ""))
            prediction_issue = str(payload.get("prediction_issue_id", ""))
            if source_latest == prediction_issue:
                raise AuditFailure("prediction latest uses target issue as source history")


def main() -> int:
    files = run_git_ls_files()
    checks = [
        ("required files", lambda: check_required_files()),
        ("forbidden paths", lambda: check_forbidden_paths(files)),
        ("dummy isolation", lambda: check_dummy_isolation(files)),
        ("secret patterns", lambda: check_secret_patterns(files)),
        ("reproduction map", check_reproduction_map),
        ("ChatGPT context files", check_chatgpt_context_files),
        ("manifest sha256", check_manifest_sha256),
        ("report payloads", check_report_payloads),
        ("formal latest sources", check_formal_latest_sources),
    ]
    for label, check in checks:
        check()
        print(f"PASS {label}")
    print(f"PASS lightweight CI audit: {len(files)} tracked files checked")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except AuditFailure as exc:
        print(f"FAIL {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
