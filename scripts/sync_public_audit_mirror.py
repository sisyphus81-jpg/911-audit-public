from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
PUBLIC_REPOSITORY = "sisyphus81-jpg/911-audit-public"
PUBLIC_REMOTE_URL = f"https://github.com/{PUBLIC_REPOSITORY}.git"
DEFAULT_TARGET_DIR = ROOT_DIR / "dist" / "public_audit_mirror" / "911-audit-public"
DEFAULT_MAX_BYTES = 5 * 1024 * 1024

ROOT_INCLUDE_FILES = {
    "README_FOR_GPT.md",
    "CHATGPT_INDEX.md",
    "REPO_SNAPSHOT.json",
    "MANIFEST_files.txt",
    "MANIFEST_sha256.txt",
    "REPRODUCTION_MAP.csv",
    "requirements.txt",
    "规则书.txt",
    "开发记录.txt",
    "项目总览.md",
    "SYNC_POLICY.md",
}

ROOT_INCLUDE_DIRS = (
    "src/",
    "scripts/",
    "tests/",
    "config/",
)

FORBIDDEN_PREFIXES = (
    "data/raw/",
    "data/quarantine/",
    "logs/",
    "stdout_stderr/",
    "_archive/",
    "dist/",
)

FORBIDDEN_PARTS = (
    "/__pycache__/",
    "/.venv/",
    "/node_modules/",
    "/.pytest_cache/",
    "/.ruff_cache/",
    "/.mypy_cache/",
)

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
    ".zip",
    ".7z",
    ".rar",
    ".tar",
    ".gz",
}

REPORT_INCLUDE_SUFFIXES = {".md", ".json", ".csv"}
TEXT_SCAN_SUFFIXES = {
    ".bat",
    ".cfg",
    ".csv",
    ".css",
    ".html",
    ".ini",
    ".js",
    ".json",
    ".md",
    ".ps1",
    ".py",
    ".toml",
    ".txt",
    ".yaml",
    ".yml",
}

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


class SyncError(Exception):
    pass


def run_git(args: list[str], cwd: Path = ROOT_DIR, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        check=check,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )


def git_text(args: list[str], cwd: Path = ROOT_DIR) -> str:
    return run_git(args, cwd=cwd).stdout.strip()


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tracked_files() -> list[str]:
    raw = subprocess.check_output(
        ["git", "-C", str(ROOT_DIR), "-c", "core.quotePath=false", "ls-files", "-z"]
    )
    return sorted(path for path in raw.decode("utf-8", errors="replace").split("\0") if path)


def normalize_path(path: str) -> str:
    return path.replace("\\", "/")


def classify_file(relative_path: str, max_bytes: int) -> tuple[bool, str]:
    rel = normalize_path(relative_path)
    wrapped = f"/{rel}"
    path = ROOT_DIR / rel
    suffix = path.suffix.lower()

    if rel in {"AUDIT_TREE_FULL.txt", "AUDIT_TREE_PUBLIC.txt", "AUDIT_SHA256_PUBLIC.txt", "AUDIT_DATA_FINGERPRINTS.json", "PUBLIC_AUDIT_README.md"}:
        return False, "generated_in_public_mirror"
    if rel.startswith(FORBIDDEN_PREFIXES):
        return False, "excluded_forbidden_prefix"
    if any(part in wrapped for part in FORBIDDEN_PARTS):
        return False, "excluded_forbidden_path_part"
    if suffix in FORBIDDEN_SUFFIXES:
        return False, "excluded_forbidden_suffix"
    if rel.startswith("reports/") and suffix == ".jsonl":
        return False, "excluded_report_jsonl"
    if path.is_file() and path.stat().st_size > max_bytes:
        return False, f"excluded_large_file_gt_{max_bytes}"
    if rel in ROOT_INCLUDE_FILES:
        return True, "included_root_context_file"
    if rel.startswith(ROOT_INCLUDE_DIRS):
        return True, "included_source_config_or_tests"
    if rel.startswith("reports/") and suffix in REPORT_INCLUDE_SUFFIXES:
        return True, "included_light_report"
    return False, "excluded_not_in_public_allowlist"


def build_file_plan(max_bytes: int) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for relative_path in tracked_files():
        path = ROOT_DIR / relative_path
        included, reason = classify_file(relative_path, max_bytes)
        rows.append(
            {
                "path": normalize_path(relative_path),
                "bytes": path.stat().st_size if path.is_file() else None,
                "public_status": "included" if included else "excluded",
                "reason": reason,
            }
        )
    return rows


def render_full_tree(rows: list[dict[str, object]]) -> str:
    lines = ["path\tbytes\tpublic_status\treason"]
    for row in rows:
        lines.append(f"{row['path']}\t{row['bytes']}\t{row['public_status']}\t{row['reason']}")
    return "\n".join(lines) + "\n"


def data_fingerprints(private_commit: str, generated_at: str) -> str:
    rows: list[dict[str, object]] = []
    for prefix in ("data/raw/", "data/quarantine/"):
        base = ROOT_DIR / prefix
        if not base.exists():
            continue
        for path in sorted(base.rglob("*")):
            if not path.is_file():
                continue
            relative = path.relative_to(ROOT_DIR).as_posix()
            stat = path.stat()
            rows.append(
                {
                    "path": relative,
                    "bytes": stat.st_size,
                    "sha256": sha256_file(path),
                    "mtime_utc": datetime.fromtimestamp(stat.st_mtime, timezone.utc)
                    .replace(microsecond=0)
                    .isoformat(),
                    "public_mirror_status": "fingerprint_only_not_copied",
                }
            )
    payload = {
        "generated_at": generated_at,
        "private_repository": "sisyphus81-jpg/911",
        "private_commit": private_commit,
        "note": "Raw and quarantine data bodies are not copied into the public audit mirror.",
        "files": rows,
    }
    return json.dumps(payload, ensure_ascii=False, indent=2) + "\n"


def public_readme(private_commit: str, generated_at: str) -> str:
    return f"""# 911 Public Audit Mirror

This repository is a public audit mirror for `sisyphus81-jpg/911`.

It is not the complete private repository.

## What This Mirror Excludes

- No `data/raw/` data bodies.
- No `data/quarantine/` data bodies.
- No `logs/` or `stdout_stderr/`.
- No `_archive/` or `dist/`.
- No `reports/**/*.jsonl`.
- No large files over the configured public mirror threshold.
- No files that trigger the high-confidence secret scan.

## Source Snapshot

- Private repository: `sisyphus81-jpg/911`
- Private commit: `{private_commit}`
- Generated at: `{generated_at}`

## ChatGPT Read Order

1. `PUBLIC_AUDIT_README.md`
2. `CHATGPT_INDEX.md`
3. `规则书.txt`
4. `开发记录.txt`
5. `项目总览.md`
6. `README_FOR_GPT.md`
7. `REPO_SNAPSHOT.json`
8. `AUDIT_TREE_PUBLIC.txt`
9. `AUDIT_SHA256_PUBLIC.txt`
10. `AUDIT_DATA_FINGERPRINTS.json`

## Integrity Files

- `AUDIT_TREE_FULL.txt`: private tracked file list with public include/exclude status.
- `AUDIT_TREE_PUBLIC.txt`: files present in this public mirror.
- `AUDIT_SHA256_PUBLIC.txt`: SHA256 for public mirror files, excluding itself.
- `AUDIT_DATA_FINGERPRINTS.json`: raw/quarantine fingerprints only; no data bodies.
"""


def remote_accessible(remote_url: str) -> bool:
    result = run_git(["ls-remote", remote_url], check=False)
    return result.returncode == 0


def ensure_target_inside_dist(target_dir: Path) -> Path:
    resolved = target_dir.resolve()
    allowed_root = (ROOT_DIR / "dist" / "public_audit_mirror").resolve()
    if not resolved.is_relative_to(allowed_root):
        raise SyncError(f"target dir must stay under {allowed_root}: {resolved}")
    return resolved


def prepare_target(target_dir: Path, remote_url: str, no_push: bool) -> bool:
    target_dir = ensure_target_inside_dist(target_dir)
    accessible = remote_accessible(remote_url)

    if not target_dir.exists():
        if accessible:
            target_dir.parent.mkdir(parents=True, exist_ok=True)
            run_git(["clone", remote_url, str(target_dir)], cwd=ROOT_DIR)
        elif no_push:
            target_dir.mkdir(parents=True)
            run_git(["init"], cwd=target_dir)
            run_git(["remote", "add", "origin", remote_url], cwd=target_dir)
            run_git(["checkout", "-B", "main"], cwd=target_dir)
        else:
            raise SyncError(f"public remote is not accessible: {remote_url}")
    elif not (target_dir / ".git").exists():
        raise SyncError(f"target exists but is not a git repository: {target_dir}")

    if target_dir.exists() and (target_dir / ".git").exists():
        remote = run_git(["remote", "get-url", "origin"], cwd=target_dir, check=False)
        if remote.returncode != 0:
            run_git(["remote", "add", "origin", remote_url], cwd=target_dir)
        elif remote.stdout.strip() != remote_url:
            run_git(["remote", "set-url", "origin", remote_url], cwd=target_dir)

        if accessible:
            run_git(["fetch", "origin"], cwd=target_dir)
            origin_main = run_git(["rev-parse", "--verify", "origin/main"], cwd=target_dir, check=False)
            if origin_main.returncode == 0:
                run_git(["checkout", "-B", "main", "origin/main"], cwd=target_dir)
            else:
                run_git(["checkout", "-B", "main"], cwd=target_dir)
        else:
            run_git(["checkout", "-B", "main"], cwd=target_dir)

    return accessible


def clean_target_worktree(target_dir: Path) -> None:
    target_dir = ensure_target_inside_dist(target_dir)
    for child in target_dir.iterdir():
        if child.name == ".git":
            continue
        if child.is_dir():
            shutil.rmtree(child)
        else:
            child.unlink()


def copy_included_files(target_dir: Path, rows: list[dict[str, object]]) -> None:
    for row in rows:
        if row["public_status"] != "included":
            continue
        relative = str(row["path"])
        source = ROOT_DIR / relative
        destination = target_dir / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)


def list_public_files(target_dir: Path) -> list[Path]:
    return sorted(path for path in target_dir.rglob("*") if path.is_file() and ".git" not in path.parts)


def relative_public(path: Path, target_dir: Path) -> str:
    return path.relative_to(target_dir).as_posix()


def render_public_tree(target_dir: Path) -> str:
    lines = ["path\tbytes"]
    for path in list_public_files(target_dir):
        lines.append(f"{relative_public(path, target_dir)}\t{path.stat().st_size}")
    return "\n".join(lines) + "\n"


def render_public_sha256(target_dir: Path) -> str:
    rows: list[str] = []
    for path in list_public_files(target_dir):
        relative = relative_public(path, target_dir)
        if relative == "AUDIT_SHA256_PUBLIC.txt":
            continue
        rows.append(f"{sha256_file(path)}  {relative}")
    return "\n".join(rows) + "\n"


def write_generated_files(target_dir: Path, rows: list[dict[str, object]], private_commit: str) -> None:
    generated_at = utc_now()
    (target_dir / "AUDIT_TREE_FULL.txt").write_text(render_full_tree(rows), encoding="utf-8", newline="\n")
    (target_dir / "AUDIT_DATA_FINGERPRINTS.json").write_text(
        data_fingerprints(private_commit, generated_at),
        encoding="utf-8",
        newline="\n",
    )
    (target_dir / "PUBLIC_AUDIT_README.md").write_text(
        public_readme(private_commit, generated_at),
        encoding="utf-8",
        newline="\n",
    )
    (target_dir / "AUDIT_TREE_PUBLIC.txt").write_text("", encoding="utf-8", newline="\n")
    (target_dir / "AUDIT_SHA256_PUBLIC.txt").write_text("", encoding="utf-8", newline="\n")

    last_tree = ""
    last_sha = ""
    for _ in range(5):
        tree = render_public_tree(target_dir)
        (target_dir / "AUDIT_TREE_PUBLIC.txt").write_text(tree, encoding="utf-8", newline="\n")
        sha = render_public_sha256(target_dir)
        (target_dir / "AUDIT_SHA256_PUBLIC.txt").write_text(sha, encoding="utf-8", newline="\n")
        if tree == last_tree and sha == last_sha:
            break
        last_tree = tree
        last_sha = sha


def scan_public_for_secrets(target_dir: Path) -> list[str]:
    hits: list[str] = []
    for path in list_public_files(target_dir):
        if path.suffix.lower() not in TEXT_SCAN_SUFFIXES:
            continue
        with path.open("r", encoding="utf-8", errors="replace") as handle:
            for line_number, line in enumerate(handle, start=1):
                for name, pattern in SECRET_PATTERNS:
                    if pattern.search(line):
                        hits.append(f"{relative_public(path, target_dir)}:{line_number}:{name}")
                        break
    return hits


def ensure_git_identity(target_dir: Path) -> None:
    if run_git(["config", "user.email"], cwd=target_dir, check=False).returncode != 0:
        run_git(["config", "user.email", "audit-bot@example.invalid"], cwd=target_dir)
    if run_git(["config", "user.name"], cwd=target_dir, check=False).returncode != 0:
        run_git(["config", "user.name", "audit-bot"], cwd=target_dir)


def commit_and_optionally_push(target_dir: Path, remote_url: str, no_push: bool, remote_was_accessible: bool, private_commit: str) -> str:
    ensure_git_identity(target_dir)
    run_git(["add", "-A"], cwd=target_dir)
    has_head = run_git(["rev-parse", "--verify", "HEAD"], cwd=target_dir, check=False).returncode == 0
    has_changes = run_git(["diff", "--cached", "--quiet"], cwd=target_dir, check=False).returncode != 0
    if has_changes:
        run_git(["commit", "-m", f"Sync public audit mirror from {private_commit[:12]}"], cwd=target_dir)
    elif not has_head:
        raise SyncError("public mirror has no files to commit")

    public_commit = git_text(["rev-parse", "HEAD"], cwd=target_dir)
    if no_push:
        return public_commit
    if not remote_was_accessible and not remote_accessible(remote_url):
        raise SyncError(f"public remote is not accessible: {remote_url}")
    run_git(["push", "-u", "origin", "main"], cwd=target_dir)
    return public_commit


def print_summary(rows: list[dict[str, object]], max_bytes: int) -> None:
    included = [row for row in rows if row["public_status"] == "included"]
    excluded = [row for row in rows if row["public_status"] == "excluded"]
    large = [row for row in excluded if str(row["reason"]).startswith("excluded_large_file")]
    print(f"source_files={len(rows)}")
    print(f"public_included_files={len(included)}")
    print(f"public_excluded_files={len(excluded)}")
    print(f"max_file_bytes={max_bytes}")
    if large:
        print("large_skips:")
        for row in large[:50]:
            print(f"- {row['path']} ({row['bytes']} bytes)")


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sync a public audit mirror without private data bodies.")
    parser.add_argument("--target-dir", default=str(DEFAULT_TARGET_DIR))
    parser.add_argument("--remote-url", default=PUBLIC_REMOTE_URL)
    parser.add_argument("--max-bytes", type=int, default=DEFAULT_MAX_BYTES)
    parser.add_argument("--dry-run", action="store_true", help="Only calculate include/exclude plan.")
    parser.add_argument("--no-push", action="store_true", help="Build and commit local mirror without pushing.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv or sys.argv[1:])
    target_dir = Path(args.target_dir)
    private_commit = git_text(["rev-parse", "HEAD"])
    rows = build_file_plan(args.max_bytes)
    print_summary(rows, args.max_bytes)

    if args.dry_run:
        print("dry_run=true")
        return 0

    remote_ok = prepare_target(target_dir, args.remote_url, bool(args.no_push))
    target_dir = ensure_target_inside_dist(target_dir)
    clean_target_worktree(target_dir)
    copy_included_files(target_dir, rows)
    write_generated_files(target_dir, rows, private_commit)

    secret_hits = scan_public_for_secrets(target_dir)
    if secret_hits:
        print("secret_scan_failed:", file=sys.stderr)
        for hit in secret_hits:
            print(f"- {hit}", file=sys.stderr)
        raise SyncError("public mirror contains high-confidence secret patterns")

    public_commit = commit_and_optionally_push(
        target_dir=target_dir,
        remote_url=args.remote_url,
        no_push=bool(args.no_push),
        remote_was_accessible=remote_ok,
        private_commit=private_commit,
    )

    print("public_audit_mirror_ready=true")
    print(f"public_repository=https://github.com/{PUBLIC_REPOSITORY}")
    print(f"public_commit={public_commit}")
    print(f"local_target={target_dir.as_posix()}")
    if args.no_push:
        print("push_skipped=true")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except SyncError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
