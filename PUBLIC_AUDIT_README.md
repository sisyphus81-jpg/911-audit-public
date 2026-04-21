# 911 Public Audit Mirror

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
- Private commit: `0fe92bf91cc17e0e43c419f881ae2c6afc5d27a2`
- Generated at: `2026-04-21T11:11:14+00:00`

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
