# GitHub Sync Policy

This repository is the GitHub mirror for GPT Pro project review.

## Default Sync Rule

After future project work, sync the full safe project snapshot to GitHub so GPT Pro can inspect current source, configs, data references, reports, tests, logs, plugin material, and audit outputs.

## Always Include

- `scripts/`, `src/`, `config/`, `tests/`
- project rules and overview documents
- `judge_agent/`, `.agents/`, `plugins/`
- `data/raw/` real historical datasets
- `data/quarantine/` dummy-only prediction fixtures
- `data/reports/` report artifacts that fit GitHub review constraints
- `reports/v2/` audit reports
- `stdout_stderr/`, `logs/`, `env/`, manifests, reproduction maps, packing reports

## Never Include

- `.env`, API keys, tokens, cookies, private keys, account passwords
- `.venv`, virtualenvs, `__pycache__`, `.pyc`, `node_modules`
- browser caches, system temp files, local scratch folders
- generated binary caches such as `.pkl`, `.npz`, model weights, and large transient compute outputs
- old archive/export bundles and zip/video/pdf dumps unless explicitly needed and safety-scanned

## Dummy Policy

The prediction dummy row must stay isolated under `data/quarantine/`. Formal train/backtest/predict workflows must use real history from `data/raw/dlt_clean_20260420_26041_merged.json` unless a future README explicitly supersedes that source.

## Current Remote

- GitHub: `https://github.com/sisyphus81-jpg/911`
- Branch: `main`

## Public Audit Mirror

`scripts/sync_public_audit_mirror.py` can publish a public, reduced audit snapshot to `https://github.com/sisyphus81-jpg/911-audit-public`. The public mirror must never include raw data bodies, quarantine data bodies, logs, stdout/stderr, archives, dist output, jsonl detail rows, large files, or files that match high-confidence secret patterns. It may include source, config, tests, context files, and lightweight report `.md`/`.json`/`.csv` files.
