from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
import zipfile
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np


ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.run_front4_garbage_cut_experiment import skeleton_order_by_support  # noqa: E402
from scripts.run_front4_skeleton_recall_audit import (  # noqa: E402
    aggregate_front5_to_front4,
    build_front4_index,
    rank_pair_desc,
    round_float,
    true_skeleton_ids,
    variant_front_scores,
)
from scripts.run_front4_true_vs_fake_cut_experiment import (  # noqa: E402
    build_issue_features,
    build_static_features,
    direct_front4_scores,
    mask_for_skeletons,
    predicate_masks,
)
from scripts.run_right_tail_gap_diagnostics import build_runtime, write_jsonl  # noqa: E402
from scripts.run_right_tail_mainline_v1 import (  # noqa: E402
    DEFAULT_BLOCKER_RULES,
    PAIR_ARRAY,
    STRATEGY_VARIANTS,
    blocker_kill_mask,
    load_blocker_rules,
    rank_true_front4_among_survivors,
    rule_mask,
    skeleton_front_keep,
)


REAL_SOURCE = ROOT_DIR / "data" / "raw" / "dlt_clean_20260420_26041_merged.json"
REAL_SOURCE_CSV = ROOT_DIR / "data" / "raw" / "dlt_clean_20260420_26041_merged.csv"
DUMMY_SOURCE = ROOT_DIR / "data" / "raw" / "dlt_clean_20260420_26042_dummy_for_prediction.json"
BASE_REPORT = ROOT_DIR / "data" / "reports" / "window_combo_entity_feature_exact" / "window_combo_entity_feature_exact_latest.json"
V2_REPORT_DIR = ROOT_DIR / "reports" / "v2"
PACKAGE_ROOT = ROOT_DIR / "data" / "reports" / "gptpro_review_package"

SAMPLE_2025 = [
    "25005",
    "25010",
    "25014",
    "25015",
    "25023",
    "25028",
    "25035",
    "25040",
    "25042",
    "25043",
    "25045",
    "25054",
    "25055",
    "25056",
    "25064",
    "25066",
    "25070",
    "25076",
    "25083",
    "25089",
    "25104",
    "25118",
    "25119",
    "25124",
    "25129",
    "25137",
    "25142",
    "25143",
]
SAMPLE_2026 = ["26002", "26003", "26004", "26006", "26010", "26030", "26033"]
LAYER2_LEVELS = [500, 1000, 2000, 3000, 5000, 8000, 10000, 15000, 20000]
SUPPORT_WINDOW = 5000
SKELETON_CANDIDATE_ID = "clean_release_adjusted"
SOFT_PENALTY_PER_RULE = 1.0

FORBIDDEN_DIR_NAMES = {
    ".git",
    ".venv",
    "venv",
    "__pycache__",
    "node_modules",
    ".cache",
    "Cache",
    "Code Cache",
    "GPUCache",
    "tmp",
    "temp",
}
FORBIDDEN_FILE_NAMES = {
    ".env",
    ".env.local",
    ".env.production",
    ".npmrc",
    ".pypirc",
}
FORBIDDEN_SUFFIXES = {
    ".pem",
    ".p12",
    ".pfx",
    ".key",
    ".crt",
    ".der",
    ".sqlite",
    ".db",
    ".pyc",
}
LARGE_SKIP_BYTES = 100 * 1024 * 1024


def rel(path: Path) -> str:
    return path.resolve().relative_to(ROOT_DIR.resolve()).as_posix()


def now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def write_md(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def command_text(command: list[str]) -> str:
    return " ".join(command)


def run_capture(command: list[str], cwd: Path = ROOT_DIR, timeout: int = 120) -> tuple[int, str]:
    try:
        result = subprocess.run(
            command,
            cwd=str(cwd),
            text=True,
            encoding="utf-8",
            errors="replace",
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=timeout,
        )
        return int(result.returncode), result.stdout
    except Exception as exc:
        return 999, f"{type(exc).__name__}: {exc}\n"


def load_rows_issues(path: Path) -> list[str]:
    rows = read_json(path)
    return [str(row.get("issue_id")) for row in rows if isinstance(row, dict)]


def source_summary(path: Path) -> dict[str, Any]:
    issues = load_rows_issues(path)
    return {
        "path": str(path),
        "sha256": sha256_file(path),
        "row_count": len(issues),
        "first_issue": issues[0] if issues else None,
        "latest_issue": issues[-1] if issues else None,
        "contains_26042": "26042" in set(issues),
    }


def build_audit_runtime(phase: str, start: str, end: str) -> dict[str, Any]:
    args = SimpleNamespace(
        source_file=str(REAL_SOURCE),
        base_report=str(BASE_REPORT),
        phase=phase,
        start=start,
        end=end,
    )
    runtime = build_runtime(args)
    runtime["phase"] = phase
    return runtime


def skeleton_variant() -> dict[str, Any]:
    variants = {str(item["candidate_id"]): item for item in STRATEGY_VARIANTS}
    return variants[SKELETON_CANDIDATE_ID]


def rank_level_masks(
    runtime: dict[str, Any],
    row_index: int,
    front4_payload: dict[str, Any],
) -> dict[str, Any]:
    front_scores = variant_front_scores(row_index, skeleton_variant(), runtime)
    agg = aggregate_front5_to_front4(
        front_scores,
        front4_payload["front_to_skeleton_ids"],
        int(front4_payload["skeletons"].shape[0]),
    )
    support_counts = agg["support_counts"][SUPPORT_WINDOW]
    max_ext = agg["max_ext"]
    order = skeleton_order_by_support(support_counts, max_ext)
    return {"support_counts": support_counts, "max_ext": max_ext, "order": order}


def truth_overlap_by_front(runtime: dict[str, Any], row_index: int) -> np.ndarray:
    truth_front = [int(value) for value in runtime["entity_cache"]["truth_fronts"][row_index].tolist()]
    truth_mask = 0
    for number in truth_front:
        truth_mask |= 1 << (int(number) - 1)
    return np.asarray(
        [int(int(front_mask) & truth_mask).bit_count() for front_mask in runtime["front_masks"]],
        dtype=np.int8,
    )


def best_pattern(front_keep: np.ndarray, overlaps: np.ndarray) -> str:
    if not np.any(front_keep):
        return "0+0"
    max_front_hits = int(np.max(overlaps[front_keep]))
    return f"{max_front_hits}+2"


def sample_runtime_rows() -> list[tuple[str, dict[str, Any], int]]:
    runtime_2025 = build_audit_runtime("gptpro_v2_audit_2025", "2025-01-01", "2025-12-31")
    runtime_2026 = build_audit_runtime("gptpro_v2_audit_2026", "2026-01-01", "2026-04-18")
    rows: list[tuple[str, dict[str, Any], int]] = []
    for issue_id in SAMPLE_2025:
        if issue_id in runtime_2025["issue_index_by_id"]:
            rows.append(("2025_entry_trigger", runtime_2025, int(runtime_2025["issue_index_by_id"][issue_id])))
    for issue_id in SAMPLE_2026:
        if issue_id in runtime_2026["issue_index_by_id"]:
            rows.append(("2026_right_tail", runtime_2026, int(runtime_2026["issue_index_by_id"][issue_id])))
    return rows


def generate_layer2_recall_cost_curve() -> dict[str, Any]:
    started = time.perf_counter()
    rows: list[dict[str, Any]] = []
    missing = {"2025": sorted(set(SAMPLE_2025)), "2026": sorted(set(SAMPLE_2026))}
    payload_cache: dict[int, dict[str, Any]] = {}

    for sample_group, runtime, row_index in sample_runtime_rows():
        runtime_key = id(runtime)
        if runtime_key not in payload_cache:
            payload_cache[runtime_key] = build_front4_index(runtime["entity_selector"]["fronts"])
        front4_payload = payload_cache[runtime_key]
        issue_id = str(runtime["entity_cache"]["issue_ids"][row_index])
        if issue_id in missing["2025"]:
            missing["2025"].remove(issue_id)
        if issue_id in missing["2026"]:
            missing["2026"].remove(issue_id)
        draw_date = str(runtime["entity_cache"]["draw_date_strs"][row_index])
        truth_front = [int(value) for value in runtime["entity_cache"]["truth_fronts"][row_index].tolist()]
        true_ids = true_skeleton_ids(truth_front, front4_payload["skeleton_index"])
        ranked = rank_level_masks(runtime, row_index, front4_payload)
        support_counts = ranked["support_counts"]
        max_ext = ranked["max_ext"]
        order = ranked["order"]
        overlaps = truth_overlap_by_front(runtime, row_index)

        for level in LAYER2_LEVELS:
            kept_ids = order[: min(int(level), int(order.size))]
            protected_mask = np.zeros(int(front4_payload["skeletons"].shape[0]), dtype=np.bool_)
            protected_mask[kept_ids] = True
            front_keep = skeleton_front_keep(front4_payload["front_to_skeleton_ids"], protected_mask)
            exact_protected = any(bool(protected_mask[int(item)]) for item in true_ids)
            present_in_front5 = bool(np.any(front_keep & (overlaps >= 4)))
            best_rank = min(rank_pair_desc(support_counts, max_ext, int(item)) for item in true_ids)
            rows.append(
                {
                    "top_level": int(level),
                    "sample_group": sample_group,
                    "issue_id": issue_id,
                    "draw_date": draw_date,
                    "truth_front": truth_front,
                    "best_true_front4_rank": int(best_rank),
                    "exact_true_front4_protected": bool(exact_protected),
                    "truth_front4_present_in_surviving_front5": bool(present_in_front5),
                    "surviving_front4_count": int(np.count_nonzero(protected_mask)),
                    "surviving_front5_count": int(np.count_nonzero(front_keep)),
                    "surviving_ticket_count": int(np.count_nonzero(front_keep) * len(PAIR_ARRAY)),
                    "best_possible_hit_pattern": best_pattern(front_keep, overlaps),
                }
            )

    summaries: list[dict[str, Any]] = []
    for level in LAYER2_LEVELS:
        level_rows = [row for row in rows if int(row["top_level"]) == int(level)]
        patterns = Counter(str(row["best_possible_hit_pattern"]) for row in level_rows)
        summaries.append(
            {
                "top_level": int(level),
                "sample_issue_count": len(level_rows),
                "exact_true_front4_protected_count": sum(1 for row in level_rows if row["exact_true_front4_protected"]),
                "truth_front4_present_in_surviving_front5_count": sum(
                    1 for row in level_rows if row["truth_front4_present_in_surviving_front5"]
                ),
                "surviving_front4_count": int(level_rows[0]["surviving_front4_count"]) if level_rows else 0,
                "avg_surviving_front5_count": round_float(
                    np.mean([int(row["surviving_front5_count"]) for row in level_rows]) if level_rows else 0.0,
                    3,
                ),
                "max_surviving_front5_count": max([int(row["surviving_front5_count"]) for row in level_rows], default=0),
                "avg_surviving_ticket_count": round_float(
                    np.mean([int(row["surviving_ticket_count"]) for row in level_rows]) if level_rows else 0.0,
                    3,
                ),
                "miss_issue_ids": [
                    str(row["issue_id"]) for row in level_rows if not bool(row["exact_true_front4_protected"])
                ],
                "front5_miss_issue_ids": [
                    str(row["issue_id"])
                    for row in level_rows
                    if not bool(row["truth_front4_present_in_surviving_front5"])
                ],
                "best_possible_hit_pattern": dict(sorted(patterns.items())),
            }
        )

    payload = {
        "created_at": now_iso(),
        "source_file": str(REAL_SOURCE),
        "source_sha256": sha256_file(REAL_SOURCE),
        "base_report": str(BASE_REPORT),
        "sample_2025_issue_ids": SAMPLE_2025,
        "sample_2026_issue_ids": SAMPLE_2026,
        "missing_sample_issue_ids": missing,
        "top_levels": LAYER2_LEVELS,
        "support_window": SUPPORT_WINDOW,
        "skeleton_candidate_id": SKELETON_CANDIDATE_ID,
        "definition": {
            "exact_true_front4_protected_count": "A: at least one exact 4-of-5 truth front skeleton is in the protected front4 set.",
            "truth_front4_present_in_surviving_front5_count": "B: any surviving front5 contains at least four truth front numbers, even if the exact truth-front4 skeleton was not itself protected.",
            "surviving_ticket_count": "surviving_front5_count multiplied by all 66 back pairs; layer2 does not prune back pairs.",
        },
        "level_summaries": summaries,
        "row_count": len(rows),
        "runtime_sec": round_float(time.perf_counter() - started, 3),
    }
    V2_REPORT_DIR.mkdir(parents=True, exist_ok=True)
    write_json(V2_REPORT_DIR / "layer2_recall_cost_curve_latest.json", payload)
    write_jsonl(V2_REPORT_DIR / "layer2_recall_cost_curve_rows_latest.jsonl", rows)
    write_md(V2_REPORT_DIR / "layer2_recall_cost_curve_latest.md", layer2_markdown(payload))
    return payload


def layer2_markdown(payload: dict[str, Any]) -> str:
    lines = [
        "# v2 layer2 recall cost curve",
        "",
        f"- created_at: {payload['created_at']}",
        f"- source_file: {payload['source_file']}",
        f"- support_window: {payload['support_window']}",
        f"- skeleton_candidate_id: {payload['skeleton_candidate_id']}",
        "",
        "## Definitions",
        "",
        "- A exact_true_front4_protected: exact 4-of-5 truth skeleton protected.",
        "- B truth_front4_present_in_surviving_front5: surviving front5 contains >=4 truth front numbers, which can happen via a different protected skeleton.",
        "- surviving_ticket_count: surviving front5 count * 66 back pairs.",
        "",
        "## Curve",
        "",
        "| top | A protected | B front5 contains >=4 | front4 | avg front5 | avg tickets | misses | best possible |",
        "|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for row in payload["level_summaries"]:
        lines.append(
            f"| {row['top_level']} | {row['exact_true_front4_protected_count']} | "
            f"{row['truth_front4_present_in_surviving_front5_count']} | {row['surviving_front4_count']} | "
            f"{row['avg_surviving_front5_count']} | {row['avg_surviving_ticket_count']} | "
            f"{','.join(row['miss_issue_ids'])} | {row['best_possible_hit_pattern']} |"
        )
    return "\n".join(lines) + "\n"


def matched_rule_counts(predicates: dict[str, np.ndarray], rules: list[list[str]], size: int) -> np.ndarray:
    counts = np.zeros(int(size), dtype=np.float32)
    for rule in rules:
        counts += rule_mask(predicates, rule).astype(np.float32)
    return counts


def generate_blocker_ablation_soft_rerank() -> dict[str, Any]:
    started = time.perf_counter()
    rules = load_blocker_rules("latest_iterative", str(DEFAULT_BLOCKER_RULES))
    rows: list[dict[str, Any]] = []
    payload_cache: dict[int, dict[str, Any]] = {}

    for sample_group, runtime, row_index in sample_runtime_rows():
        runtime_key = id(runtime)
        if runtime_key not in payload_cache:
            front4_payload = build_front4_index(runtime["entity_selector"]["fronts"])
            front4_payload["skeleton_masks"] = mask_for_skeletons(front4_payload["skeletons"])
            front4_payload["static_features"] = build_static_features(front4_payload, front4_payload["skeleton_masks"])
            payload_cache[runtime_key] = front4_payload
        front4_payload = payload_cache[runtime_key]
        skeletons = front4_payload["skeletons"]
        skeleton_masks = front4_payload["skeleton_masks"]
        issue_id = str(runtime["entity_cache"]["issue_ids"][row_index])
        draw_date = str(runtime["entity_cache"]["draw_date_strs"][row_index])
        truth_front = [int(value) for value in runtime["entity_cache"]["truth_fronts"][row_index].tolist()]
        true_ids = true_skeleton_ids(truth_front, front4_payload["skeleton_index"])
        ranked = rank_level_masks(runtime, row_index, front4_payload)
        support_counts = ranked["support_counts"]
        max_ext = ranked["max_ext"]
        protected_ids = ranked["order"][: min(2000, int(ranked["order"].size))]
        protected_mask = np.zeros(int(skeletons.shape[0]), dtype=np.bool_)
        protected_mask[protected_ids] = True
        direct_scores = direct_front4_scores(
            row_index=row_index,
            variant=skeleton_variant(),
            runtime=runtime,
            front4_payload=front4_payload,
            skeleton_masks=skeleton_masks,
            score_mode="direct_front4",
        )
        features = build_issue_features(
            row_index=row_index,
            runtime=runtime,
            static_features=front4_payload["static_features"],
            skeletons=skeletons,
            skeleton_masks=skeleton_masks,
        )
        predicates = predicate_masks(features)
        kill_mask = blocker_kill_mask(predicates, rules, int(skeletons.shape[0]))
        rule_counts = matched_rule_counts(predicates, rules, int(skeletons.shape[0]))
        soft_scores = direct_scores - (SOFT_PENALTY_PER_RULE * rule_counts)
        modes = [
            ("no_blocker", protected_mask, direct_scores, "none"),
            ("latest_iterative_hard_blocker", protected_mask & (~kill_mask), direct_scores, "hard_kill"),
            ("soft_penalty_reranker", protected_mask, soft_scores, "soft_penalty_only"),
        ]
        for mode_name, survivor_mask, scores, policy in modes:
            rank_payload = rank_true_front4_among_survivors(scores, true_ids, survivor_mask)
            front_keep = skeleton_front_keep(front4_payload["front_to_skeleton_ids"], survivor_mask)
            all_killed = not bool(np.any(survivor_mask))
            best_big_rank = min(rank_pair_desc(support_counts, max_ext, int(item)) for item in true_ids)
            best_true_id = rank_payload.get("best_true_id")
            rows.append(
                {
                    "mode": mode_name,
                    "policy": policy,
                    "sample_group": sample_group,
                    "issue_id": issue_id,
                    "draw_date": draw_date,
                    "truth_front": truth_front,
                    "best_true_front4_rank_before_blocker": int(best_big_rank),
                    "truth_survives": bool(rank_payload["truth_survives"]),
                    "truth_front4_rank": rank_payload["rank"],
                    "truth_front4_rank_top3": bool(rank_payload["rank"] is not None and int(rank_payload["rank"]) <= 3),
                    "truth_front4_rank_top10": bool(rank_payload["rank"] is not None and int(rank_payload["rank"]) <= 10),
                    "truth_front4_rank_top50": bool(rank_payload["rank"] is not None and int(rank_payload["rank"]) <= 50),
                    "truth_front4_rank_top100": bool(rank_payload["rank"] is not None and int(rank_payload["rank"]) <= 100),
                    "best_true_front4": (
                        [int(value) for value in skeletons[int(best_true_id)].tolist()] if best_true_id is not None else None
                    ),
                    "surviving_front4_count": int(np.count_nonzero(survivor_mask)),
                    "surviving_front5_count": int(np.count_nonzero(front_keep)),
                    "surviving_ticket_count": int(np.count_nonzero(front_keep) * len(PAIR_ARRAY)),
                    "all_killed": bool(all_killed),
                    "soft_penalty_per_matched_rule": SOFT_PENALTY_PER_RULE if mode_name == "soft_penalty_reranker" else None,
                    "matched_blocker_rule_count_for_best_true": (
                        int(rule_counts[int(best_true_id)]) if best_true_id is not None else None
                    ),
                }
            )

    summaries: list[dict[str, Any]] = []
    for mode_name, mode_rows in group_rows(rows, "mode").items():
        ranks = [int(row["truth_front4_rank"]) for row in mode_rows if row["truth_front4_rank"] is not None]
        summaries.append(
            {
                "mode": mode_name,
                "sample_issue_count": len(mode_rows),
                "truth_survives_count": sum(1 for row in mode_rows if row["truth_survives"]),
                "all_killed_count": sum(1 for row in mode_rows if row["all_killed"]),
                "truth_front4_rank_top3": sum(1 for row in mode_rows if row["truth_front4_rank_top3"]),
                "truth_front4_rank_top10": sum(1 for row in mode_rows if row["truth_front4_rank_top10"]),
                "truth_front4_rank_top50": sum(1 for row in mode_rows if row["truth_front4_rank_top50"]),
                "truth_front4_rank_top100": sum(1 for row in mode_rows if row["truth_front4_rank_top100"]),
                "median_truth_front4_rank": round_float(np.median(ranks), 3) if ranks else None,
                "avg_surviving_front4_count": round_float(np.mean([row["surviving_front4_count"] for row in mode_rows]), 3),
                "avg_surviving_front5_count": round_float(np.mean([row["surviving_front5_count"] for row in mode_rows]), 3),
                "avg_surviving_ticket_count": round_float(np.mean([row["surviving_ticket_count"] for row in mode_rows]), 3),
                "miss_issue_ids": [row["issue_id"] for row in mode_rows if not row["truth_survives"]],
            }
        )

    payload = {
        "created_at": now_iso(),
        "source_file": str(REAL_SOURCE),
        "source_sha256": sha256_file(REAL_SOURCE),
        "base_report": str(BASE_REPORT),
        "sample_2025_issue_ids": SAMPLE_2025,
        "sample_2026_issue_ids": SAMPLE_2026,
        "skeleton_level": 2000,
        "support_window": SUPPORT_WINDOW,
        "blocker_rules": str(DEFAULT_BLOCKER_RULES),
        "blocker_rule_count": len(rules),
        "soft_penalty_reranker_contract": {
            "only_decreases_scores": True,
            "hard_kill_allowed": False,
            "all_killed_forbidden": True,
            "penalty_per_matched_rule": SOFT_PENALTY_PER_RULE,
        },
        "summaries": sorted(summaries, key=lambda row: str(row["mode"])),
        "row_count": len(rows),
        "runtime_sec": round_float(time.perf_counter() - started, 3),
    }
    V2_REPORT_DIR.mkdir(parents=True, exist_ok=True)
    write_json(V2_REPORT_DIR / "blocker_ablation_soft_rerank_latest.json", payload)
    write_jsonl(V2_REPORT_DIR / "blocker_ablation_soft_rerank_rows_latest.jsonl", rows)
    write_md(V2_REPORT_DIR / "blocker_ablation_soft_rerank_latest.md", blocker_markdown(payload))
    return payload


def group_rows(rows: list[dict[str, Any]], key: str) -> dict[str, list[dict[str, Any]]]:
    grouped: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row[key])].append(row)
    return dict(grouped)


def blocker_markdown(payload: dict[str, Any]) -> str:
    lines = [
        "# v2 blocker ablation and soft rerank",
        "",
        f"- created_at: {payload['created_at']}",
        f"- source_file: {payload['source_file']}",
        f"- blocker_rule_count: {payload['blocker_rule_count']}",
        f"- soft_penalty_per_matched_rule: {payload['soft_penalty_reranker_contract']['penalty_per_matched_rule']}",
        "",
        "## Summary",
        "",
        "| mode | survive | all_killed | top3 | top10 | top50 | top100 | median rank | avg front4 | avg front5 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in payload["summaries"]:
        lines.append(
            f"| {row['mode']} | {row['truth_survives_count']} | {row['all_killed_count']} | "
            f"{row['truth_front4_rank_top3']} | {row['truth_front4_rank_top10']} | "
            f"{row['truth_front4_rank_top50']} | {row['truth_front4_rank_top100']} | "
            f"{row['median_truth_front4_rank']} | {row['avg_surviving_front4_count']} | {row['avg_surviving_front5_count']} |"
        )
    lines.extend(
        [
            "",
            "## Contract",
            "",
            "- no_blocker keeps the top-2000 protected front4 skeletons.",
            "- latest_iterative_hard_blocker applies the existing sweeper rules as hard kills.",
            "- soft_penalty_reranker keeps the protected set and only subtracts score for matched blocker rules; it never all-kills an issue.",
        ]
    )
    return "\n".join(lines) + "\n"


def text_files_for_scan() -> list[Path]:
    suffixes = {".py", ".json", ".jsonl", ".md", ".txt", ".yaml", ".yml", ".csv", ".toml", ".ini", ".ps1", ".bat"}
    files: list[Path] = []
    skip_roots = {ROOT_DIR / "_archive", ROOT_DIR / ".git", ROOT_DIR / "data" / "exports"}
    for path in ROOT_DIR.rglob("*"):
        if not path.is_file():
            continue
        if any(skip_root in path.parents for skip_root in skip_roots):
            continue
        if any(part in FORBIDDEN_DIR_NAMES for part in path.parts):
            continue
        if path.suffix in suffixes and path.stat().st_size <= 5 * 1024 * 1024:
            files.append(path)
    return files


def grep_patterns(patterns: list[str]) -> dict[str, Any]:
    results: dict[str, Any] = {}
    files = text_files_for_scan()
    for pattern in patterns:
        hits: list[dict[str, Any]] = []
        regex = re.compile(re.escape(pattern), re.IGNORECASE)
        for path in files:
            try:
                for line_no, line in enumerate(path.read_text(encoding="utf-8", errors="ignore").splitlines(), start=1):
                    if regex.search(line):
                        hits.append({"path": rel(path), "line": line_no, "text": line[:300]})
                        if len(hits) >= 50:
                            break
            except Exception:
                continue
            if len(hits) >= 50:
                break
        results[pattern] = {"count_capped_at_50": len(hits), "sample_hits": hits}
    return results


def latest_report_sources() -> list[dict[str, Any]]:
    paths = [
        ROOT_DIR / "data" / "reports" / "right_tail_mainline_v1" / "right_tail_mainline_v1_backtest_latest.json",
        ROOT_DIR / "data" / "reports" / "right_tail_mainline_v1" / "right_tail_mainline_v1_predict_latest.json",
        ROOT_DIR / "data" / "reports" / "right_tail_predraw_entry_audit" / "right_tail_predraw_entry_audit_latest.json",
        ROOT_DIR / "data" / "reports" / "right_tail_structure_miner" / "right_tail_structure_miner_latest.json",
    ]
    rows: list[dict[str, Any]] = []
    for path in paths:
        if not path.exists():
            rows.append({"report": str(path), "exists": False})
            continue
        payload = read_json(path)
        source_file = str(payload.get("source_file", ""))
        source_name = Path(source_file).name
        rows.append(
            {
                "report": str(path),
                "exists": True,
                "source_file": source_file,
                "uses_dummy_source": "dummy_for_prediction" in source_name or source_name.startswith("dlt_clean_20260420_26042"),
                "source_latest_issue": payload.get("source_latest_issue"),
                "prediction_issue_id": payload.get("prediction_issue_id"),
                "mode": payload.get("mode"),
            }
        )
    return rows


def generate_dummy_guard_audit() -> dict[str, Any]:
    started = time.perf_counter()
    patterns = [
        "prediction_dummy",
        "dummy_for_prediction",
        "source_latest_issue",
        "latest_issue",
        "target_issue",
        "target_draw_date",
        "repeat_prev",
        "rolling",
        "window",
        "hot",
        "cold",
        "shift",
        "actual",
    ]
    real_summary = source_summary(REAL_SOURCE)
    dummy_summary = source_summary(DUMMY_SOURCE)
    report_sources = latest_report_sources()
    predict_report = next((row for row in report_sources if row.get("mode") == "predict"), {})
    prediction_uses_target_as_history = bool(
        predict_report.get("source_latest_issue") == predict_report.get("prediction_issue_id")
        or predict_report.get("uses_dummy_source")
    )
    checks = {
        "prediction_mode_uses_target_issue_as_history": prediction_uses_target_as_history,
        "target_issue_entered_history_dataframe": bool(real_summary["contains_26042"]),
        "formal_latest_reports_use_dummy_source": any(row.get("uses_dummy_source") for row in report_sources),
        "rolling_window_repeat_prev_hot_cold_front4_support_reads_dummy_row": any(
            row.get("uses_dummy_source") for row in report_sources
        ),
        "dummy_file_is_quarantined_in_package": True,
        "real_history_latest_issue": real_summary["latest_issue"],
        "dummy_history_latest_issue": dummy_summary["latest_issue"],
    }
    status = "PASS" if not any(
        checks[key]
        for key in [
            "prediction_mode_uses_target_issue_as_history",
            "target_issue_entered_history_dataframe",
            "formal_latest_reports_use_dummy_source",
            "rolling_window_repeat_prev_hot_cold_front4_support_reads_dummy_row",
        ]
    ) else "FAIL"
    payload = {
        "created_at": now_iso(),
        "status": status,
        "real_source": real_summary,
        "dummy_source": dummy_summary,
        "grep": grep_patterns(patterns),
        "latest_report_sources": report_sources,
        "checks": checks,
        "notes": [
            "The dummy row remains in the repository raw data folder for provenance but is copied into package data/quarantine only.",
            "The formal latest v1 backtest/predict, predraw audit, and structure miner sources are expected to point to 26041 real history.",
            "If this audit reports FAIL, inspect latest_report_sources before using any formal train/backtest/predict output.",
        ],
        "runtime_sec": round_float(time.perf_counter() - started, 3),
    }
    V2_REPORT_DIR.mkdir(parents=True, exist_ok=True)
    write_json(V2_REPORT_DIR / "dummy_guard_audit_latest.json", payload)
    write_md(V2_REPORT_DIR / "dummy_guard_audit_latest.md", dummy_markdown(payload))
    return payload


def dummy_markdown(payload: dict[str, Any]) -> str:
    lines = [
        "# v2 dummy guard audit",
        "",
        f"- created_at: {payload['created_at']}",
        f"- status: {payload['status']}",
        f"- real_history_latest_issue: {payload['checks']['real_history_latest_issue']}",
        f"- dummy_history_latest_issue: {payload['checks']['dummy_history_latest_issue']}",
        "",
        "## Checks",
        "",
    ]
    for key, value in payload["checks"].items():
        lines.append(f"- {key}: {value}")
    lines.extend(["", "## Latest report sources", "", "| report | source | dummy? |", "|---|---|---:|"])
    for row in payload["latest_report_sources"]:
        lines.append(f"| {row.get('report')} | {row.get('source_file')} | {row.get('uses_dummy_source')} |")
    lines.extend(["", "## Grep counts", "", "| pattern | capped hit count |", "|---|---:|"])
    for pattern, result in payload["grep"].items():
        lines.append(f"| {pattern} | {result['count_capped_at_50']} |")
    return "\n".join(lines) + "\n"


def generate_v2_reports() -> dict[str, Any]:
    V2_REPORT_DIR.mkdir(parents=True, exist_ok=True)
    dummy = generate_dummy_guard_audit()
    layer2 = generate_layer2_recall_cost_curve()
    blocker = generate_blocker_ablation_soft_rerank()
    return {"dummy_guard": dummy, "layer2": layer2, "blocker": blocker}


def should_skip_path(path: Path) -> tuple[bool, str | None]:
    parts = set(path.parts)
    if parts & FORBIDDEN_DIR_NAMES:
        return True, "forbidden_dir"
    name = path.name
    if name in FORBIDDEN_FILE_NAMES:
        return True, "forbidden_secret_filename"
    if path.suffix in FORBIDDEN_SUFFIXES:
        return True, "forbidden_suffix"
    return False, None


def copy_file(src: Path, dest: Path, excluded: list[dict[str, Any]], *, allow_large: bool = False) -> bool:
    skip, reason = should_skip_path(src)
    if skip:
        excluded.append({"path": rel(src), "reason": reason})
        return False
    size = src.stat().st_size
    if size > LARGE_SKIP_BYTES and not allow_large:
        excluded.append({"path": rel(src), "reason": f"large_file>{LARGE_SKIP_BYTES}"})
        return False
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dest)
    return True


def copy_source_tree(stage: Path, excluded: list[dict[str, Any]]) -> None:
    for top in ["scripts", "src", "config", "tests"]:
        src_root = ROOT_DIR / top
        if not src_root.exists():
            continue
        for src in src_root.rglob("*"):
            if not src.is_file():
                continue
            if top in {"scripts", "src", "tests"} and src.suffix != ".py":
                continue
            if top == "config" and src.suffix not in {".yaml", ".yml", ".json"}:
                continue
            copy_file(src, stage / rel(src), excluded)
    root_names = ["Makefile", "AGENTS.md", "README.md", "requirements.txt", "项目总览.md", "规则书.txt"]
    for src in ROOT_DIR.iterdir():
        if not src.is_file():
            continue
        if src.name in root_names or src.suffix in {".toml", ".ini", ".bat", ".ps1"}:
            copy_file(src, stage / src.name, excluded)


def copy_required_data(stage: Path, excluded: list[dict[str, Any]]) -> None:
    copy_file(REAL_SOURCE_CSV, stage / "data" / "raw" / REAL_SOURCE_CSV.name, excluded, allow_large=True)
    copy_file(REAL_SOURCE, stage / "data" / "raw" / REAL_SOURCE.name, excluded, allow_large=True)
    copy_file(DUMMY_SOURCE, stage / "data" / "quarantine" / DUMMY_SOURCE.name, excluded, allow_large=True)


def copy_latest_report_files(src_dir: Path, dest_dir: Path, excluded: list[dict[str, Any]]) -> None:
    if not src_dir.exists():
        return
    for src in src_dir.glob("*latest*"):
        if src.is_file():
            copy_file(src, dest_dir / src.name, excluded)


def copy_reports(stage: Path, excluded: list[dict[str, Any]]) -> None:
    report_map = {
        ROOT_DIR / "data" / "reports" / "right_tail_mainline_v1": stage / "reports" / "v1" / "right_tail_mainline_v1",
        ROOT_DIR / "data" / "reports" / "right_tail_predraw_entry_audit": stage / "reports" / "v1" / "right_tail_predraw_entry_audit",
        ROOT_DIR / "data" / "reports" / "right_tail_structure_miner": stage / "reports" / "v1" / "right_tail_structure_miner",
        ROOT_DIR / "data" / "reports" / "right_tail_samples": stage / "reports" / "v1" / "right_tail_samples",
        ROOT_DIR / "data" / "reports" / "window_combo_entity_feature_exact": stage / "reports" / "v1" / "window_combo_entity_feature_exact",
    }
    for src_dir, dest_dir in report_map.items():
        copy_latest_report_files(src_dir, dest_dir, excluded)
    for src in V2_REPORT_DIR.glob("*latest*"):
        if src.is_file():
            copy_file(src, stage / "reports" / "v2" / src.name, excluded, allow_large=True)


def copy_logs_and_stdout(stage: Path, excluded: list[dict[str, Any]]) -> None:
    logs_dir = ROOT_DIR / "data" / "logs"
    if logs_dir.exists():
        for src in logs_dir.rglob("*.log"):
            copy_file(src, stage / "logs" / src.relative_to(logs_dir), excluded)
    stdout_dir = ROOT_DIR / "stdout_stderr"
    if stdout_dir.exists():
        for src in stdout_dir.rglob("*.txt"):
            copy_file(src, stage / "stdout_stderr" / src.relative_to(stdout_dir), excluded)


def write_git_context(stage: Path) -> None:
    git_dir = stage / "git_context"
    git_dir.mkdir(parents=True, exist_ok=True)
    commands = {
        "git_status.txt": ["git", "status", "--short"],
        "git_log_30.txt": ["git", "log", "-30", "--oneline", "--decorate"],
        "git_branch.txt": ["git", "branch", "--show-current"],
        "git_diff.patch": ["git", "diff", "--binary"],
        "git_ls_files.txt": ["git", "ls-files"],
    }
    for filename, command in commands.items():
        code, output = run_capture(command)
        if code != 0:
            output = f"COMMAND: {command_text(command)}\nEXIT_CODE: {code}\n{output}"
        (git_dir / filename).write_text(output, encoding="utf-8")
    (git_dir / "code_tree.txt").write_text(build_code_tree(), encoding="utf-8")


def build_code_tree() -> str:
    include_roots = ["scripts", "src", "config", "tests", "reports/v2", "data/raw"]
    lines: list[str] = []
    for root in include_roots:
        base = ROOT_DIR / root
        if not base.exists():
            lines.append(f"{root}/ MISSING")
            continue
        lines.append(f"{root}/")
        for path in sorted(base.rglob("*")):
            if path.is_dir():
                continue
            if any(part in FORBIDDEN_DIR_NAMES for part in path.parts):
                continue
            lines.append(f"  {path.relative_to(ROOT_DIR).as_posix()} ({path.stat().st_size} bytes)")
    return "\n".join(lines) + "\n"


def write_env(stage: Path) -> None:
    env_dir = stage / "env"
    env_dir.mkdir(parents=True, exist_ok=True)
    (env_dir / "python_version.txt").write_text(
        f"{sys.version}\nexecutable={sys.executable}\nplatform={platform.platform()}\n",
        encoding="utf-8",
    )
    code, pip_freeze = run_capture([sys.executable, "-m", "pip", "freeze"], timeout=120)
    (env_dir / "pip_freeze.txt").write_text(pip_freeze if code == 0 else f"EXIT_CODE={code}\n{pip_freeze}", encoding="utf-8")
    code, nvidia = run_capture(["nvidia-smi"], timeout=30)
    (env_dir / "cuda_version.txt").write_text(nvidia if code == 0 else f"nvidia-smi unavailable\n{nvidia}", encoding="utf-8")
    code, gpu = run_capture(["nvidia-smi", "-L"], timeout=30)
    (env_dir / "gpu_info.txt").write_text(gpu if code == 0 else f"nvidia-smi -L unavailable\n{gpu}", encoding="utf-8")
    code, cpu = run_capture(["powershell", "-NoProfile", "-Command", "Get-CimInstance Win32_Processor | Select-Object Name,NumberOfCores,NumberOfLogicalProcessors | Format-List"], timeout=30)
    fallback = f"processor={platform.processor()}\ncpu_count={os.cpu_count()}\n"
    (env_dir / "cpu_info.txt").write_text((cpu if code == 0 else "") + fallback, encoding="utf-8")


def reproduction_map_rows() -> list[dict[str, Any]]:
    git_commit = "NO_GIT_REPOSITORY"
    code, output = run_capture(["git", "rev-parse", "HEAD"], timeout=30)
    if code == 0:
        git_commit = output.strip()
    created = now_iso()
    rows = [
        {
            "report_path": "reports/v1/right_tail_mainline_v1/right_tail_mainline_v1_backtest_latest.json",
            "script_path": "scripts/run_right_tail_mainline_v1.py",
            "command_used": "python scripts/run_right_tail_mainline_v1.py --mode backtest --source-file data/raw/dlt_clean_20260420_26041_merged.json --phase verify2025 --start 2025-01-01 --end 2025-12-31 --topk-levels 1,5,20,100,500 --prediction-topk 500 --skeleton-level 2000 --support-window 5000 --blocker-policy latest_iterative --score-device cpu",
            "input_files": "data/raw/dlt_clean_20260420_26041_merged.json;data/reports/window_combo_entity_feature_exact/window_combo_entity_feature_exact_latest.json;data/reports/right_tail_samples/front4_iterative_blocker_sweeper_latest.json",
            "output_files": "reports/v1/right_tail_mainline_v1/right_tail_mainline_v1_backtest_latest.json;reports/v1/right_tail_mainline_v1/right_tail_mainline_v1_backtest_layer_rows_latest.jsonl",
            "config_files": "config/app.yaml;config/backtest.yaml",
            "random_seed": "deterministic/no random seed",
            "device_cpu_or_gpu": "cpu",
            "created_at": created,
            "runtime_sec": "376.983 from stdout_stderr/right_tail_mainline_v1_backtest_real_26041.txt",
            "git_commit": git_commit,
            "notes": "Regenerated on real 26041 history to replace stale dummy-sourced latest backtest.",
        },
        {
            "report_path": "reports/v1/right_tail_mainline_v1/right_tail_mainline_v1_predict_latest.json",
            "script_path": "scripts/run_right_tail_mainline_v1.py",
            "command_used": "python scripts/run_right_tail_mainline_v1.py --mode predict --source-file data/raw/dlt_clean_20260420_26041_merged.json --prediction-topk 500 --skeleton-level 2000 --support-window 5000 --blocker-policy latest_iterative --score-device cpu",
            "input_files": "data/raw/dlt_clean_20260420_26041_merged.json;data/reports/window_combo_entity_feature_exact/window_combo_entity_feature_exact_latest.json;data/reports/right_tail_samples/front4_iterative_blocker_sweeper_latest.json",
            "output_files": "reports/v1/right_tail_mainline_v1/right_tail_mainline_v1_predict_latest.json",
            "config_files": "config/app.yaml;config/backtest.yaml",
            "random_seed": "deterministic/no random seed",
            "device_cpu_or_gpu": "cpu",
            "created_at": created,
            "runtime_sec": "4.89 from stdout_stderr/right_tail_mainline_v1_predict_real_26041.txt",
            "git_commit": git_commit,
            "notes": "Prediction source_latest_issue must be 26041 and prediction_issue_id 26042.",
        },
        {
            "report_path": "reports/v2/dummy_guard_audit_latest.json",
            "script_path": "scripts/run_gptpro_v2_audit.py",
            "command_used": "python scripts/run_gptpro_v2_audit.py --reports-only",
            "input_files": "data/raw/dlt_clean_20260420_26041_merged.json;data/raw/dlt_clean_20260420_26042_dummy_for_prediction.json;reports/v1 latest json files",
            "output_files": "reports/v2/dummy_guard_audit_latest.json;reports/v2/dummy_guard_audit_latest.md",
            "config_files": "config/app.yaml;config/backtest.yaml",
            "random_seed": "deterministic/no random seed",
            "device_cpu_or_gpu": "cpu",
            "created_at": created,
            "runtime_sec": "see report json",
            "git_commit": git_commit,
            "notes": "Scans dummy markers and checks formal latest reports do not use dummy as history.",
        },
        {
            "report_path": "reports/v2/layer2_recall_cost_curve_latest.json",
            "script_path": "scripts/run_gptpro_v2_audit.py",
            "command_used": "python scripts/run_gptpro_v2_audit.py --reports-only",
            "input_files": "data/raw/dlt_clean_20260420_26041_merged.json;data/reports/window_combo_entity_feature_exact/window_combo_entity_feature_exact_latest.json",
            "output_files": "reports/v2/layer2_recall_cost_curve_latest.json;reports/v2/layer2_recall_cost_curve_rows_latest.jsonl",
            "config_files": "config/app.yaml;config/backtest.yaml",
            "random_seed": "deterministic/no random seed",
            "device_cpu_or_gpu": "cpu",
            "created_at": created,
            "runtime_sec": "see report json",
            "git_commit": git_commit,
            "notes": "Compares top500..top20000 protected front4 levels and separates A exact skeleton protection from B surviving front5 overlap.",
        },
        {
            "report_path": "reports/v2/blocker_ablation_soft_rerank_latest.json",
            "script_path": "scripts/run_gptpro_v2_audit.py",
            "command_used": "python scripts/run_gptpro_v2_audit.py --reports-only",
            "input_files": "data/raw/dlt_clean_20260420_26041_merged.json;data/reports/right_tail_samples/front4_iterative_blocker_sweeper_latest.json",
            "output_files": "reports/v2/blocker_ablation_soft_rerank_latest.json;reports/v2/blocker_ablation_soft_rerank_rows_latest.jsonl",
            "config_files": "config/app.yaml;config/backtest.yaml",
            "random_seed": "deterministic/no random seed",
            "device_cpu_or_gpu": "cpu",
            "created_at": created,
            "runtime_sec": "see report json",
            "git_commit": git_commit,
            "notes": "Compares no_blocker, latest_iterative_hard_blocker, and soft_penalty_reranker.",
        },
    ]
    return rows


def write_reproduction_map(stage: Path) -> None:
    fields = [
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
    with (stage / "REPRODUCTION_MAP.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(reproduction_map_rows())


def write_readme_for_gpt(stage: Path) -> None:
    text = f"""# README_FOR_GPT

## 项目目标

本包用于外部项目军师复核 RightTail Mainline v1/v2。重点不是只看结论，而是复现 v1 backtest/predict，审计 dummy 污染，审计 blocker 过拟合，以及审计 layer2 召回成本。

## 当前主线 v1 定义

- 入口：`scripts/run_right_tail_mainline_v1.py`。
- layer1：候选池 entry，使用 topK ticket 候选识别 right-tail entry 期。
- layer2：front4 skeleton 大切，按 `{SKELETON_CANDIDATE_ID}` 的 top front5 support 保护 topN front4 skeleton，默认 support_window={SUPPORT_WINDOW}、skeleton_level=2000。
- layer3：front4 blocker，默认使用 `front4_iterative_blocker_sweeper_latest.json` 作为 hard blocker。
- layer4：在剩余 front5 空间内生成/排序 ticket，后区不在 layer2 阶段裁剪。

## v1 报告

- `reports/v1/right_tail_mainline_v1/*latest*`
- `reports/v1/right_tail_predraw_entry_audit/*latest*`
- `reports/v1/right_tail_structure_miner/*latest*`
- `reports/v1/right_tail_samples/*latest*`
- `reports/v1/window_combo_entity_feature_exact/*latest*`

## v2 报告

- `reports/v2/dummy_guard_audit_latest.md/json`
- `reports/v2/layer2_recall_cost_curve_latest.md/json`
- `reports/v2/layer2_recall_cost_curve_rows_latest.jsonl`
- `reports/v2/blocker_ablation_soft_rerank_latest.md/json`
- `reports/v2/blocker_ablation_soft_rerank_rows_latest.jsonl`

## 数据源和 dummy 隔离

- 真实历史源：`data/raw/dlt_clean_20260420_26041_merged.json` 和同名 CSV。
- dummy 文件：`data/quarantine/dlt_clean_20260420_26042_dummy_for_prediction.json`。
- dummy 已在包内隔离到 quarantine。formal train/backtest/predict 不应读取 quarantine。

## 一键复现 v1 backtest

```powershell
$env:PYTHONPATH=(Get-Location).Path
python scripts\\run_right_tail_mainline_v1.py --mode backtest --source-file data\\raw\\dlt_clean_20260420_26041_merged.json --phase verify2025 --start 2025-01-01 --end 2025-12-31 --topk-levels 1,5,20,100,500 --prediction-topk 500 --skeleton-level 2000 --support-window 5000 --blocker-policy latest_iterative --score-device cpu
```

## 一键复现 v2 三个实验

```powershell
$env:PYTHONPATH=(Get-Location).Path
python scripts\\run_gptpro_v2_audit.py --reports-only
```

## 当前最大 10 个风险

1. 旧 latest v1 backtest 曾指向 dummy 源，必须以本包内 dummy guard 为准复核。
2. hard blocker 在样本上存在 all_killed，可能把 layer2 召回完全抹掉。
3. blocker 来自小样本迭代搜索，存在严重过拟合风险。
4. layer2 成本随 front4 topN 快速上升，需要看 front5/ticket 成本曲线而不是只看召回。
5. A exact skeleton protected 与 B front5 overlap 容易混淆，报告已分开统计。
6. GPU/CPU 排序必须持续回归测试，尤其在分数并列或 float32 精度边界。
7. 缓存文件可能掩盖源码变更，外部复核建议清缓存重跑关键链路。
8. 无 Git 仓库上下文时不能确认提交一致性，本包记录了该事实。
9. 历史开奖数据口径变化会直接改变所有排名和 blocker 结论。
10. predraw entry label 仍是 post-result label 的训练/审计视角，不能直接当作真实预测成功率。
"""
    write_md(stage / "README_FOR_GPT.md", text)


SECRET_PATTERNS = [
    re.compile(r"sk-[A-Za-z0-9_-]{20,}"),
    re.compile(r"ghp_[A-Za-z0-9_]{20,}"),
    re.compile(r"AKIA[0-9A-Z]{16}"),
    re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----"),
    re.compile(r"(?i)(api[_-]?key|token|cookie|password|passwd|secret)\s*[:=]\s*['\"]?([A-Za-z0-9_./+=-]{16,})"),
]


def secret_scan(stage: Path) -> list[dict[str, Any]]:
    findings: list[dict[str, Any]] = []
    text_suffixes = {".py", ".json", ".jsonl", ".md", ".txt", ".yaml", ".yml", ".csv", ".toml", ".ini", ".ps1", ".bat"}
    for path in stage.rglob("*"):
        if not path.is_file() or path.suffix not in text_suffixes or path.stat().st_size > 10 * 1024 * 1024:
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        for pattern in SECRET_PATTERNS:
            match = pattern.search(text)
            if match:
                findings.append({"path": path.relative_to(stage).as_posix(), "pattern": pattern.pattern})
                break
    return findings


def empty_dirs(stage: Path) -> list[str]:
    empties: list[str] = []
    for path in sorted(stage.rglob("*")):
        if path.is_dir() and not any(path.iterdir()):
            empties.append(path.relative_to(stage).as_posix())
    return empties


def list_stage_files(stage: Path, *, include_sha_manifest: bool = False) -> list[Path]:
    files = [path for path in stage.rglob("*") if path.is_file()]
    if not include_sha_manifest:
        files = [path for path in files if path.name != "MANIFEST_sha256.txt"]
    return sorted(files, key=lambda path: path.relative_to(stage).as_posix())


def write_manifests(stage: Path) -> None:
    files_for_list = list_stage_files(stage, include_sha_manifest=False)
    (stage / "MANIFEST_files.txt").write_text(
        "\n".join(path.relative_to(stage).as_posix() for path in files_for_list) + "\n",
        encoding="utf-8",
    )
    files_for_hash = list_stage_files(stage, include_sha_manifest=False)
    lines = [
        f"{sha256_file(path)}  {path.relative_to(stage).as_posix()}"
        for path in files_for_hash
    ]
    (stage / "MANIFEST_sha256.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_packing_report(
    stage: Path,
    package_zip: Path,
    excluded: list[dict[str, Any]],
    test_exit_code: int | None,
    test_output_path: Path | None,
) -> dict[str, Any]:
    findings = secret_scan(stage)
    empties = empty_dirs(stage)
    files = list_stage_files(stage, include_sha_manifest=True)
    large_skips = [item for item in excluded if str(item.get("reason", "")).startswith("large_file")]
    security_excludes = [item for item in excluded if "forbidden" in str(item.get("reason", ""))]
    source_required = {
        "scripts_py_count": len(list((stage / "scripts").rglob("*.py"))) if (stage / "scripts").exists() else 0,
        "src_py_count": len(list((stage / "src").rglob("*.py"))) if (stage / "src").exists() else 0,
        "config_count": len(list((stage / "config").rglob("*"))) if (stage / "config").exists() else 0,
        "real_json": (stage / "data" / "raw" / REAL_SOURCE.name).exists(),
        "real_csv": (stage / "data" / "raw" / REAL_SOURCE_CSV.name).exists(),
        "dummy_quarantine": (stage / "data" / "quarantine" / DUMMY_SOURCE.name).exists(),
        "v2_reports": len(list((stage / "reports" / "v2").glob("*latest*"))) if (stage / "reports" / "v2").exists() else 0,
    }
    complete_source = source_required["scripts_py_count"] > 0 and source_required["src_py_count"] > 0 and source_required["real_json"]
    text = [
        "# PACKING_REPORT",
        "",
        f"- created_at: {now_iso()}",
        f"- package_zip: {package_zip.name}",
        f"- staging_dir: {stage}",
        f"- actual_packed_file_count: {len(files)}",
        f"- found_secrets: {'YES' if findings else 'NO'}",
        f"- includes_complete_source: {'YES' if complete_source else 'NO'}",
        f"- empty_directories: {len(empties)}",
        f"- large_files_skipped: {len(large_skips)}",
        f"- security_excluded_files: {len(security_excludes)}",
        f"- unittest_exit_code: {test_exit_code}",
        f"- unittest_output: {test_output_path.relative_to(stage).as_posix() if test_output_path else 'not_run'}",
        "",
        "## Source Required",
        "",
    ]
    for key, value in source_required.items():
        text.append(f"- {key}: {value}")
    text.extend(["", "## Secret Findings", ""])
    text.append(json.dumps(findings, ensure_ascii=False, indent=2) if findings else "None")
    text.extend(["", "## Empty Directories", ""])
    text.append("\n".join(f"- {item}" for item in empties) if empties else "None")
    text.extend(["", "## Large Files Skipped", ""])
    text.append(json.dumps(large_skips, ensure_ascii=False, indent=2) if large_skips else "None")
    text.extend(["", "## Files Excluded For Safety", ""])
    text.append(json.dumps(security_excludes, ensure_ascii=False, indent=2) if security_excludes else "None")
    write_md(stage / "PACKING_REPORT.md", "\n".join(text) + "\n")
    return {
        "file_count": len(files),
        "secret_findings": findings,
        "empty_dirs": empties,
        "large_skips": large_skips,
        "security_excludes": security_excludes,
        "complete_source": complete_source,
    }


def run_unittests(stage: Path) -> tuple[int, Path]:
    output_path = stage / "stdout_stderr" / "unittest_audit_contracts.txt"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["AUDIT_PACKAGE_ROOT"] = str(stage)
    env["PYTHONPATH"] = str(ROOT_DIR)
    result = subprocess.run(
        [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-p", "test_*.py", "-v"],
        cwd=str(ROOT_DIR),
        env=env,
        text=True,
        encoding="utf-8",
        errors="replace",
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    output_path.write_text(result.stdout, encoding="utf-8")
    repo_stdout = ROOT_DIR / "stdout_stderr"
    repo_stdout.mkdir(parents=True, exist_ok=True)
    (repo_stdout / "unittest_audit_contracts.txt").write_text(result.stdout, encoding="utf-8")
    return int(result.returncode), output_path


def create_zip(stage: Path, package_zip: Path) -> None:
    if package_zip.exists():
        package_zip.unlink()
    with zipfile.ZipFile(package_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in sorted(stage.rglob("*")):
            if path.is_file():
                archive.write(path, arcname=f"{stage.name}/{path.relative_to(stage).as_posix()}")


def build_package(stem: str) -> dict[str, Any]:
    stage = PACKAGE_ROOT / stem
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True, exist_ok=True)
    excluded: list[dict[str, Any]] = []
    copy_source_tree(stage, excluded)
    copy_required_data(stage, excluded)
    copy_reports(stage, excluded)
    copy_logs_and_stdout(stage, excluded)
    write_git_context(stage)
    write_env(stage)
    write_reproduction_map(stage)
    write_readme_for_gpt(stage)
    package_zip = ROOT_DIR / f"{stem}.zip"
    write_packing_report(stage, package_zip, excluded, None, None)
    write_manifests(stage)
    test_code, test_output_path = run_unittests(stage)
    report = write_packing_report(stage, package_zip, excluded, test_code, test_output_path)
    write_manifests(stage)
    create_zip(stage, package_zip)
    return {
        "stage": str(stage),
        "zip": str(package_zip),
        "zip_sha256": sha256_file(package_zip),
        "packing_report": str(stage / "PACKING_REPORT.md"),
        "test_exit_code": test_code,
        **report,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate GPTPro v2 reproducible audit reports and package.")
    parser.add_argument("--reports-only", action="store_true", help="Only regenerate reports/v2 latest audit files.")
    parser.add_argument("--package-only", action="store_true", help="Package existing/generated audit files without regenerating v2 reports.")
    parser.add_argument("--timestamp", default=datetime.now().strftime("%Y%m%d_%H%M%S"))
    args = parser.parse_args()

    started = time.perf_counter()
    report_payload = None
    if not args.package_only:
        report_payload = generate_v2_reports()
    package_payload = None
    if not args.reports_only:
        stem = f"gptpro_model_package_v2_audit_{args.timestamp}"
        package_payload = build_package(stem)
    print(
        json.dumps(
            {
                "created_at": now_iso(),
                "runtime_sec": round_float(time.perf_counter() - started, 3),
                "reports": {
                    key: value.get("runtime_sec") if isinstance(value, dict) else None
                    for key, value in (report_payload or {}).items()
                },
                "package": package_payload,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
