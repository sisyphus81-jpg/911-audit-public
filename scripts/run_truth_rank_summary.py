from __future__ import annotations

import json
import statistics
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "data" / "reports" / "candidate_pool_topk_ceiling"
OUTPUT_DIR = ROOT / "data" / "reports" / "right_tail_samples"
BEST_RANK_ROWS = REPORT_DIR / "candidate_pool_truth_best_rank_rows_latest.jsonl"
ALL_RANK_ROWS = REPORT_DIR / "candidate_pool_truth_rank_rows_latest.jsonl"


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def bucket(rank: int) -> str:
    if rank <= 500:
        return "<=500"
    if rank <= 1_000:
        return "<=1k"
    if rank <= 10_000:
        return "<=10k"
    if rank <= 100_000:
        return "<=100k"
    if rank <= 500_000:
        return "<=500k"
    if rank <= 1_000_000:
        return "<=1m"
    if rank <= 2_000_000:
        return "<=2m"
    if rank <= 5_000_000:
        return "<=5m"
    if rank <= 10_000_000:
        return "<=10m"
    return ">10m"


def build_payload() -> dict[str, Any]:
    best_rows = load_jsonl(BEST_RANK_ROWS)
    all_rows = load_jsonl(ALL_RANK_ROWS)
    ranks = [int(row["best_truth_rank"]) for row in best_rows]
    percentiles = [float(row["best_truth_rank_percentile"]) for row in best_rows]
    sorted_best = sorted(best_rows, key=lambda row: int(row["best_truth_rank"]))
    rows_by_issue = {
        str(issue_id): sorted(
            [row for row in all_rows if str(row["issue_id"]) == str(issue_id)],
            key=lambda row: int(row["truth_rank"]),
        )
        for issue_id in {str(row["issue_id"]) for row in best_rows}
    }
    return {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "source_best_rows": str(BEST_RANK_ROWS),
        "source_all_rows": str(ALL_RANK_ROWS),
        "summary": {
            "issue_count": len(best_rows),
            "min_rank": min(ranks),
            "median_rank": statistics.median(ranks),
            "avg_rank": round(sum(ranks) / len(ranks), 6),
            "max_rank": max(ranks),
            "min_percentile": min(percentiles),
            "median_percentile": statistics.median(percentiles),
            "avg_percentile": round(sum(percentiles) / len(percentiles), 9),
            "top_500_count": sum(1 for rank in ranks if rank <= 500),
            "top_1k_count": sum(1 for rank in ranks if rank <= 1_000),
            "top_10k_count": sum(1 for rank in ranks if rank <= 10_000),
            "top_100k_count": sum(1 for rank in ranks if rank <= 100_000),
            "top_500k_count": sum(1 for rank in ranks if rank <= 500_000),
            "top_1m_count": sum(1 for rank in ranks if rank <= 1_000_000),
            "top_2m_count": sum(1 for rank in ranks if rank <= 2_000_000),
            "top_5m_count": sum(1 for rank in ranks if rank <= 5_000_000),
            "top_10m_count": sum(1 for rank in ranks if rank <= 10_000_000),
            "rank_bucket_counts": dict(Counter(bucket(rank) for rank in ranks)),
            "best_candidate_counts": dict(Counter(str(row["best_candidate_id"]) for row in best_rows)),
        },
        "best_rows": sorted_best,
        "all_rows_by_issue": rows_by_issue,
    }


def markdown(payload: dict[str, Any]) -> str:
    summary = payload["summary"]
    lines = [
        "# Truth 5+2 Rank Summary",
        "",
        f"- created_at: {payload['created_at']}",
        f"- issue_count: {summary['issue_count']}",
        f"- min_rank: {summary['min_rank']}",
        f"- median_rank: {summary['median_rank']}",
        f"- avg_rank: {summary['avg_rank']}",
        f"- max_rank: {summary['max_rank']}",
        f"- median_percentile: {summary['median_percentile']}",
        f"- rank_bucket_counts: {summary['rank_bucket_counts']}",
        f"- best_candidate_counts: {summary['best_candidate_counts']}",
        "",
        "## Best Rank By Issue",
        "",
        "| issue | date | best line | truth rank | percentile | bucket |",
        "|---|---|---|---:|---:|---|",
    ]
    for row in payload["best_rows"]:
        rank = int(row["best_truth_rank"])
        lines.append(
            f"| {row['issue_id']} | {row['draw_date']} | {row['best_candidate_id']} | "
            f"{rank} | {row['best_truth_rank_percentile']} | {bucket(rank)} |"
        )
    lines.extend(["", "## Best 10", ""])
    for row in payload["best_rows"][:10]:
        lines.append(
            f"- {row['issue_id']}: {row['best_candidate_id']} rank={row['best_truth_rank']} "
            f"percentile={row['best_truth_rank_percentile']}"
        )
    lines.extend(["", "## Worst 10", ""])
    for row in sorted(payload["best_rows"], key=lambda item: int(item["best_truth_rank"]), reverse=True)[:10]:
        lines.append(
            f"- {row['issue_id']}: {row['best_candidate_id']} rank={row['best_truth_rank']} "
            f"percentile={row['best_truth_rank_percentile']}"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    payload = build_payload()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    json_path = OUTPUT_DIR / "truth_rank_summary_latest.json"
    md_path = OUTPUT_DIR / "truth_rank_summary_latest.md"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(markdown(payload), encoding="utf-8")
    print(json.dumps({"summary": payload["summary"], "json": str(json_path), "md": str(md_path)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
