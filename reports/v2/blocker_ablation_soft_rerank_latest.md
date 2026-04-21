# v2 blocker ablation and soft rerank

- created_at: 2026-04-21T17:40:35
- source_file: E:\911\data\raw\dlt_clean_20260420_26041_merged.json
- blocker_rule_count: 30
- soft_penalty_per_matched_rule: 1.0

## Summary

| mode | survive | all_killed | top3 | top10 | top50 | top100 | median rank | avg front4 | avg front5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| latest_iterative_hard_blocker | 4 | 17 | 4 | 4 | 4 | 4 | 1.0 | 0.714 | 22.086 |
| no_blocker | 18 | 0 | 0 | 0 | 0 | 1 | 1013.5 | 2000.0 | 46021.6 |
| soft_penalty_reranker | 18 | 0 | 3 | 3 | 3 | 4 | 485.5 | 2000.0 | 46021.6 |

## Contract

- no_blocker keeps the top-2000 protected front4 skeletons.
- latest_iterative_hard_blocker applies the existing sweeper rules as hard kills.
- soft_penalty_reranker keeps the protected set and only subtracts score for matched blocker rules; it never all-kills an issue.
