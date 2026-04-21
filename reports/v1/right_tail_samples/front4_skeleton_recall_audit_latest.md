# Front4 Skeleton Recall Audit

- created_at: 2026-04-20T20:03:25
- period: 2025 2025-01-01 ~ 2025-12-31
- front4_space_count: 52360
- front5_space_count: 324632
- right_tail_issue_ids: ['26002', '26003', '26004', '26006', '26010', '26030', '26033']

## Best Right-Tail Config

- candidate_id: clean_release_adjusted
- method_id: max_ext
- right_tail_samples: {'issue_count': 0, 'top50': 0, 'top100': 0, 'top500': 0, 'top1000': 0, 'top5000': 0, 'top10000': 0, 'median_rank': None, 'avg_rank': None}
- all_issues: {'issue_count': 150, 'top50': 0, 'top100': 1, 'top500': 6, 'top1000': 15, 'top5000': 46, 'top10000': 78, 'median_rank': 9536.5, 'avg_rank': 12765.173, 'worst_rank': 46657, 'best_rank': 66}

## Candidate / Method Summary

| candidate | method | all top1000 | all top5000 | all median | right top1000 | right top5000 | right median | right worst |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| clean_release_adjusted | max_ext | 15 | 46 | 9536.5 | 0 | 0 | None | None |
| clean_release_adjusted | raw4_direct | 12 | 40 | 12716.0 | 0 | 0 | None | None |
| clean_release_adjusted | support_top10000 | 11 | 43 | 9688.5 | 0 | 0 | None | None |
| clean_release_adjusted | support_top2000 | 12 | 46 | 9536.5 | 0 | 0 | None | None |
| clean_release_adjusted | support_top500 | 15 | 46 | 9536.5 | 0 | 0 | None | None |
| clean_release_adjusted | support_top5000 | 11 | 45 | 9536.5 | 0 | 0 | None | None |

## Right-Tail Best-Config Skeleton Rows

| issue | candidate | method | rank | truth_front | best_front4 | tail_run | tail_groups | entity_run | entity_groups | support | max_ext |
|---|---|---|---:|---|---|---:|---:|---:|---:|---:|---:|

## Best-Config Signature Counts

- tail_digit_count: {}
- tail_run_len: {}
- tail_group_count: {}
- entity_run_len: {}
- entity_group_count: {}
