# Front5 Core Recall Audit

- created_at: 2026-04-20T19:25:11
- period: validation 2026-01-01 ~ 2026-12-31
- front5_space_count: 324632
- right_tail_issue_ids: ['26002', '26003', '26004', '26006', '26010', '26030', '26033']

## Best Single Candidate

- candidate_id: entity_structure_first
- right_tail_samples: {'issue_count': 7, 'top50': 0, 'top100': 0, 'top500': 0, 'top1000': 1, 'top5000': 1, 'top10000': 1, 'median_rank': 45681.0, 'avg_rank': 82631.286, 'best_rank': 787, 'worst_rank': 226117}
- all_issues: {'issue_count': 40, 'top50': 0, 'top100': 0, 'top500': 0, 'top1000': 1, 'top5000': 1, 'top10000': 1, 'median_rank': 154614.0, 'avg_rank': 155660.125, 'best_rank': 787, 'worst_rank': 324411}

## Best Across Candidates For Right-Tail Samples

- summary: {'issue_count': 7, 'top50': 0, 'top100': 0, 'top500': 0, 'top1000': 1, 'top5000': 3, 'top10000': 3, 'median_rank': 19845.0, 'avg_rank': 37453.714, 'best_rank': 787, 'worst_rank': 106659}

| issue | best_candidate | rank | truth_front | near_front | near_rank_same_candidate | near_minus_truth_score |
|---|---|---:|---|---|---:|---:|
| 26002 | clean_release_adjusted | 106659 | [4, 8, 15, 20, 31] | [4, 8, 13, 15, 31] | 705 | 3.339112 |
| 26003 | repeat_safe | 42423 | [2, 9, 11, 15, 16] | [2, 4, 9, 11, 16] | 532 | 2.574495 |
| 26004 | clean_release_adjusted | 3934 | [5, 18, 23, 25, 32] | [3, 5, 18, 23, 32] | 1000 | 0.56324 |
| 26006 | entity_structure_first | 787 | [5, 12, 18, 23, 35] | [2, 5, 18, 23, 35] | 116 | 0.693754 |
| 26010 | raw5_direct | 1302 | [2, 3, 13, 18, 26] | None | None | None |
| 26030 | clean_release_adjusted | 87226 | [2, 13, 22, 28, 34] | [2, 5, 13, 22, 28] | 241 | 3.565376 |
| 26033 | raw5_direct | 19845 | [3, 5, 7, 9, 18] | None | None | None |

## Candidate Summary

| candidate | all top1000 | all top5000 | all median | right top1000 | right top5000 | right median | right worst |
|---|---:|---:|---:|---:|---:|---:|---:|
| back_singleton_adjusted | 1 | 1 | 154614.0 | 1 | 1 | 45681.0 | 226117 |
| entity_structure_first | 1 | 1 | 154614.0 | 1 | 1 | 45681.0 | 226117 |
| tail_structure_first | 0 | 1 | 153868.5 | 0 | 1 | 54884.0 | 253685 |
| clean_release_adjusted | 0 | 1 | 104750.0 | 0 | 1 | 82282.0 | 115823 |
| baseline_window | 0 | 1 | 176918.0 | 0 | 1 | 106835.0 | 258624 |
| raw5_direct | 0 | 1 | 176918.0 | 0 | 1 | 106835.0 | 258624 |
| repeat_safe | 0 | 0 | 143602.0 | 0 | 0 | 47681.0 | 167776 |
| risk_balanced | 0 | 0 | 143602.0 | 0 | 0 | 47681.0 | 167776 |
