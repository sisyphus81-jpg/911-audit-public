# Front4 Iterative Blocker Signature Finish

- created_at: 2026-04-20T23:11:43
- stopped_reason: no_signature_rule_can_improve_without_truth_kill
- start_from_latest_summary: {'issue_count': 7, 'top1': 6, 'top10': 7, 'top50': 7, 'top100': 7, 'top500': 7, 'top1000': 7, 'top2000': 7, 'top5000': 7, 'median_rank': 1.0, 'avg_rank': 1.286, 'best_rank': 1, 'worst_rank': 3}
- final: {'issue_count': 7, 'top1': 6, 'top10': 7, 'top50': 7, 'top100': 7, 'top500': 7, 'top1000': 7, 'top2000': 7, 'top5000': 7, 'median_rank': 1.0, 'avg_rank': 1.286, 'best_rank': 1, 'worst_rank': 3}

## Signature Steps

## Tested Signature Rules
- target=26002 blocker=34905 atoms=41 truth_killed=['26003'] summary={'issue_count': 6, 'top1': 6, 'top10': 6, 'top50': 6, 'top100': 6, 'top500': 6, 'top1000': 6, 'top2000': 6, 'top5000': 6, 'median_rank': 1.0, 'avg_rank': 1.0, 'best_rank': 1, 'worst_rank': 1}
- target=26002 blocker=35176 atoms=44 truth_killed=['26003'] summary={'issue_count': 6, 'top1': 5, 'top10': 6, 'top50': 6, 'top100': 6, 'top500': 6, 'top1000': 6, 'top2000': 6, 'top5000': 6, 'median_rank': 1.0, 'avg_rank': 1.167, 'best_rank': 1, 'worst_rank': 2}

## Final Issue Ranks
| issue | before | after | truth_front | after_best_true_front4 |
|---|---:|---:|---|---|
| 26002 | 702 | 3 | [4, 8, 15, 20, 31] | [4, 15, 20, 31] |
| 26003 | 4179 | 1 | [2, 9, 11, 15, 16] | [9, 11, 15, 16] |
| 26004 | 261 | 1 | [5, 18, 23, 25, 32] | [5, 18, 23, 32] |
| 26006 | 869 | 1 | [5, 12, 18, 23, 35] | [5, 12, 18, 23] |
| 26010 | 16671 | 1 | [2, 3, 13, 18, 26] | [2, 3, 13, 18] |
| 26030 | 3484 | 1 | [2, 13, 22, 28, 34] | [2, 22, 28, 34] |
| 26033 | 1734 | 1 | [3, 5, 7, 9, 18] | [3, 5, 7, 18] |
