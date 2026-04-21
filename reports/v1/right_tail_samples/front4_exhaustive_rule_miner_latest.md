# Front4 Exhaustive Rule Miner

- created_at: 2026-04-20T21:14:58
- candidate_id: clean_release_adjusted
- score_mode: direct_front4
- atom_count: 76
- rule_count: 73226
- exact_rule_count: 322
- baseline_focus: {'issue_count': 7, 'top1': 0, 'top10': 0, 'top50': 0, 'top100': 0, 'top500': 1, 'top1000': 3, 'top2000': 4, 'top5000': 6, 'median_rank': 1734.0, 'avg_rank': 3985.714, 'best_rank': 261, 'worst_rank': 16671}
- baseline_validation: {'issue_count': 40, 'top1': 0, 'top10': 0, 'top50': 0, 'top100': 0, 'top500': 2, 'top1000': 4, 'top2000': 7, 'top5000': 14, 'median_rank': 8941.5, 'avg_rank': 12276.75, 'best_rank': 261, 'worst_rank': 49593}

## Focus Best Rules

| rule | focus fake top1 | focus killed | focus top100 | focus top500 | focus median | validation fake top1 | validation killed | validation median |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ['hot_top10_ge1', 'repeat_prev1_eq0'] | 7 | 0 | 1 | 2 | 1394.0 | 40 | 11 | 6307.0 |
| ['clean_prev10_le1', 'hot_top10_ge1', 'repeat_prev1_eq0'] | 7 | 0 | 1 | 2 | 1526.0 | 40 | 9 | 7043.0 |
| ['hot_top10_ge1', 'repeat_prev10_ge3', 'repeat_prev1_eq0'] | 7 | 0 | 1 | 2 | 1526.0 | 40 | 9 | 7043.0 |
| ['hot_top15_ge2', 'repeat_prev1_eq0'] | 7 | 0 | 1 | 2 | 1548.0 | 40 | 5 | 6832.0 |
| ['hot_top10_ge1', 'hot_top15_ge2', 'repeat_prev1_eq0'] | 7 | 0 | 1 | 2 | 1570.0 | 40 | 4 | 6983.0 |
| ['hot_top10_ge1', 'repeat_prev1_eq0', 'tail_digits_eq4'] | 7 | 0 | 1 | 2 | 1641.0 | 40 | 6 | 7288.5 |
| ['clean_prev10_le1', 'hot_top15_ge2', 'repeat_prev1_eq0'] | 7 | 0 | 1 | 2 | 1681.0 | 40 | 5 | 7249.0 |
| ['hot_top15_ge2', 'repeat_prev10_ge3', 'repeat_prev1_eq0'] | 7 | 0 | 1 | 2 | 1681.0 | 40 | 5 | 7249.0 |
| ['entity_groups_ge4', 'hot_top10_ge1', 'repeat_prev1_eq0'] | 7 | 0 | 1 | 2 | 1725.0 | 40 | 3 | 7368.0 |
| ['entity_run_le1', 'hot_top10_ge1', 'repeat_prev1_eq0'] | 7 | 0 | 1 | 2 | 1725.0 | 40 | 3 | 7368.0 |
| ['entity_groups_ge4', 'hot_top15_ge2', 'repeat_prev1_eq0'] | 7 | 0 | 1 | 2 | 1813.0 | 40 | 3 | 8016.0 |
| ['entity_run_le1', 'hot_top15_ge2', 'repeat_prev1_eq0'] | 7 | 0 | 1 | 2 | 1813.0 | 40 | 3 | 8016.0 |
| ['hot_top15_ge2', 'repeat_prev1_eq0', 'tail_digits_eq4'] | 7 | 0 | 1 | 2 | 1953.0 | 40 | 2 | 8234.0 |
| ['clean_prev10_le1', 'entity_groups_ge4', 'hot_top10_ge1'] | 7 | 0 | 1 | 1 | 6924.0 | 40 | 3 | 5320.0 |
| ['clean_prev10_le1', 'entity_run_le1', 'hot_top10_ge1'] | 7 | 0 | 1 | 1 | 6924.0 | 40 | 3 | 5320.0 |
| ['entity_groups_ge4', 'hot_top10_ge1', 'repeat_prev10_ge3'] | 7 | 0 | 1 | 1 | 6924.0 | 40 | 3 | 5320.0 |
| ['entity_run_le1', 'hot_top10_ge1', 'repeat_prev10_ge3'] | 7 | 0 | 1 | 1 | 6924.0 | 40 | 3 | 5320.0 |
| ['repeat_prev4_le1'] | 6 | 0 | 0 | 3 | 1109.0 | 30 | 12 | 6508.5 |
| ['hot_top10_ge1', 'repeat_prev4_le1'] | 6 | 0 | 0 | 3 | 1154.0 | 30 | 4 | 8155.5 |
| ['entity_groups_ge4', 'repeat_prev4_le1'] | 6 | 0 | 0 | 3 | 1168.0 | 30 | 6 | 7804.0 |

## Validation-Safe Best Rules

| rule | validation fake top1 | validation killed | validation top500 | validation median | focus fake top1 | focus median |
|---|---:|---:|---:|---:|---:|---:|
| ['clean_prev10_le1', 'entity_groups_ge4', 'hot_top10_ge2'] | 31 | 0 | 4 | 8336.5 | 6 | 1938.0 |
| ['clean_prev10_le1', 'entity_run_le1', 'hot_top10_ge2'] | 31 | 0 | 4 | 8336.5 | 6 | 1938.0 |
| ['entity_groups_ge4', 'hot_top10_ge2', 'repeat_prev10_ge3'] | 31 | 0 | 4 | 8336.5 | 6 | 1938.0 |
| ['entity_run_le1', 'hot_top10_ge2', 'repeat_prev10_ge3'] | 31 | 0 | 4 | 8336.5 | 6 | 1938.0 |
| ['entity_groups_ge4', 'hot_top10_ge2', 'repeat_prev1_eq0'] | 31 | 0 | 3 | 9173.0 | 6 | 1286.0 |
| ['entity_run_le1', 'hot_top10_ge2', 'repeat_prev1_eq0'] | 31 | 0 | 3 | 9173.0 | 6 | 1286.0 |
| ['hot_top15_ge2', 'repeat_prev4_le1', 'tail_digits_eq4'] | 30 | 0 | 3 | 8369.0 | 6 | 1357.0 |
| ['hot_top15_ge2', 'repeat_prev4_le1'] | 30 | 0 | 3 | 8800.0 | 6 | 1285.0 |
| ['hot_top10_ge1', 'hot_top15_ge2', 'repeat_prev4_le1'] | 30 | 0 | 3 | 9031.5 | 6 | 1291.0 |
| ['clean_prev10_le1', 'hot_top15_ge2', 'repeat_prev4_le1'] | 30 | 0 | 3 | 9191.5 | 6 | 1356.0 |
| ['hot_top15_ge2', 'repeat_prev10_ge3', 'repeat_prev4_le1'] | 30 | 0 | 3 | 9191.5 | 6 | 1356.0 |
| ['entity_groups_ge4', 'hot_top15_ge2', 'repeat_prev4_le1'] | 30 | 0 | 3 | 9202.5 | 6 | 1340.0 |
| ['entity_run_le1', 'hot_top15_ge2', 'repeat_prev4_le1'] | 30 | 0 | 3 | 9202.5 | 6 | 1340.0 |
| ['hot_top15_ge2', 'repeat_prev1_eq0', 'repeat_prev4_le1'] | 30 | 0 | 3 | 9239.5 | 6 | 1402.0 |
| ['hot_top15_ge3', 'repeat_prev1_eq0', 'tail_digits_eq4'] | 28 | 0 | 2 | 7861.0 | 4 | 1469.0 |
| ['hot_top15_ge3', 'tail_digits_eq4'] | 28 | 0 | 2 | 9663.0 | 4 | 3677.0 |
| ['hot_top15_ge2', 'hot_top15_ge3', 'tail_digits_eq4'] | 28 | 0 | 2 | 9663.0 | 4 | 3677.0 |
| ['hot_top10_ge1', 'hot_top15_ge3', 'tail_digits_eq4'] | 28 | 0 | 2 | 9696.0 | 4 | 3688.0 |
| ['entity_groups_ge4', 'hot_top10_ge1', 'hot_top15_ge3'] | 28 | 0 | 2 | 9773.0 | 4 | 3260.0 |
| ['entity_run_le1', 'hot_top10_ge1', 'hot_top15_ge3'] | 28 | 0 | 2 | 9773.0 | 4 | 3260.0 |

## Greedy Focus Steps

| step | rules | focus fake top1 | focus killed | focus top500 | focus median | validation killed | validation median |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | [['hot_top10_ge1', 'repeat_prev1_eq0']] | 7 | 0 | 2 | 1394.0 | 11 | 6307.0 |
| 2 | [['hot_top10_ge1', 'repeat_prev1_eq0'], ['repeat_prev4_le1']] | 7 | 0 | 2 | 718.0 | 20 | 4136.0 |
| 3 | [['hot_top10_ge1', 'repeat_prev1_eq0'], ['repeat_prev4_le1'], ['hot_top15_ge2', 'repeat_prev1_eq0']] | 7 | 0 | 2 | 691.0 | 21 | 3927.0 |
