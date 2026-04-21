# Front4 Iterative Blocker Sweeper

- created_at: 2026-04-20T23:01:19
- candidate_id: clean_release_adjusted
- score_mode: direct_front4
- atom_count: 127
- rule_count: 341503
- stopped_reason: no_improving_rule_found
- baseline: {'issue_count': 7, 'top1': 0, 'top10': 0, 'top50': 0, 'top100': 0, 'top500': 1, 'top1000': 3, 'top2000': 4, 'top5000': 6, 'median_rank': 1734.0, 'avg_rank': 3985.714, 'best_rank': 261, 'worst_rank': 16671}
- final: {'issue_count': 7, 'top1': 6, 'top10': 7, 'top50': 7, 'top100': 7, 'top500': 7, 'top1000': 7, 'top2000': 7, 'top5000': 7, 'median_rank': 1.0, 'avg_rank': 1.286, 'best_rank': 1, 'worst_rank': 3}

## Steps

| step | rule | top1 | top10 | top50 | top100 | top500 | median | worst | fake_top1_killed |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | ['hot_top10_ge1', 'repeat_prev10_ge3', 'repeat_prev2_le1'] | 0 | 0 | 1 | 1 | 3 | 1294.0 | 16823 | 7 |
| 2 | ['high_count_ge1', 'hot_top10_ge1'] | 0 | 0 | 1 | 2 | 2 | 3001.0 | 9357 | 7 |
| 3 | ['repeat_prev4_le1'] | 0 | 1 | 2 | 2 | 3 | 2263.0 | 5090 | 7 |
| 4 | ['repeat_prev1_eq0', 'span_le24'] | 1 | 1 | 2 | 2 | 3 | 1660.0 | 3272 | 7 |
| 5 | ['high_count_ge1', 'repeat_prev10_eq3', 'repeat_prev2_ge1'] | 1 | 2 | 2 | 3 | 3 | 998.0 | 2007 | 7 |
| 6 | ['cold_30plus_eq0', 'entity_run_le1', 'repeat_prev2_ge1'] | 1 | 2 | 3 | 3 | 3 | 556.0 | 1079 | 7 |
| 7 | ['repeat_prev1_ge1', 'repeat_prev2_eq2', 'worst_rank_ge30'] | 2 | 2 | 3 | 3 | 4 | 431.0 | 777 | 7 |
| 8 | ['repeat_prev4_eq2', 'tail_groups_eq2'] | 2 | 3 | 3 | 3 | 7 | 275.0 | 486 | 7 |
| 9 | ['min_num_le3', 'repeat_prev10_ge3', 'tail_digits_eq4'] | 2 | 3 | 3 | 3 | 7 | 115.0 | 342 | 7 |
| 10 | ['min_num_ge6', 'sum_ge75'] | 2 | 3 | 4 | 4 | 7 | 48.0 | 268 | 7 |
| 11 | ['tail_digits_eq4', 'worst_rank_le24'] | 3 | 3 | 4 | 4 | 7 | 40.0 | 209 | 7 |
| 12 | ['avg_rank_ge20', 'repeat_prev2_le1', 'sum_le85'] | 3 | 3 | 4 | 6 | 7 | 29.0 | 142 | 7 |
| 13 | ['min_num_le5', 'odd_count_ge3', 'repeat_prev10_ge3'] | 3 | 3 | 5 | 6 | 7 | 21.0 | 127 | 7 |
| 14 | ['hot_top15_ge1', 'repeat_prev2_le1', 'same_tail_extra_ge1'] | 3 | 4 | 6 | 7 | 7 | 9.0 | 93 | 7 |
| 15 | ['min_gap_eq1', 'repeat_prev10_eq3'] | 3 | 4 | 6 | 7 | 7 | 7.0 | 59 | 7 |
| 16 | ['odd_count_le1', 'sum_le85'] | 3 | 4 | 7 | 7 | 7 | 4.0 | 38 | 7 |
| 17 | ['cold_25plus_ge2', 'tail_run_eq2'] | 3 | 4 | 7 | 7 | 7 | 3.0 | 30 | 7 |
| 18 | ['cold_30plus_eq0', 'min_num_le3', 'worst_rank_ge25'] | 4 | 4 | 7 | 7 | 7 | 1.0 | 29 | 7 |
| 19 | ['hot_top15_ge3', 'span_le16', 'worst_rank_ge30'] | 4 | 5 | 7 | 7 | 7 | 1.0 | 26 | 7 |
| 20 | ['low_count_ge3', 'repeat_prev10_ge3'] | 4 | 5 | 7 | 7 | 7 | 1.0 | 20 | 7 |
| 21 | ['min_num_ge6', 'repeat_prev4_ge3'] | 4 | 6 | 7 | 7 | 7 | 1.0 | 17 | 7 |
| 22 | ['hot_top15_ge1', 'max_num_ge33'] | 4 | 6 | 7 | 7 | 7 | 1.0 | 12 | 7 |
| 23 | ['avg_rank_le12', 'span_le14'] | 4 | 7 | 7 | 7 | 7 | 1.0 | 9 | 7 |
| 24 | ['repeat_prev10_ge3', 'repeat_prev2_le1', 'sum_le75'] | 4 | 7 | 7 | 7 | 7 | 1.0 | 7 | 7 |
| 25 | ['sum_le85', 'tail_digits_eq3', 'worst_rank_ge25'] | 4 | 7 | 7 | 7 | 7 | 1.0 | 5 | 7 |
| 26 | ['repeat_prev2_eq0', 'worst_rank_ge30'] | 4 | 7 | 7 | 7 | 7 | 1.0 | 4 | 7 |
| 27 | ['max_gap_ge22'] | 4 | 7 | 7 | 7 | 7 | 1.0 | 4 | 7 |
| 28 | ['min_num_ge12'] | 5 | 7 | 7 | 7 | 7 | 1.0 | 4 | 7 |
| 29 | ['hot_top10_eq4'] | 5 | 7 | 7 | 7 | 7 | 1.0 | 3 | 7 |
| 30 | ['span_ge27', 'sum_le65'] | 6 | 7 | 7 | 7 | 7 | 1.0 | 3 | 7 |

## Final Issue Ranks

| issue | before | after | truth_front | original_best_true_front4 | after_best_true_front4 | fake_top1_killed |
|---|---:|---:|---|---|---|---:|
| 26002 | 702 | 3 | [4, 8, 15, 20, 31] | [4, 8, 15, 31] | [4, 15, 20, 31] | True |
| 26003 | 4179 | 1 | [2, 9, 11, 15, 16] | [9, 11, 15, 16] | [9, 11, 15, 16] | True |
| 26004 | 261 | 1 | [5, 18, 23, 25, 32] | [5, 18, 23, 32] | [5, 18, 23, 32] | True |
| 26006 | 869 | 1 | [5, 12, 18, 23, 35] | [5, 12, 18, 23] | [5, 12, 18, 23] | True |
| 26010 | 16671 | 1 | [2, 3, 13, 18, 26] | [2, 13, 18, 26] | [2, 3, 13, 18] | True |
| 26030 | 3484 | 1 | [2, 13, 22, 28, 34] | [2, 13, 22, 28] | [2, 22, 28, 34] | True |
| 26033 | 1734 | 1 | [3, 5, 7, 9, 18] | [3, 5, 9, 18] | [3, 5, 7, 18] | True |
