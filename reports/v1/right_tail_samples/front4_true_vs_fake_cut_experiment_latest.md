# Front4 True-vs-Fake Cut Experiment

- created_at: 2026-04-20T21:00:01
- candidate_id: clean_release_adjusted
- score_mode: direct_front4
- scope: pure front4 only; no fifth number, no back-zone pair.
- front4_space_count: 52360
- train_phase: 2025
- validation_phase: 2026

## Rank Summary

- combined: {'issue_count': 190, 'top1': 0, 'top10': 0, 'top50': 0, 'top100': 1, 'top500': 6, 'top1000': 11, 'top2000': 22, 'top5000': 56, 'median_rank': 10359.0, 'avg_rank': 13531.805, 'best_rank': 67, 'worst_rank': 49593}
- train: {'issue_count': 150, 'top1': 0, 'top10': 0, 'top50': 0, 'top100': 1, 'top500': 4, 'top1000': 7, 'top2000': 15, 'top5000': 42, 'median_rank': 10453.5, 'avg_rank': 13866.487, 'best_rank': 67, 'worst_rank': 47661}
- validation: {'issue_count': 40, 'top1': 0, 'top10': 0, 'top50': 0, 'top100': 0, 'top500': 2, 'top1000': 4, 'top2000': 7, 'top5000': 14, 'median_rank': 8941.5, 'avg_rank': 12276.75, 'best_rank': 261, 'worst_rank': 49593}
- focus_right_tail_2026: {'issue_count': 7, 'top1': 0, 'top10': 0, 'top50': 0, 'top100': 0, 'top500': 1, 'top1000': 3, 'top2000': 4, 'top5000': 6, 'median_rank': 1734.0, 'avg_rank': 3985.714, 'best_rank': 261, 'worst_rank': 16671}

## Period Summary

| period | issues | top1 | top10 | top100 | top500 | top1000 | top2000 | top5000 | median | avg | worst |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2025 | 150 | 0 | 0 | 1 | 4 | 7 | 15 | 42 | 10453.5 | 13866.487 | 47661 |
| 2026 | 40 | 0 | 0 | 0 | 2 | 4 | 7 | 14 | 8941.5 | 12276.75 | 49593 |

## Focus Right-Tail Rows

| issue | rank | truth_front | best_true_front4 | score | blocker_count | true_features | top_blockers |
|---|---:|---|---|---:|---:|---|---|
| 26002 | 702 | [4, 8, 15, 20, 31] | [4, 8, 15, 31] | -8.545172 | 701 | {'sum': 58, 'span': 27, 'odd_count': 2, 'low_count': 2, 'mid_count': 1, 'high_count': 1, 'tail_digit_count': 4, 'tail_run_len': 2, 'tail_group_count': 3, 'entity_run_len': 1, 'entity_group_count': 4, 'repeat_prev1': 0, 'repeat_prev4': 3, 'repeat_prev10': 3, 'hot_top10_count': 1, 'hot_top15_count': 2, 'cold_25plus_count': 0, 'worst_number_rank': 23} | [{'front4': [5, 8, 14, 29], 'features': {'tail_run_len': 2, 'tail_group_count': 2, 'entity_run_len': 1, 'sum': 56, 'span': 24, 'hot_top10_count': 3}}, {'front4': [8, 14, 21, 29], 'features': {'tail_run_len': 2, 'tail_group_count': 3, 'entity_run_len': 1, 'sum': 72, 'span': 21, 'hot_top10_count': 3}}, {'front4': [8, 14, 18, 29], 'features': {'tail_run_len': 2, 'tail_group_count': 2, 'entity_run_len': 1, 'sum': 69, 'span': 21, 'hot_top10_count': 3}}] |
| 26003 | 4179 | [2, 9, 11, 15, 16] | [9, 11, 15, 16] | -9.927074 | 4178 | {'sum': 51, 'span': 7, 'odd_count': 3, 'low_count': 2, 'mid_count': 2, 'high_count': 0, 'tail_digit_count': 4, 'tail_run_len': 2, 'tail_group_count': 3, 'entity_run_len': 2, 'entity_group_count': 3, 'repeat_prev1': 1, 'repeat_prev4': 2, 'repeat_prev10': 4, 'hot_top10_count': 2, 'hot_top15_count': 3, 'cold_25plus_count': 1, 'worst_number_rank': 25} | [{'front4': [3, 12, 27, 29], 'features': {'tail_run_len': 2, 'tail_group_count': 3, 'entity_run_len': 1, 'sum': 71, 'span': 26, 'hot_top10_count': 2}}, {'front4': [3, 7, 12, 29], 'features': {'tail_run_len': 2, 'tail_group_count': 3, 'entity_run_len': 1, 'sum': 51, 'span': 26, 'hot_top10_count': 2}}, {'front4': [3, 9, 12, 27], 'features': {'tail_run_len': 2, 'tail_group_count': 3, 'entity_run_len': 1, 'sum': 51, 'span': 24, 'hot_top10_count': 2}}] |
| 26004 | 261 | [5, 18, 23, 25, 32] | [5, 18, 23, 32] | -7.908543 | 260 | {'sum': 78, 'span': 27, 'odd_count': 2, 'low_count': 1, 'mid_count': 2, 'high_count': 1, 'tail_digit_count': 4, 'tail_run_len': 2, 'tail_group_count': 3, 'entity_run_len': 1, 'entity_group_count': 4, 'repeat_prev1': 0, 'repeat_prev4': 2, 'repeat_prev10': 3, 'hot_top10_count': 0, 'hot_top15_count': 1, 'cold_25plus_count': 1, 'worst_number_rank': 25} | [{'front4': [3, 22, 27, 29], 'features': {'tail_run_len': 2, 'tail_group_count': 3, 'entity_run_len': 1, 'sum': 81, 'span': 26, 'hot_top10_count': 2}}, {'front4': [3, 7, 22, 29], 'features': {'tail_run_len': 2, 'tail_group_count': 3, 'entity_run_len': 1, 'sum': 61, 'span': 26, 'hot_top10_count': 2}}, {'front4': [3, 8, 14, 29], 'features': {'tail_run_len': 2, 'tail_group_count': 2, 'entity_run_len': 1, 'sum': 54, 'span': 26, 'hot_top10_count': 4}}] |
| 26006 | 869 | [5, 12, 18, 23, 35] | [5, 12, 18, 23] | -8.502101 | 868 | {'sum': 58, 'span': 18, 'odd_count': 2, 'low_count': 2, 'mid_count': 2, 'high_count': 0, 'tail_digit_count': 4, 'tail_run_len': 2, 'tail_group_count': 3, 'entity_run_len': 1, 'entity_group_count': 4, 'repeat_prev1': 1, 'repeat_prev4': 3, 'repeat_prev10': 3, 'hot_top10_count': 1, 'hot_top15_count': 3, 'cold_25plus_count': 1, 'worst_number_rank': 31} | [{'front4': [3, 12, 15, 28], 'features': {'tail_run_len': 2, 'tail_group_count': 3, 'entity_run_len': 1, 'sum': 58, 'span': 25, 'hot_top10_count': 2}}, {'front4': [3, 5, 12, 28], 'features': {'tail_run_len': 2, 'tail_group_count': 3, 'entity_run_len': 1, 'sum': 48, 'span': 25, 'hot_top10_count': 1}}, {'front4': [3, 8, 12, 15], 'features': {'tail_run_len': 2, 'tail_group_count': 3, 'entity_run_len': 1, 'sum': 38, 'span': 12, 'hot_top10_count': 3}}] |
| 26010 | 16671 | [2, 3, 13, 18, 26] | [2, 13, 18, 26] | -11.285709 | 16670 | {'sum': 59, 'span': 24, 'odd_count': 1, 'low_count': 1, 'mid_count': 2, 'high_count': 1, 'tail_digit_count': 4, 'tail_run_len': 2, 'tail_group_count': 3, 'entity_run_len': 1, 'entity_group_count': 4, 'repeat_prev1': 1, 'repeat_prev4': 3, 'repeat_prev10': 4, 'hot_top10_count': 2, 'hot_top15_count': 3, 'cold_25plus_count': 0, 'worst_number_rank': 19} | [{'front4': [3, 8, 15, 22], 'features': {'tail_run_len': 2, 'tail_group_count': 3, 'entity_run_len': 1, 'sum': 48, 'span': 19, 'hot_top10_count': 2}}, {'front4': [3, 8, 22, 35], 'features': {'tail_run_len': 2, 'tail_group_count': 3, 'entity_run_len': 1, 'sum': 68, 'span': 32, 'hot_top10_count': 2}}, {'front4': [3, 8, 22, 25], 'features': {'tail_run_len': 2, 'tail_group_count': 3, 'entity_run_len': 1, 'sum': 58, 'span': 22, 'hot_top10_count': 2}}] |
| 26030 | 3484 | [2, 13, 22, 28, 34] | [2, 13, 22, 28] | -10.223979 | 3483 | {'sum': 65, 'span': 26, 'odd_count': 1, 'low_count': 1, 'mid_count': 2, 'high_count': 1, 'tail_digit_count': 3, 'tail_run_len': 2, 'tail_group_count': 2, 'entity_run_len': 1, 'entity_group_count': 4, 'repeat_prev1': 0, 'repeat_prev4': 1, 'repeat_prev10': 3, 'hot_top10_count': 1, 'hot_top15_count': 1, 'cold_25plus_count': 1, 'worst_number_rank': 25} | [{'front4': [2, 13, 15, 18], 'features': {'tail_run_len': 2, 'tail_group_count': 3, 'entity_run_len': 1, 'sum': 48, 'span': 16, 'hot_top10_count': 1}}, {'front4': [4, 9, 13, 18], 'features': {'tail_run_len': 2, 'tail_group_count': 2, 'entity_run_len': 1, 'sum': 44, 'span': 14, 'hot_top10_count': 3}}, {'front4': [2, 8, 13, 15], 'features': {'tail_run_len': 2, 'tail_group_count': 3, 'entity_run_len': 1, 'sum': 38, 'span': 13, 'hot_top10_count': 1}}] |
| 26033 | 1734 | [3, 5, 7, 9, 18] | [3, 5, 9, 18] | -9.52541 | 1733 | {'sum': 35, 'span': 15, 'odd_count': 3, 'low_count': 3, 'mid_count': 1, 'high_count': 0, 'tail_digit_count': 4, 'tail_run_len': 2, 'tail_group_count': 3, 'entity_run_len': 1, 'entity_group_count': 4, 'repeat_prev1': 1, 'repeat_prev4': 2, 'repeat_prev10': 3, 'hot_top10_count': 3, 'hot_top15_count': 3, 'cold_25plus_count': 0, 'worst_number_rank': 16} | [{'front4': [5, 8, 12, 23], 'features': {'tail_run_len': 2, 'tail_group_count': 3, 'entity_run_len': 1, 'sum': 48, 'span': 18, 'hot_top10_count': 2}}, {'front4': [5, 12, 23, 28], 'features': {'tail_run_len': 2, 'tail_group_count': 3, 'entity_run_len': 1, 'sum': 68, 'span': 23, 'hot_top10_count': 2}}, {'front4': [8, 12, 15, 23], 'features': {'tail_run_len': 2, 'tail_group_count': 3, 'entity_run_len': 1, 'sum': 58, 'span': 15, 'hot_top10_count': 1}}] |

## Top Train-Safe Single Cuts

| cut | train killed | train top1 | train top10 | train gain | validation killed | validation top1 | validation top10 | validation gain | focus top1 | focus top10 | focus gain |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| tail_run_ge3 | 0 | 0 | 0 | 126705 | 0 | 0 | 0 | 57949 | 0 | 0 | 3641 |
| hot10_ge2__rep4_le1 | 0 | 0 | 0 | 81502 | 0 | 0 | 0 | 14951 | 0 | 0 | 4868 |
| same_tail_extra_ge2 | 0 | 0 | 0 | 27090 | 0 | 0 | 0 | 8490 | 0 | 0 | 127 |
| tail_digits_le2 | 0 | 0 | 0 | 27090 | 0 | 0 | 0 | 8490 | 0 | 0 | 127 |
| tail_groups_le1 | 0 | 0 | 0 | 25165 | 0 | 0 | 0 | 12402 | 0 | 0 | 253 |
| hot15_ge3__cold25_eq0__rep4_le1 | 0 | 0 | 0 | 24463 | 0 | 0 | 0 | 9698 | 0 | 0 | 1285 |
| hot15_ge3__worst_le24__rep4_le1 | 0 | 0 | 0 | 24463 | 0 | 0 | 0 | 9698 | 0 | 0 | 1285 |
| adjacent_pairs_ge2 | 0 | 0 | 0 | 4213 | 0 | 0 | 0 | -2187 | 0 | 0 | 22 |
| entity_run_ge3 | 0 | 0 | 0 | 594 | 0 | 0 | 0 | 426 | 0 | 0 | 0 |
| hot10_ge2__cold25_eq0__rep4_le1 | 0 | 0 | 0 | 393 | 0 | 0 | 0 | 11114 | 0 | 0 | 1596 |
| hot10_ge2__worst_le24__rep4_le1 | 0 | 0 | 0 | 393 | 0 | 0 | 0 | 11114 | 0 | 0 | 1596 |
| entity_groups_le1 | 0 | 0 | 0 | 5 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| clean_prev10_eq4 | 0 | 0 | 0 | -3505 | 0 | 0 | 0 | 149 | 0 | 0 | 0 |

## Top Focus-Safe Single Cuts (Diagnostic Only)

| cut | focus killed | focus top1 | focus top10 | focus gain | focus after median | focus after top1000 | all killed | all gain | all after median |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| hot10_ge2__rep4_le1 | 0 | 0 | 0 | 4868 | 1445.0 | 3 | 0 | 96453 | 10475.5 |
| max_gap_ge18 | 0 | 0 | 0 | 4467 | 1510.0 | 3 | 6 | 231620 | 9254.0 |
| tail_run_ge3 | 0 | 0 | 0 | 3641 | 1423.0 | 3 | 0 | 184654 | 10181.0 |
| span_ge30 | 0 | 0 | 0 | 3385 | 1541.0 | 3 | 2 | 215046 | 9103.0 |
| min_gap_eq1 | 0 | 0 | 0 | 3328 | 1611.0 | 3 | 11 | 192370 | 9410.0 |
| same_tail_extra_ge1 | 0 | 0 | 0 | 2672 | 1446.0 | 3 | 15 | 506398 | 8527.0 |
| hot15_ge3__rep4_le1 | 0 | 0 | 0 | 2568 | 1599.0 | 3 | 1 | 72049 | 11222.0 |
| sum_ge95 | 0 | 0 | 0 | 2467 | 1575.0 | 3 | 7 | 183059 | 9204.0 |
| mid_count_ge3 | 0 | 0 | 0 | 2277 | 1559.0 | 3 | 5 | 161002 | 9882.0 |
| hot10_ge2__cold25_eq0__rep4_le1 | 0 | 0 | 0 | 1596 | 1606.0 | 3 | 0 | 11507 | 10846.5 |
| hot10_ge2__worst_le24__rep4_le1 | 0 | 0 | 0 | 1596 | 1606.0 | 3 | 0 | 11507 | 10846.5 |
| span_le12 | 0 | 0 | 0 | 1550 | 1600.0 | 3 | 6 | 166104 | 9392.0 |
| high_count_ge3 | 0 | 0 | 0 | 1534 | 1678.0 | 3 | 7 | 104615 | 9341.0 |
| max_gap_ge22 | 0 | 0 | 0 | 1343 | 1683.0 | 3 | 2 | 33841 | 10237.5 |
| odd_count_0_or_4 | 0 | 0 | 0 | 1317 | 1596.0 | 3 | 5 | 116711 | 9836.0 |

## Greedy Train-Safe Cut Steps

| step | cuts | train killed | train top1 | train top10 | validation killed | validation top1 | validation top10 | focus top1 | focus top10 | focus median |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | ['tail_run_ge3'] | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1423.0 |
| 2 | ['tail_run_ge3', 'hot10_ge2__rep4_le1'] | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1161.0 |
| 3 | ['tail_run_ge3', 'hot10_ge2__rep4_le1', 'tail_digits_le2'] | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1161.0 |
| 4 | ['tail_run_ge3', 'hot10_ge2__rep4_le1', 'tail_digits_le2', 'hot15_ge3__worst_le24__rep4_le1'] | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1149.0 |

## Greedy Focus-Oracle Cut Steps (Diagnostic Only)

| step | cuts | focus killed | focus top1 | focus top10 | focus gain | focus after median | focus after top1000 | all killed | all after median |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | ['hot10_ge2__rep4_le1'] | 0 | 0 | 0 | 4868 | 1445.0 | 3 | 0 | 10475.5 |
| 2 | ['hot10_ge2__rep4_le1', 'max_gap_ge18'] | 0 | 0 | 0 | 8695 | 1239.0 | 3 | 6 | 9579.0 |
| 3 | ['hot10_ge2__rep4_le1', 'max_gap_ge18', 'tail_run_ge3'] | 0 | 0 | 0 | 11108 | 991.0 | 4 | 9 | 8495.0 |
| 4 | ['hot10_ge2__rep4_le1', 'max_gap_ge18', 'tail_run_ge3', 'sum_ge95'] | 0 | 0 | 0 | 12958 | 874.0 | 4 | 19 | 7945.0 |

## Feature Contrast: Focus Right-Tail True Best vs Top Blockers

- cold_25plus_count: {'true_mean': 0.571, 'blocker_mean': 0.286, 'true_median': 1.0, 'blocker_median': 0.0}
- entity_group_count: {'true_mean': 3.857, 'blocker_mean': 4.0, 'true_median': 4.0, 'blocker_median': 4.0}
- entity_run_len: {'true_mean': 1.143, 'blocker_mean': 1.0, 'true_median': 1.0, 'blocker_median': 1.0}
- high_count: {'true_mean': 0.571, 'blocker_mean': 0.929, 'true_median': 1.0, 'blocker_median': 1.0}
- hot_top10_count: {'true_mean': 1.429, 'blocker_mean': 1.9, 'true_median': 1.0, 'blocker_median': 2.0}
- hot_top15_count: {'true_mean': 2.286, 'blocker_mean': 2.5, 'true_median': 3.0, 'blocker_median': 2.0}
- low_count: {'true_mean': 1.714, 'blocker_mean': 1.671, 'true_median': 2.0, 'blocker_median': 2.0}
- mid_count: {'true_mean': 1.714, 'blocker_mean': 1.4, 'true_median': 2.0, 'blocker_median': 1.0}
- odd_count: {'true_mean': 2.0, 'blocker_mean': 2.214, 'true_median': 2.0, 'blocker_median': 2.0}
- repeat_prev1: {'true_mean': 0.571, 'blocker_mean': 0.029, 'true_median': 1.0, 'blocker_median': 0.0}
- repeat_prev10: {'true_mean': 3.286, 'blocker_mean': 3.086, 'true_median': 3.0, 'blocker_median': 3.0}
- repeat_prev4: {'true_mean': 2.286, 'blocker_mean': 1.357, 'true_median': 2.0, 'blocker_median': 1.0}
- span: {'true_mean': 20.571, 'blocker_mean': 21.814, 'true_median': 24.0, 'blocker_median': 23.0}
- sum: {'true_mean': 57.714, 'blocker_mean': 62.614, 'true_median': 58.0, 'blocker_median': 63.0}
- tail_digit_count: {'true_mean': 3.857, 'blocker_mean': 3.986, 'true_median': 4.0, 'blocker_median': 4.0}
- tail_group_count: {'true_mean': 2.857, 'blocker_mean': 2.886, 'true_median': 3.0, 'blocker_median': 3.0}
- tail_run_len: {'true_mean': 2.0, 'blocker_mean': 2.0, 'true_median': 2.0, 'blocker_median': 2.0}
- worst_number_rank: {'true_mean': 23.429, 'blocker_mean': 22.414, 'true_median': 25.0, 'blocker_median': 22.5}
