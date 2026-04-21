# Right-Tail Structure Exhaustive Miner

- created_at: 2026-04-21T14:57:46
- source_file: E:\911\data\raw\dlt_clean_20260420_26041_merged.json
- source_hash: 791d644c175874820b930fdb7db4055911723dae372fc2ae436578d17a323364
- train_period: {'phase': 'train_2025_structure_triples_multiboard', 'start': '2025-01-01', 'end': '2025-12-31'}
- topk_levels: [1, 5, 20, 100, 500]
- max_terms: 3
- atom_count: 232
- structure_sample_count: 417933
- positive_structure_count: 41
- positive_issue_count: 28
- score_device: gpu

## Scope

- Sample is one front4 skeleton that appeared inside the exact pre-draw candidate pool.
- Positive label means the skeleton is one of the actual draw front4 skeletons.
- No post-draw fields are used as rule atoms; draw result is used only for labels.
- Rule counts are exact over all candidate-pool skeletons in scope.

## Top Structure Rules

| rank | terms | rule | precision | recall | f1 | lift | predicted | tp | fp |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3 | base_max_num_le18 AND base_odd_count_le1 AND base_repeat_prev10_le1 | 0.047619 | 0.02439 | 0.032258 | 485.404181 | 21 | 1 | 20 |
| 2 | 3 | base_max_num_le18 AND base_repeat_prev10_le1 AND base_span_le12 | 0.047619 | 0.02439 | 0.032258 | 485.404181 | 21 | 1 | 20 |
| 3 | 3 | base_max_num_le18 AND base_repeat_prev10_le1 AND base_sum_le45 | 0.047619 | 0.02439 | 0.032258 | 485.404181 | 21 | 1 | 20 |
| 4 | 3 | base_repeat_prev10_le1 AND base_span_le12 AND base_sum_le55 | 0.047619 | 0.02439 | 0.032258 | 485.404181 | 21 | 1 | 20 |
| 5 | 3 | base_repeat_prev10_le1 AND base_span_le12 AND line_has_entity_structure_first | 0.047619 | 0.02439 | 0.032258 | 485.404181 | 21 | 1 | 20 |
| 6 | 3 | base_repeat_prev10_le1 AND base_span_le12 AND pool_best_rank_le100 | 0.047619 | 0.02439 | 0.032258 | 485.404181 | 21 | 1 | 20 |
| 7 | 3 | base_repeat_prev10_le1 AND base_span_le12 AND pool_rank_le100_occ_ge1 | 0.047619 | 0.02439 | 0.032258 | 485.404181 | 21 | 1 | 20 |
| 8 | 3 | base_repeat_prev10_le1 AND base_sum_le45 AND base_tail_digits_eq3 | 0.047619 | 0.02439 | 0.032258 | 485.404181 | 21 | 1 | 20 |
| 9 | 3 | base_repeat_prev10_le1 AND base_sum_le55 AND pool_rank_le100_occ_ge2 | 0.047619 | 0.02439 | 0.032258 | 485.404181 | 21 | 1 | 20 |
| 10 | 3 | base_high_count_eq0 AND base_repeat_prev10_le1 AND pool_lines_ge4 | 0.045455 | 0.02439 | 0.031746 | 463.340355 | 22 | 1 | 21 |
| 11 | 3 | base_max_num_le24 AND base_repeat_prev10_le1 AND pool_lines_ge4 | 0.045455 | 0.02439 | 0.031746 | 463.340355 | 22 | 1 | 21 |
| 12 | 3 | base_repeat_prev10_le1 AND base_same_tail_extra_ge1 AND base_sum_le45 | 0.045455 | 0.02439 | 0.031746 | 463.340355 | 22 | 1 | 21 |
| 13 | 3 | base_cold_30plus_ge1 AND base_repeat_prev10_le1 AND pool_rank_le100_occ_ge2 | 0.043478 | 0.02439 | 0.03125 | 443.195122 | 23 | 1 | 22 |
| 14 | 3 | base_max_num_le18 AND base_repeat_prev10_le1 AND base_repeat_prev2_ge1 | 0.043478 | 0.02439 | 0.03125 | 443.195122 | 23 | 1 | 22 |
| 15 | 3 | base_repeat_prev10_le1 AND base_worst_rank_ge30 AND pool_rank_le100_occ_ge2 | 0.043478 | 0.02439 | 0.03125 | 443.195122 | 23 | 1 | 22 |
| 16 | 3 | base_repeat_prev10_le1 AND base_span_le12 AND line_has_back_singleton_adjusted | 0.041667 | 0.02439 | 0.030769 | 424.728659 | 24 | 1 | 23 |
| 17 | 3 | base_repeat_prev10_le1 AND base_span_le16 AND base_sum_le45 | 0.041667 | 0.02439 | 0.030769 | 424.728659 | 24 | 1 | 23 |
| 18 | 3 | base_repeat_prev10_le1 AND base_sum_le55 AND pool_lines_ge4 | 0.041667 | 0.02439 | 0.030769 | 424.728659 | 24 | 1 | 23 |
| 19 | 3 | base_high_count_eq0 AND base_repeat_prev10_le1 AND pool_rank_le100_occ_ge2 | 0.04 | 0.02439 | 0.030303 | 407.739512 | 25 | 1 | 24 |
| 20 | 3 | base_max_num_le18 AND base_repeat_prev10_le1 AND line_has_repeat_safe | 0.04 | 0.02439 | 0.030303 | 407.739512 | 25 | 1 | 24 |
| 21 | 3 | base_max_num_le24 AND base_repeat_prev10_le1 AND pool_rank_le100_occ_ge2 | 0.04 | 0.02439 | 0.030303 | 407.739512 | 25 | 1 | 24 |
| 22 | 3 | base_cold_30plus_ge1 AND base_repeat_prev10_le1 AND base_sum_le45 | 0.038462 | 0.02439 | 0.029851 | 392.057223 | 26 | 1 | 25 |
| 23 | 3 | base_max_num_le18 AND base_repeat_prev10_le1 AND base_repeat_prev1_eq0 | 0.038462 | 0.02439 | 0.029851 | 392.057223 | 26 | 1 | 25 |
| 24 | 3 | base_repeat_prev10_le1 AND base_sum_le45 AND base_worst_rank_ge30 | 0.038462 | 0.02439 | 0.029851 | 392.057223 | 26 | 1 | 25 |
| 25 | 3 | base_best_rank_le5 AND base_max_num_le18 AND base_repeat_prev10_le1 | 0.037037 | 0.02439 | 0.029412 | 377.536585 | 27 | 1 | 26 |
| 26 | 3 | base_max_num_le18 AND base_repeat_prev10_le1 AND base_tail_groups_eq3 | 0.037037 | 0.02439 | 0.029412 | 377.536585 | 27 | 1 | 26 |
| 27 | 3 | base_cold_30plus_ge1 AND base_repeat_prev10_le1 AND base_span_le12 | 0.035714 | 0.02439 | 0.028986 | 364.053136 | 28 | 1 | 27 |
| 28 | 3 | base_low_count_ge3 AND base_odd_count_le1 AND base_repeat_prev10_le1 | 0.035714 | 0.02439 | 0.028986 | 364.053136 | 28 | 1 | 27 |
| 29 | 3 | base_low_count_ge3 AND base_repeat_prev10_le1 AND pool_occ_ge3 | 0.035714 | 0.02439 | 0.028986 | 364.053136 | 28 | 1 | 27 |
| 30 | 3 | base_low_count_ge3 AND base_repeat_prev10_le1 AND pool_rank_le500_occ_ge3 | 0.035714 | 0.02439 | 0.028986 | 364.053136 | 28 | 1 | 27 |

## Top F1 Rules

| rank | terms | rule | precision | recall | f1 | predicted | tp | fp |
|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | 3 | base_max_num_le18 AND base_odd_count_le1 AND base_repeat_prev10_le1 | 0.047619 | 0.02439 | 0.032258 | 21 | 1 | 20 |
| 2 | 3 | base_max_num_le18 AND base_repeat_prev10_le1 AND base_span_le12 | 0.047619 | 0.02439 | 0.032258 | 21 | 1 | 20 |
| 3 | 3 | base_max_num_le18 AND base_repeat_prev10_le1 AND base_sum_le45 | 0.047619 | 0.02439 | 0.032258 | 21 | 1 | 20 |
| 4 | 3 | base_repeat_prev10_le1 AND base_span_le12 AND base_sum_le55 | 0.047619 | 0.02439 | 0.032258 | 21 | 1 | 20 |
| 5 | 3 | base_repeat_prev10_le1 AND base_span_le12 AND line_has_entity_structure_first | 0.047619 | 0.02439 | 0.032258 | 21 | 1 | 20 |
| 6 | 3 | base_repeat_prev10_le1 AND base_span_le12 AND pool_best_rank_le100 | 0.047619 | 0.02439 | 0.032258 | 21 | 1 | 20 |
| 7 | 3 | base_repeat_prev10_le1 AND base_span_le12 AND pool_rank_le100_occ_ge1 | 0.047619 | 0.02439 | 0.032258 | 21 | 1 | 20 |
| 8 | 3 | base_repeat_prev10_le1 AND base_sum_le45 AND base_tail_digits_eq3 | 0.047619 | 0.02439 | 0.032258 | 21 | 1 | 20 |
| 9 | 3 | base_repeat_prev10_le1 AND base_sum_le55 AND pool_rank_le100_occ_ge2 | 0.047619 | 0.02439 | 0.032258 | 21 | 1 | 20 |
| 10 | 3 | base_high_count_eq0 AND base_repeat_prev10_le1 AND pool_lines_ge4 | 0.045455 | 0.02439 | 0.031746 | 22 | 1 | 21 |

## Top Recall Rules

| rank | terms | rule | precision | recall | f1 | predicted | tp | fp |
|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | 2 | base_best_rank_le10 AND pool_same_pair_share_ge0p25 | 0.0001 | 1.0 | 0.0002 | 410074 | 41 | 410033 |
| 2 | 2 | base_hot_top10_ge1 AND pool_same_pair_share_ge0p25 | 0.0001 | 1.0 | 0.0002 | 410074 | 41 | 410033 |
| 3 | 3 | base_best_rank_le10 AND base_hot_top10_ge1 AND pool_same_pair_share_ge0p25 | 0.0001 | 1.0 | 0.0002 | 410074 | 41 | 410033 |
| 4 | 3 | base_best_rank_le10 AND base_hot_top15_ge1 AND pool_same_pair_share_ge0p25 | 0.0001 | 1.0 | 0.0002 | 410074 | 41 | 410033 |
| 5 | 3 | base_best_rank_le10 AND pool_back_num_distinct_ge2 AND pool_same_pair_share_ge0p25 | 0.0001 | 1.0 | 0.0002 | 410074 | 41 | 410033 |
| 6 | 3 | base_best_rank_le10 AND pool_best_rank_le500 AND pool_same_pair_share_ge0p25 | 0.0001 | 1.0 | 0.0002 | 410074 | 41 | 410033 |
| 7 | 3 | base_best_rank_le10 AND pool_fifth_distinct_ge1 AND pool_same_pair_share_ge0p25 | 0.0001 | 1.0 | 0.0002 | 410074 | 41 | 410033 |
| 8 | 3 | base_best_rank_le10 AND pool_lines_ge1 AND pool_same_pair_share_ge0p25 | 0.0001 | 1.0 | 0.0002 | 410074 | 41 | 410033 |
| 9 | 3 | base_best_rank_le10 AND pool_occ_ge1 AND pool_same_pair_share_ge0p25 | 0.0001 | 1.0 | 0.0002 | 410074 | 41 | 410033 |
| 10 | 3 | base_best_rank_le10 AND pool_pair_distinct_ge1 AND pool_same_pair_share_ge0p25 | 0.0001 | 1.0 | 0.0002 | 410074 | 41 | 410033 |

## Top TP Rules

| rank | terms | rule | precision | recall | f1 | predicted | tp | fp |
|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | 2 | base_best_rank_le10 AND pool_same_pair_share_ge0p25 | 0.0001 | 1.0 | 0.0002 | 410074 | 41 | 410033 |
| 2 | 2 | base_hot_top10_ge1 AND pool_same_pair_share_ge0p25 | 0.0001 | 1.0 | 0.0002 | 410074 | 41 | 410033 |
| 3 | 3 | base_best_rank_le10 AND base_hot_top10_ge1 AND pool_same_pair_share_ge0p25 | 0.0001 | 1.0 | 0.0002 | 410074 | 41 | 410033 |
| 4 | 3 | base_best_rank_le10 AND base_hot_top15_ge1 AND pool_same_pair_share_ge0p25 | 0.0001 | 1.0 | 0.0002 | 410074 | 41 | 410033 |
| 5 | 3 | base_best_rank_le10 AND pool_back_num_distinct_ge2 AND pool_same_pair_share_ge0p25 | 0.0001 | 1.0 | 0.0002 | 410074 | 41 | 410033 |
| 6 | 3 | base_best_rank_le10 AND pool_best_rank_le500 AND pool_same_pair_share_ge0p25 | 0.0001 | 1.0 | 0.0002 | 410074 | 41 | 410033 |
| 7 | 3 | base_best_rank_le10 AND pool_fifth_distinct_ge1 AND pool_same_pair_share_ge0p25 | 0.0001 | 1.0 | 0.0002 | 410074 | 41 | 410033 |
| 8 | 3 | base_best_rank_le10 AND pool_lines_ge1 AND pool_same_pair_share_ge0p25 | 0.0001 | 1.0 | 0.0002 | 410074 | 41 | 410033 |
| 9 | 3 | base_best_rank_le10 AND pool_occ_ge1 AND pool_same_pair_share_ge0p25 | 0.0001 | 1.0 | 0.0002 | 410074 | 41 | 410033 |
| 10 | 3 | base_best_rank_le10 AND pool_pair_distinct_ge1 AND pool_same_pair_share_ge0p25 | 0.0001 | 1.0 | 0.0002 | 410074 | 41 | 410033 |

## Issue-Level Trigger Check

| rule | issue_precision | issue_recall | predicted | tp | fp | structure_hit_issues | missed_structure_inside_positive |
|---|---:|---:|---:|---:|---:|---:|---:|
| base_max_num_le18 AND base_odd_count_le1 AND base_repeat_prev10_le1 | 0.2 | 0.071429 | 10 | 2 | 8 | 1 | 1 |
| base_max_num_le18 AND base_repeat_prev10_le1 AND base_span_le12 | 0.272727 | 0.107143 | 11 | 3 | 8 | 1 | 2 |
| base_max_num_le18 AND base_repeat_prev10_le1 AND base_sum_le45 | 0.166667 | 0.071429 | 12 | 2 | 10 | 1 | 1 |
| base_repeat_prev10_le1 AND base_span_le12 AND base_sum_le55 | 0.222222 | 0.071429 | 9 | 2 | 7 | 1 | 1 |
| base_repeat_prev10_le1 AND base_span_le12 AND line_has_entity_structure_first | 0.142857 | 0.035714 | 7 | 1 | 6 | 1 | 0 |
| base_repeat_prev10_le1 AND base_span_le12 AND pool_best_rank_le100 | 0.222222 | 0.071429 | 9 | 2 | 7 | 1 | 1 |
| base_repeat_prev10_le1 AND base_span_le12 AND pool_rank_le100_occ_ge1 | 0.222222 | 0.071429 | 9 | 2 | 7 | 1 | 1 |
| base_repeat_prev10_le1 AND base_sum_le45 AND base_tail_digits_eq3 | 0.25 | 0.142857 | 16 | 4 | 12 | 1 | 3 |
| base_repeat_prev10_le1 AND base_sum_le55 AND pool_rank_le100_occ_ge2 | 0.235294 | 0.142857 | 17 | 4 | 13 | 1 | 3 |
| base_high_count_eq0 AND base_repeat_prev10_le1 AND pool_lines_ge4 | 0.25 | 0.071429 | 8 | 2 | 6 | 1 | 1 |
| base_max_num_le24 AND base_repeat_prev10_le1 AND pool_lines_ge4 | 0.25 | 0.071429 | 8 | 2 | 6 | 1 | 1 |
| base_repeat_prev10_le1 AND base_same_tail_extra_ge1 AND base_sum_le45 | 0.235294 | 0.142857 | 17 | 4 | 13 | 1 | 3 |
| base_cold_30plus_ge1 AND base_repeat_prev10_le1 AND pool_rank_le100_occ_ge2 | 0.111111 | 0.035714 | 9 | 1 | 8 | 1 | 0 |
| base_max_num_le18 AND base_repeat_prev10_le1 AND base_repeat_prev2_ge1 | 0.307692 | 0.142857 | 13 | 4 | 9 | 1 | 3 |
| base_repeat_prev10_le1 AND base_worst_rank_ge30 AND pool_rank_le100_occ_ge2 | 0.111111 | 0.035714 | 9 | 1 | 8 | 1 | 0 |
| base_repeat_prev10_le1 AND base_span_le12 AND line_has_back_singleton_adjusted | 0.25 | 0.071429 | 8 | 2 | 6 | 1 | 1 |
| base_repeat_prev10_le1 AND base_span_le16 AND base_sum_le45 | 0.142857 | 0.071429 | 14 | 2 | 12 | 1 | 1 |
| base_repeat_prev10_le1 AND base_sum_le55 AND pool_lines_ge4 | 0.25 | 0.107143 | 12 | 3 | 9 | 1 | 2 |
| base_high_count_eq0 AND base_repeat_prev10_le1 AND pool_rank_le100_occ_ge2 | 0.1 | 0.035714 | 10 | 1 | 9 | 1 | 0 |
| base_max_num_le18 AND base_repeat_prev10_le1 AND line_has_repeat_safe | 0.153846 | 0.071429 | 13 | 2 | 11 | 1 | 1 |
| base_best_rank_le10 AND pool_same_pair_share_ge0p25 | 0.186667 | 1.0 | 150 | 28 | 122 | 28 | 0 |
| base_hot_top10_ge1 AND pool_same_pair_share_ge0p25 | 0.186667 | 1.0 | 150 | 28 | 122 | 28 | 0 |
| base_best_rank_le10 AND base_hot_top10_ge1 AND pool_same_pair_share_ge0p25 | 0.186667 | 1.0 | 150 | 28 | 122 | 28 | 0 |
| base_best_rank_le10 AND base_hot_top15_ge1 AND pool_same_pair_share_ge0p25 | 0.186667 | 1.0 | 150 | 28 | 122 | 28 | 0 |
| base_best_rank_le10 AND pool_back_num_distinct_ge2 AND pool_same_pair_share_ge0p25 | 0.186667 | 1.0 | 150 | 28 | 122 | 28 | 0 |
| base_best_rank_le10 AND pool_best_rank_le500 AND pool_same_pair_share_ge0p25 | 0.186667 | 1.0 | 150 | 28 | 122 | 28 | 0 |
| base_best_rank_le10 AND pool_fifth_distinct_ge1 AND pool_same_pair_share_ge0p25 | 0.186667 | 1.0 | 150 | 28 | 122 | 28 | 0 |
| base_best_rank_le10 AND pool_lines_ge1 AND pool_same_pair_share_ge0p25 | 0.186667 | 1.0 | 150 | 28 | 122 | 28 | 0 |
| base_best_rank_le10 AND pool_occ_ge1 AND pool_same_pair_share_ge0p25 | 0.186667 | 1.0 | 150 | 28 | 122 | 28 | 0 |
| base_best_rank_le10 AND pool_pair_distinct_ge1 AND pool_same_pair_share_ge0p25 | 0.186667 | 1.0 | 150 | 28 | 122 | 28 | 0 |
| base_best_rank_le10 AND pool_rank_le500_occ_ge1 AND pool_same_pair_share_ge0p25 | 0.186667 | 1.0 | 150 | 28 | 122 | 28 | 0 |
| base_best_rank_le10 AND pool_same_fifth_max_ge1 AND pool_same_pair_share_ge0p25 | 0.186667 | 1.0 | 150 | 28 | 122 | 28 | 0 |
| base_best_rank_le10 AND pool_same_pair_max_ge1 AND pool_same_pair_share_ge0p25 | 0.186667 | 1.0 | 150 | 28 | 122 | 28 | 0 |
| base_hot_top10_ge1 AND base_hot_top15_ge1 AND pool_same_pair_share_ge0p25 | 0.186667 | 1.0 | 150 | 28 | 122 | 28 | 0 |
| base_hot_top10_ge1 AND pool_back_num_distinct_ge2 AND pool_same_pair_share_ge0p25 | 0.186667 | 1.0 | 150 | 28 | 122 | 28 | 0 |
| base_hot_top10_ge1 AND pool_best_rank_le500 AND pool_same_pair_share_ge0p25 | 0.186667 | 1.0 | 150 | 28 | 122 | 28 | 0 |
| base_hot_top10_ge1 AND pool_fifth_distinct_ge1 AND pool_same_pair_share_ge0p25 | 0.186667 | 1.0 | 150 | 28 | 122 | 28 | 0 |
| base_hot_top10_ge1 AND pool_lines_ge1 AND pool_same_pair_share_ge0p25 | 0.186667 | 1.0 | 150 | 28 | 122 | 28 | 0 |
| base_hot_top10_ge1 AND pool_occ_ge1 AND pool_same_pair_share_ge0p25 | 0.186667 | 1.0 | 150 | 28 | 122 | 28 | 0 |
| base_hot_top10_ge1 AND pool_pair_distinct_ge1 AND pool_same_pair_share_ge0p25 | 0.186667 | 1.0 | 150 | 28 | 122 | 28 | 0 |

## Test Period Trigger Check

- test_period: {'phase': 'test_2026_structure_triples_multiboard', 'start': '2026-01-01', 'end': '2026-04-18'}

| rule | issue_precision | issue_recall | structure_precision | structure_recall | predicted | tp | fp |
|---|---:|---:|---:|---:|---:|---:|---:|
| base_max_num_le18 AND base_odd_count_le1 AND base_repeat_prev10_le1 | 1.0 | 0.142857 | 0.0 | 0.0 | 1 | 1 | 0 |
| base_max_num_le18 AND base_repeat_prev10_le1 AND base_span_le12 | 0.0 | 0.0 | 0.0 | 0.0 | 0 | 0 | 0 |
| base_max_num_le18 AND base_repeat_prev10_le1 AND base_sum_le45 | 0.5 | 0.142857 | 0.0 | 0.0 | 2 | 1 | 1 |
| base_repeat_prev10_le1 AND base_span_le12 AND base_sum_le55 | 0.0 | 0.0 | 0.0 | 0.0 | 0 | 0 | 0 |
| base_repeat_prev10_le1 AND base_span_le12 AND line_has_entity_structure_first | 0.0 | 0.0 | 0.0 | 0.0 | 0 | 0 | 0 |
| base_repeat_prev10_le1 AND base_span_le12 AND pool_best_rank_le100 | 0.0 | 0.0 | 0.0 | 0.0 | 0 | 0 | 0 |
| base_repeat_prev10_le1 AND base_span_le12 AND pool_rank_le100_occ_ge1 | 0.0 | 0.0 | 0.0 | 0.0 | 0 | 0 | 0 |
| base_repeat_prev10_le1 AND base_sum_le45 AND base_tail_digits_eq3 | 0.0 | 0.0 | 0.0 | 0.0 | 2 | 0 | 2 |
| base_repeat_prev10_le1 AND base_sum_le55 AND pool_rank_le100_occ_ge2 | 0.166667 | 0.142857 | 0.0 | 0.0 | 6 | 1 | 5 |
| base_high_count_eq0 AND base_repeat_prev10_le1 AND pool_lines_ge4 | 0.0 | 0.0 | 0.0 | 0.0 | 0 | 0 | 0 |
| base_max_num_le24 AND base_repeat_prev10_le1 AND pool_lines_ge4 | 0.0 | 0.0 | 0.0 | 0.0 | 0 | 0 | 0 |
| base_repeat_prev10_le1 AND base_same_tail_extra_ge1 AND base_sum_le45 | 0.0 | 0.0 | 0.0 | 0.0 | 2 | 0 | 2 |
| base_cold_30plus_ge1 AND base_repeat_prev10_le1 AND pool_rank_le100_occ_ge2 | 0.0 | 0.0 | 0.0 | 0.0 | 1 | 0 | 1 |
| base_max_num_le18 AND base_repeat_prev10_le1 AND base_repeat_prev2_ge1 | 0.5 | 0.142857 | 0.0 | 0.0 | 2 | 1 | 1 |
| base_repeat_prev10_le1 AND base_worst_rank_ge30 AND pool_rank_le100_occ_ge2 | 0.0 | 0.0 | 0.0 | 0.0 | 1 | 0 | 1 |
| base_repeat_prev10_le1 AND base_span_le12 AND line_has_back_singleton_adjusted | 0.0 | 0.0 | 0.0 | 0.0 | 0 | 0 | 0 |
| base_repeat_prev10_le1 AND base_span_le16 AND base_sum_le45 | 0.0 | 0.0 | 0.0 | 0.0 | 1 | 0 | 1 |
| base_repeat_prev10_le1 AND base_sum_le55 AND pool_lines_ge4 | 0.5 | 0.142857 | 0.0 | 0.0 | 2 | 1 | 1 |
| base_high_count_eq0 AND base_repeat_prev10_le1 AND pool_rank_le100_occ_ge2 | 0.0 | 0.0 | 0.0 | 0.0 | 1 | 0 | 1 |
| base_max_num_le18 AND base_repeat_prev10_le1 AND line_has_repeat_safe | 0.5 | 0.142857 | 0.0 | 0.0 | 2 | 1 | 1 |
| base_best_rank_le10 AND pool_same_pair_share_ge0p25 | 0.170732 | 1.0 | 0.000109 | 0.909091 | 41 | 7 | 34 |
| base_hot_top10_ge1 AND pool_same_pair_share_ge0p25 | 0.170732 | 1.0 | 0.000109 | 0.909091 | 41 | 7 | 34 |
| base_best_rank_le10 AND base_hot_top10_ge1 AND pool_same_pair_share_ge0p25 | 0.170732 | 1.0 | 0.000109 | 0.909091 | 41 | 7 | 34 |
| base_best_rank_le10 AND base_hot_top15_ge1 AND pool_same_pair_share_ge0p25 | 0.170732 | 1.0 | 0.000109 | 0.909091 | 41 | 7 | 34 |
| base_best_rank_le10 AND pool_back_num_distinct_ge2 AND pool_same_pair_share_ge0p25 | 0.170732 | 1.0 | 0.000109 | 0.909091 | 41 | 7 | 34 |
| base_best_rank_le10 AND pool_best_rank_le500 AND pool_same_pair_share_ge0p25 | 0.170732 | 1.0 | 0.000109 | 0.909091 | 41 | 7 | 34 |
| base_best_rank_le10 AND pool_fifth_distinct_ge1 AND pool_same_pair_share_ge0p25 | 0.170732 | 1.0 | 0.000109 | 0.909091 | 41 | 7 | 34 |
| base_best_rank_le10 AND pool_lines_ge1 AND pool_same_pair_share_ge0p25 | 0.170732 | 1.0 | 0.000109 | 0.909091 | 41 | 7 | 34 |
| base_best_rank_le10 AND pool_occ_ge1 AND pool_same_pair_share_ge0p25 | 0.170732 | 1.0 | 0.000109 | 0.909091 | 41 | 7 | 34 |
| base_best_rank_le10 AND pool_pair_distinct_ge1 AND pool_same_pair_share_ge0p25 | 0.170732 | 1.0 | 0.000109 | 0.909091 | 41 | 7 | 34 |
| base_best_rank_le10 AND pool_rank_le500_occ_ge1 AND pool_same_pair_share_ge0p25 | 0.170732 | 1.0 | 0.000109 | 0.909091 | 41 | 7 | 34 |
| base_best_rank_le10 AND pool_same_fifth_max_ge1 AND pool_same_pair_share_ge0p25 | 0.170732 | 1.0 | 0.000109 | 0.909091 | 41 | 7 | 34 |
| base_best_rank_le10 AND pool_same_pair_max_ge1 AND pool_same_pair_share_ge0p25 | 0.170732 | 1.0 | 0.000109 | 0.909091 | 41 | 7 | 34 |
| base_hot_top10_ge1 AND base_hot_top15_ge1 AND pool_same_pair_share_ge0p25 | 0.170732 | 1.0 | 0.000109 | 0.909091 | 41 | 7 | 34 |
| base_hot_top10_ge1 AND pool_back_num_distinct_ge2 AND pool_same_pair_share_ge0p25 | 0.170732 | 1.0 | 0.000109 | 0.909091 | 41 | 7 | 34 |
| base_hot_top10_ge1 AND pool_best_rank_le500 AND pool_same_pair_share_ge0p25 | 0.170732 | 1.0 | 0.000109 | 0.909091 | 41 | 7 | 34 |
| base_hot_top10_ge1 AND pool_fifth_distinct_ge1 AND pool_same_pair_share_ge0p25 | 0.170732 | 1.0 | 0.000109 | 0.909091 | 41 | 7 | 34 |
| base_hot_top10_ge1 AND pool_lines_ge1 AND pool_same_pair_share_ge0p25 | 0.170732 | 1.0 | 0.000109 | 0.909091 | 41 | 7 | 34 |
| base_hot_top10_ge1 AND pool_occ_ge1 AND pool_same_pair_share_ge0p25 | 0.170732 | 1.0 | 0.000109 | 0.909091 | 41 | 7 | 34 |
| base_hot_top10_ge1 AND pool_pair_distinct_ge1 AND pool_same_pair_share_ge0p25 | 0.170732 | 1.0 | 0.000109 | 0.909091 | 41 | 7 | 34 |
