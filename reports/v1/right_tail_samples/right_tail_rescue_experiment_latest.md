# Right-Tail Rescue Experiment

- created_at: 2026-04-20T18:26:58
- period: validation 2026-01-01 ~ 2026-12-31
- issue_count: 7
- selection_rule: diagnostic only: current right-tail near-hit rows from candidate_pool_topk_issue_rows_latest
- combined_singleton_mode: pair_mean_log
- pair_alpha: 0.25
- included_under_1000_count: 3
- minimum_inclusion_counts: {'front150_back4': 2, 'front100_back12': 2, 'front50_back6': 1, 'front50_back12': 1, 'front150_back12': 1}

## Back Singleton Recall

| mode | avg_true_rank | max_true_rank | top4_both | top5_both | top6_both | top8_both |
|---|---:|---:|---:|---:|---:|---:|
| pair_top3_log | 5.857143 | 11 | 0 | 1 | 2 | 4 |
| pair_max_log | 6.5 | 12 | 1 | 1 | 2 | 3 |
| pair_mean_log | 5.928571 | 12 | 2 | 2 | 3 | 3 |
| aux_singleton | 5.5 | 11 | 0 | 1 | 3 | 5 |
| blend_top3_aux | 5.642857 | 11 | 0 | 1 | 3 | 5 |
| blend_max_aux | 5.785714 | 11 | 0 | 1 | 2 | 4 |

## Combined Inclusion Counts

| pool | included_issue_count |
|---|---:|
| front100_back12 | 4 |
| front100_back4 | 0 |
| front100_back5 | 0 |
| front100_back6 | 1 |
| front100_back8 | 1 |
| front10_back12 | 0 |
| front10_back4 | 0 |
| front10_back5 | 0 |
| front10_back6 | 0 |
| front10_back8 | 0 |
| front150_back12 | 7 |
| front150_back4 | 2 |
| front150_back5 | 2 |
| front150_back6 | 3 |
| front150_back8 | 3 |
| front20_back12 | 0 |
| front20_back4 | 0 |
| front20_back5 | 0 |
| front20_back6 | 0 |
| front20_back8 | 0 |
| front50_back12 | 2 |
| front50_back4 | 0 |
| front50_back5 | 0 |
| front50_back6 | 1 |
| front50_back8 | 1 |
| front5_back12 | 0 |
| front5_back4 | 0 |
| front5_back5 | 0 |
| front5_back6 | 0 |
| front5_back8 | 0 |

## Issue Detail

| issue | hit | line | front_rank_in_150_swaps | truth_back_ranks | min_rescue | front_missing | front_extra | back_missing | back_extra |
|---|---:|---|---:|---|---|---|---|---|---|
| 26002 | 4+1 | tail_structure_first | 127 | [2, 4] | front150_back4 cost=900 local_rank=762 | [20] | [13] | [7] | [2] |
| 26003 | 4+1 | repeat_safe | 55 | [11, 5] | front100_back12 cost=6600 local_rank=3612 | [15] | [4] | [2] | [5] |
| 26004 | 4+0 | clean_release_adjusted | 34 | [1, 6] | front50_back6 cost=750 local_rank=507 | [25] | [3] | [5, 9] | [2, 8] |
| 26006 | 4+0 | tail_structure_first | 30 | [9, 4] | front50_back12 cost=3300 local_rank=1948 | [12] | [2] | [6, 12] | [2, 8] |
| 26010 | 4+1 | baseline_window | 66 | [11, 6] | front100_back12 cost=6600 local_rank=4342 | [26] | [5] | [9] | [8] |
| 26030 | 4+0 | entity_structure_first | 127 | [1, 2] | front150_back4 cost=900 local_rank=760 | [34] | [5] | [5, 12] | [1, 6] |
| 26033 | 4+0 | baseline_window | 141 | [12, 9] | front150_back12 cost=9900 local_rank=9299 | [7] | [4] | [2, 10] | [1, 6] |

## Reading

- This is a diagnostic ceiling around known right-tail near-hit tickets, not a production selector.
- front_rank_in_150_swaps asks whether the exact front can be recovered by replacing one number in the near-hit front.
- truth_back_ranks are ranks of the two true back-zone singletons under the chosen singleton mode.
- min_rescue shows the smallest configured front-swap x back-singleton pool that contains the exact 5+2 ticket.
