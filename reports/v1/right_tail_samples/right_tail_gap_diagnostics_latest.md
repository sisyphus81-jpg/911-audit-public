# Right-Tail Gap Diagnostics

- created_at: 2026-04-20T18:00:37
- period: validation 2026-01-01 ~ 2026-12-31
- issue_count: 7
- selection_rule: current candidate-pool max-level rows where best topK ticket has front_hits>=4 or high_grade=true
- hit_pattern_counts: {'4+1': 3, '4+0': 4}
- candidate_counts: {'tail_structure_first': 2, 'repeat_safe': 1, 'clean_release_adjusted': 1, 'baseline_window': 2, 'entity_structure_first': 1}

## Difference Counters

- missing_front_counts: {7: 1, 12: 1, 15: 1, 20: 1, 25: 1, 26: 1, 34: 1}
- extra_front_counts: {2: 1, 3: 1, 4: 2, 5: 2, 13: 1}
- missing_back_counts: {2: 2, 5: 2, 6: 1, 7: 1, 9: 2, 10: 1, 12: 2}
- extra_back_counts: {1: 2, 2: 3, 5: 1, 6: 2, 8: 3}

## Average Score Delta: Near Ticket Minus Truth Ticket

| component | avg_delta |
|---|---:|
| pair_log_weighted | 2.470984 |
| tail_front_mask_bonus | 1.135843 |
| front_raw_log | 0.650492 |
| entity_combined_len_bonus | 0.152171 |
| entity_front_pattern_bonus | 0.067516 |
| tail_front_len_bonus | 0.033831 |
| tail_combined_group_bonus | 0.032192 |
| back_singleton_bonus | 0.0 |
| clean_front_bonus | 0.0 |
| entity_bridge_bonus | 0.0 |
| entity_combined_group_bonus | 0.0 |
| entity_front_group_bonus | 0.0 |
| entity_front_len_bonus | 0.0 |
| repeat_front_bonus | 0.0 |
| tail_bridge_bonus | 0.0 |
| repeat_back_bonus | -0.042002 |

## Issue Detail

| issue | hit | line | near_rank | truth_rank_same_line | best_truth_rank | gap | front_missing | front_extra | back_missing | back_extra | top_near_advantage |
|---|---:|---|---:|---:|---:|---:|---|---|---|---|---|
| 26002 | 4+1 | tail_structure_first | 325 | 6484934 | 3072205 | 6.355747 | [20] | [13] | [7] | [2] | tail_front_mask_bonus=2.952147, pair_log_weighted=2.676953, front_raw_log=1.275182 |
| 26003 | 4+1 | repeat_safe | 200 | 387551 | 387551 | 3.276829 | [15] | [4] | [2] | [5] | tail_front_mask_bonus=2.055339, pair_log_weighted=0.996345, entity_front_pattern_bonus=0.47261 |
| 26004 | 4+0 | clean_release_adjusted | 364 | 2731414 | 2731414 | 5.948542 | [25] | [3] | [5, 9] | [2, 8] | pair_log_weighted=4.320101, entity_combined_len_bonus=1.0652, front_raw_log=0.563242 |
| 26006 | 4+0 | tail_structure_first | 177 | 1022750 | 602100 | 4.823841 | [12] | [2] | [6, 12] | [2, 8] | pair_log_weighted=4.130086, front_raw_log=0.693755 |
| 26010 | 4+1 | baseline_window | 75 | 1790335 | 1349014 | 2.577444 | [26] | [5] | [9] | [8] | pair_log_weighted=2.266249, front_raw_log=0.311196 |
| 26030 | 4+0 | entity_structure_first | 370 | 9130281 | 4643680 | 6.780325 | [34] | [5] | [5, 12] | [1, 6] | tail_front_mask_bonus=2.943418, pair_log_weighted=1.949834, front_raw_log=0.876381 |
| 26033 | 4+0 | baseline_window | 140 | 908689 | 908689 | 1.74446 | [7] | [4] | [2, 10] | [1, 6] | pair_log_weighted=0.957318, front_raw_log=0.787143 |

## Swap And Pair Detail

| issue | front_swap_raw_delta | near_pair_score | truth_pair_score | pair_score_ratio |
|---|---:|---:|---:|---:|
| 26002 | 1.275182 | 0.043287 | 0.017735 | 2.440767 |
| 26003 | 0.046547 | 0.033921 | 0.024335 | 1.393918 |
| 26004 | 0.563241 | 0.04263 | 0.0101 | 4.220792 |
| 26006 | 0.693755 | 0.040014 | 0.0101 | 3.961782 |
| 26010 | 0.311196 | 0.035768 | 0.016804 | 2.128541 |
| 26030 | 0.876381 | 0.030622 | 0.015987 | 1.915431 |
| 26033 | 0.787143 | 0.030015 | 0.021815 | 1.375888 |

## Reading

- near_rank is where the near-hit ticket appeared inside its own strategy line.
- truth_rank_same_line is where the exact 5+2 ticket ranked under that same line.
- best_truth_rank is the best exact 5+2 rank among all current strategy lines.
- positive component delta means the scoring formula preferred the near-hit ticket over the exact truth ticket.
