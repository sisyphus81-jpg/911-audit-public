# Front Swap Underestimate Review

- created_at: 2026-04-20T18:32:40
- period: validation 2026-01-01 ~ 2026-12-31
- issue_count: 7
- selection_rule: right-tail rows with exactly one front-number miss; compare true one-swap front against all 150 one-swap alternatives
- label_counts: {'front_raw_score_penalty': 5, 'truth_add_number_low_raw_rank': 5, 'tail_mask_penalty': 3, 'truth_swap_outside_top100': 3, 'entity_structure_penalty': 2}
- component_reason_counts: {'front_raw_log': 393, 'tail_front_mask_bonus': 114, 'entity_front_pattern_bonus': 27, 'entity_combined_len_bonus': 27, 'tail_front_len_bonus': 12}

## Issue Summary

| issue | line | truth_add | remove_wrong | truth_swap_rank | raw_add_rank | same_remove_rank | labels | top_avg_penalty |
|---|---|---:|---:|---:|---:|---:|---|---|
| 26002 | tail_structure_first | 20 | 13 | 127 | 29 | 29 | tail_mask_penalty,front_raw_score_penalty,truth_add_number_low_raw_rank,truth_swap_outside_top100 | front_raw_log=1.106951, tail_front_mask_bonus=0.850007, entity_front_len_bonus=0.0 |
| 26003 | repeat_safe | 15 | 4 | 55 | 8 | 11 | tail_mask_penalty,entity_structure_penalty | tail_front_mask_bonus=0.970577, entity_front_pattern_bonus=0.42885, entity_front_len_bonus=0.0 |
| 26004 | clean_release_adjusted | 25 | 3 | 34 | 25 | 8 | front_raw_score_penalty,entity_structure_penalty,truth_add_number_low_raw_rank | entity_combined_len_bonus=0.936085, front_raw_log=0.666319, tail_front_mask_bonus=0.0 |
| 26006 | tail_structure_first | 12 | 2 | 30 | 26 | 3 | front_raw_score_penalty,truth_add_number_low_raw_rank | front_raw_log=0.607053, tail_front_len_bonus=0.0, entity_front_len_bonus=0.0 |
| 26010 | baseline_window | 26 | 5 | 66 | 14 | 14 |  | front_raw_log=0.177702, tail_front_len_bonus=0.0, tail_front_mask_bonus=0.0 |
| 26030 | entity_structure_first | 34 | 5 | 127 | 29 | 29 | tail_mask_penalty,front_raw_score_penalty,truth_add_number_low_raw_rank,truth_swap_outside_top100 | tail_front_mask_bonus=0.898776, front_raw_log=0.796304, tail_front_len_bonus=0.301587 |
| 26033 | baseline_window | 7 | 4 | 141 | 29 | 29 | front_raw_score_penalty,truth_add_number_low_raw_rank,truth_swap_outside_top100 | front_raw_log=0.450592, tail_front_len_bonus=0.0, tail_front_mask_bonus=0.0 |

## Top Alternatives Above Truth

### 26002 truth_add=20 rank=127

| rank | add | remove | score_gap | top_advantages |
|---:|---:|---:|---:|---|
| 1 | 14 | 4 | 3.81404 | tail_front_mask_bonus=2.952147, front_raw_log=1.410427 |
| 2 | 5 | 15 | 3.783212 | tail_front_mask_bonus=2.952147, front_raw_log=1.379599 |
| 3 | 21 | 31 | 3.755891 | tail_front_mask_bonus=2.952147, front_raw_log=1.352278 |
| 4 | 3 | 13 | 3.659747 | tail_front_mask_bonus=2.952147, front_raw_log=1.256134 |
| 5 | 35 | 15 | 3.656492 | tail_front_mask_bonus=2.952147, front_raw_log=1.252879 |

### 26003 truth_add=15 rank=55

| rank | add | remove | score_gap | top_advantages |
|---:|---:|---:|---:|---|
| 1 | 21 | 11 | 2.693724 | tail_front_mask_bonus=2.055339, entity_front_pattern_bonus=0.47261, front_raw_log=0.165775 |
| 2 | 22 | 2 | 2.622094 | tail_front_mask_bonus=2.055339, entity_front_pattern_bonus=0.47261, front_raw_log=0.094145 |
| 3 | 14 | 4 | 2.433961 | tail_front_mask_bonus=2.055339, entity_front_pattern_bonus=0.47261 |
| 4 | 26 | 16 | 2.406099 | tail_front_mask_bonus=2.055339, entity_front_pattern_bonus=0.47261, front_raw_log=0.138424 |
| 5 | 24 | 4 | 2.205232 | tail_front_mask_bonus=2.055339, entity_front_pattern_bonus=0.47261 |

### 26004 truth_add=25 rank=34

| rank | add | remove | score_gap | top_advantages |
|---:|---:|---:|---:|---|
| 1 | 8 | 23 | 2.207522 | front_raw_log=1.142323, entity_combined_len_bonus=1.0652 |
| 2 | 13 | 23 | 2.116903 | entity_combined_len_bonus=1.0652, front_raw_log=1.051703 |
| 3 | 9 | 23 | 2.109272 | front_raw_log=1.252164, entity_combined_len_bonus=1.0652 |
| 4 | 28 | 23 | 1.999748 | entity_combined_len_bonus=1.0652, front_raw_log=0.934549 |
| 5 | 15 | 23 | 1.921177 | entity_combined_len_bonus=1.0652, front_raw_log=1.064068 |

### 26006 truth_add=12 rank=30

| rank | add | remove | score_gap | top_advantages |
|---:|---:|---:|---:|---|
| 1 | 8 | 35 | 0.985782 | front_raw_log=0.985782 |
| 2 | 8 | 5 | 0.909272 | front_raw_log=0.909272 |
| 3 | 8 | 18 | 0.907872 | front_raw_log=0.907872 |
| 4 | 15 | 35 | 0.850334 | front_raw_log=0.850334 |
| 5 | 3 | 35 | 0.826922 | front_raw_log=0.826922 |

### 26010 truth_add=26 rank=66

| rank | add | remove | score_gap | top_advantages |
|---:|---:|---:|---:|---|
| 1 | 9 | 2 | 0.479816 | front_raw_log=0.479815 |
| 2 | 8 | 2 | 0.471127 | front_raw_log=0.471126 |
| 3 | 14 | 2 | 0.448264 | front_raw_log=0.448264 |
| 4 | 16 | 2 | 0.440593 | front_raw_log=0.440593 |
| 5 | 4 | 2 | 0.41739 | front_raw_log=0.417389 |

### 26030 truth_add=34 rank=127

| rank | add | remove | score_gap | top_advantages |
|---:|---:|---:|---:|---|
| 1 | 3 | 2 | 4.713214 | tail_front_mask_bonus=2.943418, front_raw_log=1.347767, tail_front_len_bonus=0.422029 |
| 2 | 23 | 22 | 4.701044 | tail_front_mask_bonus=2.943418, front_raw_log=1.335597, tail_front_len_bonus=0.422029 |
| 3 | 35 | 22 | 4.48928 | tail_front_mask_bonus=2.943418, front_raw_log=1.123833, tail_front_len_bonus=0.422029 |
| 4 | 18 | 22 | 4.487732 | tail_front_mask_bonus=2.943418, front_raw_log=1.122285, tail_front_len_bonus=0.422029 |
| 5 | 35 | 2 | 4.45689 | tail_front_mask_bonus=2.943418, front_raw_log=1.091443, tail_front_len_bonus=0.422029 |

### 26033 truth_add=7 rank=141

| rank | add | remove | score_gap | top_advantages |
|---:|---:|---:|---:|---|
| 1 | 23 | 18 | 1.032053 | front_raw_log=1.032053 |
| 2 | 13 | 18 | 1.025967 | front_raw_log=1.025968 |
| 3 | 29 | 18 | 0.983032 | front_raw_log=0.983033 |
| 4 | 10 | 18 | 0.944038 | front_raw_log=0.944039 |
| 5 | 26 | 18 | 0.914086 | front_raw_log=0.914086 |

## Reading

- raw_add_rank is the raw window score rank of the true added number among numbers not already in the near-hit front.
- same_remove_rank asks: if we remove the exact wrong number, how high does the true replacement rank among replacement choices?
- top_avg_penalty shows which scoring components make the alternatives above truth beat the true one-swap ticket.
