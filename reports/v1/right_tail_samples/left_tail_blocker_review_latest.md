# Left-Tail Blocker Review

- created_at: 2026-04-20T18:45:08
- period: validation 2026-01-01 ~ 2026-12-31
- issue_count: 7
- total_blocker_count: 573
- selection_rule: left-tail blockers are one-swap alternatives ranked above the exact true one-swap front in current right-tail samples

## Overall

- front_hit_counts_vs_truth: {'3': 446, '4': 127}
- label_counts: {'hindsight_does_not_add_truth_missing_number': 562, 'hindsight_removes_true_core_number': 457, 'hindsight_keeps_wrong_extra_number': 457, 'hindsight_does_not_remove_wrong_extra_number': 457, 'hindsight_breaks_4hit_core': 446, 'score_raw_dominant_blocker': 393, 'score_tail_mask_dominant_blocker': 114, 'score_entity_dominant_blocker': 54, 'score_tail_structure_dominant_blocker': 12}
- score_reason_counts: {'front_raw_log': 393, 'tail_front_mask_bonus': 114, 'entity_front_pattern_bonus': 27, 'entity_combined_len_bonus': 27, 'tail_front_len_bonus': 12}

## Average Blocker Advantage Over Truth

| component | avg_delta |
|---|---:|
| front_raw_log | 0.61524 |
| tail_front_mask_bonus | 0.472887 |
| entity_combined_len_bonus | 0.04709 |
| entity_front_pattern_bonus | 0.023091 |
| entity_front_len_bonus | 0.0 |
| entity_front_group_bonus | 0.0 |
| tail_bridge_bonus | 0.0 |
| entity_combined_group_bonus | 0.0 |
| entity_bridge_bonus | 0.0 |
| tail_front_len_bonus | -0.005675 |
| repeat_front_bonus | -0.016968 |
| clean_front_bonus | -0.02194 |
| tail_combined_group_bonus | -0.080883 |

## Issue Summary

| issue | blocker_count | truth_rank | hit_counts | top_labels | score_reasons | oracle_same_remove_rank | avg_advantage |
|---|---:|---:|---|---|---|---:|---|
| 26002 | 126 | 127 | {'3': 95, '4': 31} | hindsight_does_not_add_truth_missing_number:123, hindsight_removes_true_core_number:98, hindsight_keeps_wrong_extra_number:98 | front_raw_log:80, tail_front_mask_bonus:46 | 29 | front_raw_log=1.106951, tail_front_mask_bonus=0.850007, entity_front_len_bonus=0.0 |
| 26003 | 54 | 55 | {'3': 44, '4': 10} | hindsight_does_not_add_truth_missing_number:54, hindsight_breaks_4hit_core:44, hindsight_removes_true_core_number:44 | entity_front_pattern_bonus:27, tail_front_mask_bonus:25, front_raw_log:2 | 11 | tail_front_mask_bonus=0.970577, entity_front_pattern_bonus=0.42885, entity_front_len_bonus=0.0 |
| 26004 | 33 | 34 | {'3': 24, '4': 9} | hindsight_does_not_add_truth_missing_number:31, score_entity_dominant_blocker:27, hindsight_removes_true_core_number:26 | entity_combined_len_bonus:27, front_raw_log:6 | 8 | entity_combined_len_bonus=0.936085, front_raw_log=0.666319, tail_front_mask_bonus=0.0 |
| 26006 | 29 | 30 | {'3': 25, '4': 4} | score_raw_dominant_blocker:29, hindsight_removes_true_core_number:27, hindsight_keeps_wrong_extra_number:27 | front_raw_log:29 | 3 | front_raw_log=0.607053, tail_front_len_bonus=0.0, entity_front_len_bonus=0.0 |
| 26010 | 65 | 66 | {'3': 50, '4': 15} | score_raw_dominant_blocker:65, hindsight_does_not_add_truth_missing_number:63, hindsight_removes_true_core_number:52 | front_raw_log:65 | 14 | front_raw_log=0.177702, tail_front_len_bonus=0.0, tail_front_mask_bonus=0.0 |
| 26030 | 126 | 127 | {'3': 97, '4': 29} | hindsight_does_not_add_truth_missing_number:125, hindsight_removes_true_core_number:98, hindsight_keeps_wrong_extra_number:98 | front_raw_log:71, tail_front_mask_bonus:43, tail_front_len_bonus:12 | 29 | tail_front_mask_bonus=0.898776, front_raw_log=0.796304, tail_front_len_bonus=0.301587 |
| 26033 | 140 | 141 | {'3': 111, '4': 29} | score_raw_dominant_blocker:140, hindsight_does_not_add_truth_missing_number:139, hindsight_removes_true_core_number:112 | front_raw_log:140 | 29 | front_raw_log=0.450592, tail_front_len_bonus=0.0, tail_front_mask_bonus=0.0 |

## Candidate Left-Tail Features

- Hindsight-only: alternatives that remove a true core number or keep the wrong extra number explain most blockers, but cannot be used directly before开奖.
- Production-candidate: raw-score-dominant blockers, tail-mask-dominant blockers, and entity-dominant blockers are score-visible before开奖 and can become downgrade rules after miss-kill checks.
- Safer first rule: do not let one-swap rescue freely replace every number in a strong skeleton; add a core-protection layer before testing hard kills.
