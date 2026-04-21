# Right-Tail Blocker Signature Review

- created_at: 2026-04-20T18:58:10
- period: validation 2026-01-01 ~ 2026-12-31
- topk: 5000
- line_roles: ['near', 'best_truth']
- review_count: 14
- selection_rule: for each current right-tail sample, compare the exact truth ticket against top-scoring full-space blockers in the selected strategy line(s)

## Aggregate

- aggregate_hit_pattern_counts: {'1+0': 17643, '2+0': 12960, '1+1': 10332, '0+0': 10068, '0+1': 7708, '2+1': 5847, '3+0': 3512, '3+1': 1390, '4+0': 251, '4+1': 102, '0+2': 90, '1+2': 60, '2+2': 30, '3+2': 4, '5+0': 2, '5+1': 1}
- aggregate_score_reason_counts: {'pair_log_weighted': 43030, 'tail_front_mask_bonus': 26390, 'front_raw_log': 580}
- truth_absent_feature_counts: {}
- absolute_numeric_contrast_counts: {'pair_log_weighted': 11, 'tail_front_mask_bonus': 7, 'front_raw_log': 4}

## Issue Lines

| issue | role | line | truth_rank | blockers | hit_patterns | score_reasons | absent_truth_features | absolute_numeric |
|---|---|---|---:|---:|---|---|---|---|
| 26002 | near | tail_structure_first | 6484934 | 5000 | 1+1:1915, 0+1:1815, 2+1:716, 0+0:164 | pair_log_weighted:4160, tail_front_mask_bonus:814, front_raw_log:26 |  | pair_log_weighted, tail_front_mask_bonus, front_raw_log |
| 26002 | best_truth | clean_release_adjusted | 3072205 | 5000 | 0+1:1734, 1+1:1616, 2+1:498, 1+0:454 | pair_log_weighted:3608, tail_front_mask_bonus:1391, front_raw_log:1 |  | pair_log_weighted, tail_front_mask_bonus |
| 26003 | near | repeat_safe | 387551 | 5000 | 1+1:1222, 0+1:1045, 1+0:851, 0+0:787 | tail_front_mask_bonus:5000 |  | tail_front_mask_bonus |
| 26003 | best_truth | repeat_safe | 387551 | 5000 | 1+1:1222, 0+1:1045, 1+0:851, 0+0:787 | tail_front_mask_bonus:5000 |  | tail_front_mask_bonus |
| 26004 | near | clean_release_adjusted | 2731414 | 5000 | 1+0:1762, 0+0:1364, 2+0:667, 0+1:489 | pair_log_weighted:5000 |  | pair_log_weighted |
| 26004 | best_truth | clean_release_adjusted | 2731414 | 5000 | 1+0:1762, 0+0:1364, 2+0:667, 0+1:489 | pair_log_weighted:5000 |  | pair_log_weighted |
| 26006 | near | tail_structure_first | 1022750 | 5000 | 1+0:2196, 0+0:1333, 2+0:1140, 3+0:284 | pair_log_weighted:5000 |  | pair_log_weighted |
| 26006 | best_truth | entity_structure_first | 602100 | 5000 | 1+0:2135, 0+0:1245, 2+0:1137, 3+0:306 | pair_log_weighted:5000 |  | pair_log_weighted |
| 26010 | near | baseline_window | 1790335 | 5000 | 2+1:2073, 1+1:1482, 3+1:658, 2+0:386 | pair_log_weighted:5000 |  | pair_log_weighted |
| 26010 | best_truth | tail_structure_first | 1349014 | 5000 | 2+0:1340, 1+1:898, 1+0:898, 2+1:698 | tail_front_mask_bonus:4246, pair_log_weighted:754 |  | tail_front_mask_bonus, pair_log_weighted |
| 26030 | near | entity_structure_first | 9130281 | 5000 | 0+0:1624, 1+0:1610, 2+0:660, 0+1:393 | tail_front_mask_bonus:4956, front_raw_log:26, pair_log_weighted:18 |  | tail_front_mask_bonus, pair_log_weighted, front_raw_log |
| 26030 | best_truth | clean_release_adjusted | 4643680 | 5000 | 1+0:1568, 2+0:893, 0+0:768, 1+1:657 | tail_front_mask_bonus:4983, pair_log_weighted:14, front_raw_log:3 |  | tail_front_mask_bonus |
| 26033 | near | baseline_window | 908689 | 5000 | 2+0:2506, 1+0:1652, 3+0:693, 0+0:113 | pair_log_weighted:4738, front_raw_log:262 |  | pair_log_weighted, front_raw_log |
| 26033 | best_truth | baseline_window | 908689 | 5000 | 2+0:2506, 1+0:1652, 3+0:693, 0+0:113 | pair_log_weighted:4738, front_raw_log:262 |  | pair_log_weighted, front_raw_log |

## Reading

- score_reasons are the score components most often making top blockers beat the exact right-tail ticket.
- absent_truth_features are structural values present in the truth ticket but absent from the analyzed top blockers for that issue/line.
- absolute_numeric means all analyzed top blockers are strictly above or below the truth ticket on that numeric component.
- Absence inside topK is a diagnostic clue, not a safe hard-kill rule until tested against older right-tail samples.
