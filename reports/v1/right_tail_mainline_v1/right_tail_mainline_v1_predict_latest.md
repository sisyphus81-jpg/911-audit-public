# RightTail Mainline v1

- created_at: 2026-04-21T17:31:29
- mode: predict
- source_file: E:\911\data\raw\dlt_clean_20260420_26041_merged.json
- source_hash: 791d644c175874820b930fdb7db4055911723dae372fc2ae436578d17a323364
- source_latest_issue: 26041
- source_latest_draw_date: 2026-04-18
- prediction_issue_id: 26042
- prediction_scope: engineering signal pack; not final execution decision

## Config

- topk_levels: 1,5,20,100,500
- prediction_topk: 500
- rank_candidate_ids: ['baseline_window', 'tail_structure_first', 'entity_structure_first', 'repeat_safe', 'clean_release_adjusted', 'back_singleton_adjusted', 'risk_balanced']
- skeleton_candidate_id: clean_release_adjusted
- support_window: 5000
- skeleton_level: 2000
- front4_score_mode: direct_front4
- blocker_policy: latest_iterative
- blocker_rules: E:\911\data\reports\right_tail_samples\front4_iterative_blocker_sweeper_latest.json
- back_weight: 3.0
- score_device: cpu
- skeleton_output_limit: 30
- ticket_output_limit: 20

## Mainline Summary

- issue_count: 1
- layer2_truth_front_kept_count: 0
- layer3_front4_rank_summary: None
- layer4_exact_ticket_best_rank_summary: None
- layer4_top_ticket_hit_counts: None
- blocker_status_counts: {'all_killed': 1}

## Row Counts

- topk_rows: 3500
- layer_rows: 1
- skeleton_rows: 30
- ticket_rows: 0

## Entry Candidates

| rank | candidate | front | back | score |
|---:|---|---|---|---:|
| 1 | clean_release_adjusted#1 | [5, 12, 13, 18, 23] | [1, 6] | -17.192198 |
| 2 | repeat_safe#1 | [3, 5, 12, 13, 18] | [1, 6] | -18.0882 |
| 3 | back_singleton_adjusted#1 | [3, 5, 8, 12, 13] | [1, 6] | -19.519299 |
| 4 | baseline_window#1 | [5, 9, 13, 26, 34] | [5, 8] | -26.887999 |
| 5 | clean_release_adjusted#2 | [5, 12, 13, 23, 28] | [1, 6] | -17.299015 |
| 6 | baseline_window#2 | [5, 9, 13, 26, 34] | [1, 6] | -26.898037 |
| 7 | clean_release_adjusted#3 | [5, 8, 12, 13, 23] | [1, 6] | -17.305719 |
| 8 | repeat_safe#3 | [3, 5, 12, 13, 28] | [1, 6] | -18.195019 |
| 9 | baseline_window#3 | [5, 9, 12, 13, 26] | [5, 8] | -26.901464 |
| 10 | clean_release_adjusted#4 | [3, 5, 8, 12, 23] | [1, 6] | -17.35116 |
| 11 | baseline_window#4 | [5, 9, 12, 13, 26] | [1, 6] | -26.911503 |
| 12 | clean_release_adjusted#5 | [5, 8, 13, 22, 23] | [1, 6] | -17.386414 |
| 13 | repeat_safe#5 | [5, 12, 13, 18, 32] | [1, 6] | -18.276905 |
| 14 | baseline_window#5 | [5, 9, 13, 26, 34] | [2, 10] | -26.914913 |
| 15 | clean_release_adjusted#6 | [5, 8, 13, 23, 32] | [1, 6] | -17.398199 |
| 16 | repeat_safe#6 | [5, 12, 13, 18, 22] | [1, 6] | -18.282862 |
| 17 | back_singleton_adjusted#6 | [5, 8, 12, 13, 32] | [1, 6] | -19.708004 |
| 18 | baseline_window#6 | [3, 5, 9, 13, 26] | [5, 8] | -26.918341 |
| 19 | clean_release_adjusted#7 | [2, 5, 8, 13, 23] | [1, 6] | -17.42108 |
| 20 | back_singleton_adjusted#7 | [5, 8, 12, 13, 22] | [1, 6] | -19.713959 |
| 21 | baseline_window#7 | [4, 5, 9, 13, 26] | [5, 8] | -26.921925 |
| 22 | clean_release_adjusted#8 | [3, 5, 12, 18, 23] | [1, 6] | -17.461113 |
| 23 | repeat_safe#8 | [2, 5, 12, 13, 18] | [1, 6] | -18.299788 |
| 24 | back_singleton_adjusted#8 | [5, 8, 12, 13, 18] | [1, 6] | -19.719479 |
| 25 | baseline_window#8 | [5, 9, 12, 13, 26] | [2, 10] | -26.928379 |
| 26 | clean_release_adjusted#9 | [5, 13, 18, 22, 23] | [1, 6] | -17.496368 |
| 27 | back_singleton_adjusted#9 | [5, 8, 12, 13, 33] | [1, 6] | -19.719635 |
| 28 | baseline_window#9 | [3, 5, 9, 13, 26] | [1, 6] | -26.928379 |
| 29 | clean_release_adjusted#10 | [5, 13, 18, 23, 32] | [1, 6] | -17.508152 |
| 30 | repeat_safe#10 | [3, 5, 8, 13, 32] | [1, 6] | -18.380486 |
