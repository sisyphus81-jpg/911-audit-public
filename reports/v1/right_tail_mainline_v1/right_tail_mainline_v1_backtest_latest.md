# RightTail Mainline v1

- created_at: 2026-04-21T17:31:04
- mode: backtest
- source_file: E:\911\data\raw\dlt_clean_20260420_26041_merged.json
- source_hash: 791d644c175874820b930fdb7db4055911723dae372fc2ae436578d17a323364
- period: verify2025 2025-01-01 ~ 2025-12-31
- right_tail_entry_count: 28
- right_tail_issue_ids: ['25005', '25010', '25014', '25015', '25023', '25028', '25035', '25040', '25042', '25043', '25045', '25054', '25055', '25056', '25064', '25066', '25070', '25076', '25083', '25089', '25104', '25118', '25119', '25124', '25129', '25137', '25142', '25143']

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

- issue_count: 28
- layer2_truth_front_kept_count: 11
- layer3_front4_rank_summary: {'issue_count': 28, 'ranked_count': 0, 'top1': 0, 'top3': 0, 'top10': 0, 'top100': 0, 'top1000': 0, 'median_rank': None, 'worst_rank': None}
- layer4_exact_ticket_best_rank_summary: {'issue_count': 28, 'ranked_count': 0, 'top1': 0, 'top3': 0, 'top10': 0, 'top100': 0, 'top1000': 0, 'median_rank': None, 'worst_rank': None}
- layer4_top_ticket_hit_counts: {'3+0': 1, '1+1': 5, '2+2': 1, '4+0': 1, '2+1': 3, '3+1': 2}
- blocker_status_counts: {'all_killed': 15, 'applied': 13}

## Row Counts

- topk_rows: 525000
- layer_rows: 28
- skeleton_rows: 859
- ticket_rows: 1820
- exact_rank_rows: 196
