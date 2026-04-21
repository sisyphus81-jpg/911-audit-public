# Front4 Garbage Cut Experiment

- created_at: 2026-04-20T19:58:31
- period: 2025 2025-01-01 ~ 2025-12-31
- skeleton_rule: {'skeleton_candidate_id': 'clean_release_adjusted', 'support_window': 5000, 'support_rank_rule': 'front4 ranked by support count in top front5 extensions, tie by max extension score', 'cut_rule': 'kill every front5 ticket that does not contain a protected front4 skeleton; optional extension_level keeps only top-M front5 extensions per protected skeleton', 'back_zone': 'not filtered in this experiment'}
- front4_space_count: 52360
- front5_space_count: 324632
- full_ticket_space_count: 21425712
- right_tail_issue_ids: ['26002', '26003', '26004', '26006', '26010', '26030', '26033']

## Best Right-Tail Config

- skeleton_level: 2000
- extension_level: all
- track_id: source_candidate
- right_tail_samples: {'issue_count': 0, 'truth_front_kept_count': 0, 'truth_front_killed_count': 0, 'avg_kept_front_count': None, 'avg_kept_front_share': None, 'avg_kept_ticket_count': None, 'avg_kept_ticket_share': None, 'top1000': 0, 'top5000': 0, 'top10000': 0, 'median_rank': None, 'avg_rank': None}
- all_issues: {'issue_count': 150, 'truth_front_kept_count': 21, 'truth_front_killed_count': 129, 'avg_kept_front_count': 46125.26, 'avg_kept_front_share': 0.142084761, 'avg_kept_ticket_count': 3021266.947, 'avg_kept_ticket_share': 0.141011274, 'top1000': 0, 'top5000': 0, 'top10000': 0, 'median_rank': 1747590.0, 'avg_rank': 1615005.81, 'best_rank': 63457, 'worst_rank': 2934278}

## Summary

| skeleton_level | extension | track | right kept | right killed | right top1000 | right top5000 | right median | kept ticket share | all kept | all killed | all top5000 |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2000 | all | best_across_rank_candidates | 0 | 0 | 0 | 0 | None | None | 21 | 129 | 0 |
| 2000 | all | source_candidate | 0 | 0 | 0 | 0 | None | None | 21 | 129 | 0 |

## Best Right-Tail Issue Rows

| issue | level | extension | track | rank_candidate | base_rank | filtered_rank | improved_by | kept_front | kept_ticket_share | truth_front | truth_back |
|---|---:|---:|---|---|---:|---:|---:|---:|---:|---|---|
