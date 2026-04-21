# 911 Right-Tail Samples

- created_at: 2026-04-20T14:19:04
- scope: existing 911 report artifacts only; old-project samples excluded.
- right_tail_issue_count: 14
- right_tail_row_count: 42
- high_grade_issue_count: 7
- strict_5plus2_issue_count: 0
- pattern_issue_counts: {'4+0': 5, '4+1': 5, '3+2': 2, '5+1': 1, '4+2': 1}
- source_family_issue_counts: {'window_combo_repeat_only_exact': 2, 'window_combo_trend_feature_ablation_exact': 6, 'strategy_review': 3, 'window_combo_entity_feature_exact': 3, 'window_combo_feature_top3_exact': 3, 'window_combo_repeat_feature_exact': 2, 'window_combo_sumspan_feature_exact': 2, 'window_combo_entity_only_exact': 2, 'window_feature_top3_exact': 2, 'top10_window_tail_feature_ablation_exact': 1, 'window_combo_exhaustive': 1, 'candidate_pool_topk_ceiling': 7}

## Cases

| issue | date | truth | best | best ticket | rows | sources |
|---|---|---|---|---|---:|---|
| 23017 | 2023-02-18 | 02 05 09 22 27 + 10 11 | 4+0  | 02 05 15 22 27 + 02 07 | 2 | window_combo_repeat_only_exact, window_combo_trend_feature_ablation_exact |
| 23095 | 2023-08-19 | 08 19 28 32 34 + 03 07 | 4+1 tail_structure_first | 02 08 19 28 32 + 03 12 | 9 | strategy_review, window_combo_entity_feature_exact, window_combo_feature_top3_exact, window_combo_repeat_feature_exact, window_combo_sumspan_feature_exact, window_combo_trend_feature_ablation_exact |
| 23103 | 2023-09-06 | 08 11 19 31 32 + 08 11 | 4+1  | 06 08 11 19 32 + 07 08 | 1 | window_combo_repeat_only_exact |
| 24118 | 2024-10-12 | 01 03 09 16 19 + 05 11 | 3+2 clean_release_adjusted | 01 03 11 15 16 + 05 11 | 5 | strategy_review, window_combo_entity_only_exact, window_combo_trend_feature_ablation_exact, window_feature_top3_exact |
| 24127 | 2024-11-02 | 02 03 10 16 28 + 07 10 | 5+1  | 02 03 10 16 28 + 01 10 | 13 | window_combo_trend_feature_ablation_exact, strategy_review, top10_window_tail_feature_ablation_exact, window_combo_entity_feature_exact, window_combo_feature_top3_exact, window_combo_repeat_feature_exact, window_combo_sumspan_feature_exact, window_combo_entity_only_exact, window_feature_top3_exact |
| 25059 | 2025-05-28 | 03 09 10 11 26 + 01 02 | 3+2  | 03 10 11 20 21 + 01 02 | 1 | window_combo_trend_feature_ablation_exact |
| 25115 | 2025-10-11 | 03 12 14 21 35 + 01 05 | 4+2  | 03 09 12 14 21 + 01 05 | 1 | window_combo_exhaustive |
| 26002 | 2026-01-05 | 04 08 15 20 31 + 07 08 | 4+1 tail_structure_first | 04 08 13 15 31 + 02 08 | 1 | candidate_pool_topk_ceiling |
| 26003 | 2026-01-07 | 02 09 11 15 16 + 02 04 | 4+1 repeat_safe | 02 04 09 11 16 + 04 05 | 1 | candidate_pool_topk_ceiling |
| 26004 | 2026-01-10 | 05 18 23 25 32 + 05 09 | 4+0 clean_release_adjusted | 03 05 18 23 32 + 02 08 | 1 | candidate_pool_topk_ceiling |
| 26006 | 2026-01-14 | 05 12 18 23 35 + 06 12 | 4+0 tail_structure_first | 02 05 18 23 35 + 02 08 | 1 | candidate_pool_topk_ceiling |
| 26010 | 2026-01-24 | 02 03 13 18 26 + 02 09 | 4+1 baseline_window | 02 03 05 13 18 + 02 08 | 4 | candidate_pool_topk_ceiling, window_combo_entity_feature_exact, window_combo_feature_top3_exact, window_combo_trend_feature_ablation_exact |
| 26030 | 2026-03-23 | 02 13 22 28 34 + 05 12 | 4+0 entity_structure_first | 02 05 13 22 28 + 01 06 | 1 | candidate_pool_topk_ceiling |
| 26033 | 2026-03-30 | 03 05 07 09 18 + 02 10 | 4+0 baseline_window | 03 04 05 09 18 + 01 06 | 1 | candidate_pool_topk_ceiling |

## Case Details

### 23017 2023-02-18
- truth: 02 05 09 22 27 + 10 11
- best_pattern: 4+0
- pattern_counts: {'4+0': 2}
- source_family_counts: {'window_combo_repeat_only_exact': 1, 'window_combo_trend_feature_ablation_exact': 1}
- top_hits:
  - 4+0  02 05 15 22 27 + 02 07 profit=98.0 source=window_combo_repeat_only_exact/selection_best_rows_latest.jsonl
  - 4+0  02 04 05 09 27 + 08 12 profit=98.0 source=window_combo_trend_feature_ablation_exact/tail202_entity097/selection_best_rows_latest.jsonl

### 23095 2023-08-19
- truth: 08 19 28 32 34 + 03 07
- best_pattern: 4+1
- pattern_counts: {'4+1': 9}
- source_family_counts: {'strategy_review': 3, 'window_combo_entity_feature_exact': 1, 'window_combo_feature_top3_exact': 1, 'window_combo_repeat_feature_exact': 1, 'window_combo_sumspan_feature_exact': 1, 'window_combo_trend_feature_ablation_exact': 2}
- top_hits:
  - 4+1 tail_structure_first 02 08 19 28 32 + 03 12 profit=298.0 source=strategy_review/candidate_rows_latest.jsonl
  - 4+1 entity_structure_first 02 08 19 28 32 + 03 12 profit=298.0 source=strategy_review/candidate_rows_latest.jsonl
  - 4+1 back_singleton_adjusted 02 08 19 28 32 + 05 07 profit=298.0 source=strategy_review/candidate_rows_latest.jsonl
  - 4+1  02 08 19 28 32 + 03 12 profit=298.0 source=window_combo_entity_feature_exact/selection_best_rows_latest.jsonl
  - 4+1  02 08 19 28 32 + 03 12 profit=298.0 source=window_combo_feature_top3_exact/selection_best_rows_latest.jsonl
  - 4+1  02 08 19 28 32 + 03 12 profit=298.0 source=window_combo_repeat_feature_exact/selection_best_rows_latest.jsonl
  - 4+1  02 08 19 28 32 + 03 12 profit=298.0 source=window_combo_sumspan_feature_exact/selection_best_rows_latest.jsonl
  - 4+1  03 08 19 28 32 + 03 12 profit=298.0 source=window_combo_trend_feature_ablation_exact/independent/selection_best_rows_latest.jsonl
  - 4+1  02 08 19 28 32 + 03 12 profit=298.0 source=window_combo_trend_feature_ablation_exact/tail202/selection_best_rows_latest.jsonl

### 23103 2023-09-06
- truth: 08 11 19 31 32 + 08 11
- best_pattern: 4+1
- pattern_counts: {'4+1': 1}
- source_family_counts: {'window_combo_repeat_only_exact': 1}
- top_hits:
  - 4+1  06 08 11 19 32 + 07 08 profit=298.0 source=window_combo_repeat_only_exact/selection_best_rows_latest.jsonl

### 24118 2024-10-12
- truth: 01 03 09 16 19 + 05 11
- best_pattern: 3+2
- pattern_counts: {'3+2': 5}
- source_family_counts: {'strategy_review': 1, 'window_combo_entity_only_exact': 1, 'window_combo_trend_feature_ablation_exact': 2, 'window_feature_top3_exact': 1}
- top_hits:
  - 3+2 clean_release_adjusted 01 03 11 15 16 + 05 11 profit=198.0 source=strategy_review/candidate_rows_latest.jsonl
  - 3+2  03 16 19 27 28 + 05 11 profit=198.0 source=window_combo_entity_only_exact/selection_best_rows_latest.jsonl
  - 3+2  01 03 19 21 27 + 05 11 profit=198.0 source=window_combo_trend_feature_ablation_exact/independent/selection_best_rows_latest.jsonl
  - 3+2  01 16 19 26 27 + 05 11 profit=198.0 source=window_combo_trend_feature_ablation_exact/tail202_entity097/selection_best_rows_latest.jsonl
  - 3+2  01 03 12 19 21 + 05 11 profit=198.0 source=window_feature_top3_exact/selection_best_rows_latest.jsonl

### 24127 2024-11-02
- truth: 02 03 10 16 28 + 07 10
- best_pattern: 5+1
- pattern_counts: {'5+1': 1, '5+0': 9, '4+0': 3}
- source_family_counts: {'window_combo_trend_feature_ablation_exact': 2, 'strategy_review': 4, 'top10_window_tail_feature_ablation_exact': 1, 'window_combo_entity_feature_exact': 1, 'window_combo_feature_top3_exact': 1, 'window_combo_repeat_feature_exact': 1, 'window_combo_sumspan_feature_exact': 1, 'window_combo_entity_only_exact': 1, 'window_feature_top3_exact': 1}
- top_hits:
  - 5+1  02 03 10 16 28 + 01 10 profit=107173.0 source=window_combo_trend_feature_ablation_exact/tail202/selection_best_rows_latest.jsonl
  - 5+0 tail_structure_first 02 03 10 16 28 + 05 11 profit=9998.0 source=strategy_review/candidate_rows_latest.jsonl
  - 5+0 entity_structure_first 02 03 10 16 28 + 05 11 profit=9998.0 source=strategy_review/candidate_rows_latest.jsonl
  - 5+0 back_singleton_adjusted 02 03 10 16 28 + 05 11 profit=9998.0 source=strategy_review/candidate_rows_latest.jsonl
  - 5+0  02 03 10 16 28 + 05 11 profit=9998.0 source=top10_window_tail_feature_ablation_exact/tail_feature_ablation_exact_20260418_012319/tail_feature_ablation_exact_best_rows.jsonl
  - 5+0  02 03 10 16 28 + 05 11 profit=9998.0 source=window_combo_entity_feature_exact/selection_best_rows_latest.jsonl
  - 5+0  02 03 10 16 28 + 05 11 profit=9998.0 source=window_combo_feature_top3_exact/selection_best_rows_latest.jsonl
  - 5+0  02 03 10 16 28 + 05 11 profit=9998.0 source=window_combo_repeat_feature_exact/selection_best_rows_latest.jsonl
  - 5+0  02 03 10 16 28 + 05 11 profit=9998.0 source=window_combo_sumspan_feature_exact/selection_best_rows_latest.jsonl
  - 5+0  02 03 10 16 28 + 05 11 profit=9998.0 source=window_combo_trend_feature_ablation_exact/tail202_entity012/selection_best_rows_latest.jsonl
  - 4+0 baseline_window 02 03 10 19 28 + 05 11 profit=98.0 source=strategy_review/candidate_rows_latest.jsonl
  - 4+0  02 03 16 19 28 + 05 11 profit=98.0 source=window_combo_entity_only_exact/selection_best_rows_latest.jsonl

### 25059 2025-05-28
- truth: 03 09 10 11 26 + 01 02
- best_pattern: 3+2
- pattern_counts: {'3+2': 1}
- source_family_counts: {'window_combo_trend_feature_ablation_exact': 1}
- top_hits:
  - 3+2  03 10 11 20 21 + 01 02 profit=198.0 source=window_combo_trend_feature_ablation_exact/independent/selection_best_rows_latest.jsonl

### 25115 2025-10-11
- truth: 03 12 14 21 35 + 01 05
- best_pattern: 4+2
- pattern_counts: {'4+2': 1}
- source_family_counts: {'window_combo_exhaustive': 1}
- top_hits:
  - 4+2  03 09 12 14 21 + 01 05 profit=2998.0 source=window_combo_exhaustive/window_combo_exhaustive_best_rows_latest.jsonl

### 26002 2026-01-05
- truth: 04 08 15 20 31 + 07 08
- best_pattern: 4+1
- pattern_counts: {'4+1': 1}
- source_family_counts: {'candidate_pool_topk_ceiling': 1}
- top_hits:
  - 4+1 tail_structure_first 04 08 13 15 31 + 02 08 profit=298.0 source=candidate_pool_topk_ceiling/candidate_pool_topk_ceiling_latest.json

### 26003 2026-01-07
- truth: 02 09 11 15 16 + 02 04
- best_pattern: 4+1
- pattern_counts: {'4+1': 1}
- source_family_counts: {'candidate_pool_topk_ceiling': 1}
- top_hits:
  - 4+1 repeat_safe 02 04 09 11 16 + 04 05 profit=298.0 source=candidate_pool_topk_ceiling/candidate_pool_topk_ceiling_latest.json

### 26004 2026-01-10
- truth: 05 18 23 25 32 + 05 09
- best_pattern: 4+0
- pattern_counts: {'4+0': 1}
- source_family_counts: {'candidate_pool_topk_ceiling': 1}
- top_hits:
  - 4+0 clean_release_adjusted 03 05 18 23 32 + 02 08 profit=98.0 source=candidate_pool_topk_ceiling/candidate_pool_topk_ceiling_latest.json

### 26006 2026-01-14
- truth: 05 12 18 23 35 + 06 12
- best_pattern: 4+0
- pattern_counts: {'4+0': 1}
- source_family_counts: {'candidate_pool_topk_ceiling': 1}
- top_hits:
  - 4+0 tail_structure_first 02 05 18 23 35 + 02 08 profit=98.0 source=candidate_pool_topk_ceiling/candidate_pool_topk_ceiling_latest.json

### 26010 2026-01-24
- truth: 02 03 13 18 26 + 02 09
- best_pattern: 4+1
- pattern_counts: {'4+1': 4}
- source_family_counts: {'candidate_pool_topk_ceiling': 1, 'window_combo_entity_feature_exact': 1, 'window_combo_feature_top3_exact': 1, 'window_combo_trend_feature_ablation_exact': 1}
- top_hits:
  - 4+1 baseline_window 02 03 05 13 18 + 02 08 profit=298.0 source=candidate_pool_topk_ceiling/candidate_pool_topk_ceiling_latest.json
  - 4+1  02 03 05 13 18 + 02 08 profit=298.0 source=window_combo_entity_feature_exact/validation_best_rows_latest.jsonl
  - 4+1  02 03 05 13 18 + 02 08 profit=298.0 source=window_combo_feature_top3_exact/validation_best_rows_latest.jsonl
  - 4+1  02 03 05 13 18 + 02 08 profit=298.0 source=window_combo_trend_feature_ablation_exact/tail202_entity097/validation_best_rows_latest.jsonl

### 26030 2026-03-23
- truth: 02 13 22 28 34 + 05 12
- best_pattern: 4+0
- pattern_counts: {'4+0': 1}
- source_family_counts: {'candidate_pool_topk_ceiling': 1}
- top_hits:
  - 4+0 entity_structure_first 02 05 13 22 28 + 01 06 profit=198.0 source=candidate_pool_topk_ceiling/candidate_pool_topk_ceiling_latest.json

### 26033 2026-03-30
- truth: 03 05 07 09 18 + 02 10
- best_pattern: 4+0
- pattern_counts: {'4+0': 1}
- source_family_counts: {'candidate_pool_topk_ceiling': 1}
- top_hits:
  - 4+0 baseline_window 03 04 05 09 18 + 01 06 profit=148.0 source=candidate_pool_topk_ceiling/candidate_pool_topk_ceiling_latest.json
