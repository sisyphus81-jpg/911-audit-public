# v2 dummy guard audit

- created_at: 2026-04-21T17:39:48
- status: PASS
- real_history_latest_issue: 26041
- dummy_history_latest_issue: 26042

## Checks

- prediction_mode_uses_target_issue_as_history: False
- target_issue_entered_history_dataframe: False
- formal_latest_reports_use_dummy_source: False
- rolling_window_repeat_prev_hot_cold_front4_support_reads_dummy_row: False
- dummy_file_is_quarantined_in_package: True
- real_history_latest_issue: 26041
- dummy_history_latest_issue: 26042

## Latest report sources

| report | source | dummy? |
|---|---|---:|
| E:\911\data\reports\right_tail_mainline_v1\right_tail_mainline_v1_backtest_latest.json | E:\911\data\raw\dlt_clean_20260420_26041_merged.json | False |
| E:\911\data\reports\right_tail_mainline_v1\right_tail_mainline_v1_predict_latest.json | E:\911\data\raw\dlt_clean_20260420_26041_merged.json | False |
| E:\911\data\reports\right_tail_predraw_entry_audit\right_tail_predraw_entry_audit_latest.json | E:\911\data\raw\dlt_clean_20260420_26041_merged.json | False |
| E:\911\data\reports\right_tail_structure_miner\right_tail_structure_miner_latest.json | E:\911\data\raw\dlt_clean_20260420_26041_merged.json | False |

## Grep counts

| pattern | capped hit count |
|---|---:|
| prediction_dummy | 15 |
| dummy_for_prediction | 50 |
| source_latest_issue | 50 |
| latest_issue | 50 |
| target_issue | 50 |
| target_draw_date | 50 |
| repeat_prev | 50 |
| rolling | 50 |
| window | 50 |
| hot | 50 |
| cold | 50 |
| shift | 40 |
| actual | 50 |
