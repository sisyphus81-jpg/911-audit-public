# Front4 2025 Correct Flow Backtest

- created_at: 2026-04-20T23:35:27
- mode: 2025_right_tail_found_then_big_cut_then_true_vs_fake_front4_backtest
- note: right_tail_found uses existing candidate-pool topK hindsight evaluation: best topK ticket has front_hits>=4 or high_grade. It is system-candidate-pool-found, not a standalone pre-draw binary detector.
- right_tail_found_issue_count: 28
- right_tail_found_issue_ids: ['25005', '25010', '25014', '25015', '25023', '25028', '25035', '25040', '25042', '25043', '25045', '25054', '25055', '25056', '25064', '25066', '25070', '25076', '25083', '25089', '25104', '25118', '25119', '25124', '25129', '25137', '25142', '25143']
- baseline_direct_front4_summary: {'issue_count': 28, 'top1': 0, 'top10': 0, 'top50': 0, 'top100': 1, 'top500': 2, 'top1000': 4, 'top2000': 7, 'top5000': 12, 'median_rank': 6910.0, 'avg_rank': 9358.714, 'best_rank': 67, 'worst_rank': 39317}
- after_big_cut_summary: {'issue_count': 28, 'top1': 0, 'top10': 0, 'top50': 0, 'top100': 1, 'top500': 2, 'top1000': 4, 'top2000': 7, 'top5000': 13, 'median_rank': 7077.0, 'avg_rank': 8686.393, 'best_rank': 67, 'worst_rank': 29124}
- after_full_flow_summary: {'issue_count': 0, 'top1': 0, 'top10': 0, 'top50': 0, 'top100': 0, 'top500': 0, 'top1000': 0, 'top2000': 0, 'top5000': 0, 'median_rank': None, 'avg_rank': None, 'best_rank': None, 'worst_rank': None}
- after_full_flow_buckets: {'top1': 0, 'top3': 0, 'top5': 0, 'top10': 0, 'top50': 0, 'top100': 0, 'top500': 0, 'top1000': 0}
- truth_killed_by_full_flow_count: 28
- runtime_sec: 440.249

## Rows

| issue | hit | near_candidate | baseline | after_big_cut | after_full | survives | truth_front | best_true_front4_after_full |
|---|---|---|---:|---:|---:|---|---|---|
| 25005 | 4+0 | baseline_window | 5237 | 4901 | None | False | [5, 6, 8, 31, 32] | None |
| 25010 | 4+0 | entity_structure_first | 27899 | 23946 | None | False | [5, 21, 28, 30, 32] | None |
| 25014 | 4+0 | entity_structure_first | 14473 | 13034 | None | False | [5, 19, 22, 29, 35] | None |
| 25015 | 4+1 | risk_balanced | 7856 | 7281 | None | False | [7, 10, 24, 31, 35] | None |
| 25023 | 4+0 | entity_structure_first | 1180 | 1177 | None | False | [10, 20, 22, 24, 25] | None |
| 25028 | 4+1 | baseline_window | 14881 | 13402 | None | False | [6, 8, 20, 25, 29] | None |
| 25035 | 4+0 | tail_structure_first | 39317 | 29124 | None | False | [22, 25, 28, 29, 30] | None |
| 25040 | 4+0 | repeat_safe | 1367 | 1275 | None | False | [2, 8, 16, 31, 32] | None |
| 25042 | 4+0 | entity_structure_first | 3522 | 3258 | None | False | [6, 8, 11, 18, 20] | None |
| 25043 | 4+0 | tail_structure_first | 6224 | 25028 | None | False | [3, 16, 20, 21, 27] | None |
| 25045 | 4+1 | entity_structure_first | 764 | 728 | None | False | [8, 11, 21, 23, 27] | None |
| 25054 | 4+1 | risk_balanced | 9582 | 8724 | None | False | [3, 12, 16, 21, 29] | None |
| 25055 | 4+2 | clean_release_adjusted | 566 | 566 | None | False | [8, 10, 25, 29, 30] | None |
| 25056 | 4+0 | clean_release_adjusted | 9181 | 8277 | None | False | [12, 15, 28, 29, 32] | None |
| 25064 | 4+1 | tail_structure_first | 4076 | 3961 | None | False | [5, 10, 18, 20, 34] | None |
| 25066 | 4+0 | tail_structure_first | 7596 | 6873 | None | False | [15, 18, 27, 28, 34] | None |
| 25070 | 4+0 | tail_structure_first | 1434 | 1370 | None | False | [8, 9, 15, 20, 22] | None |
| 25076 | 4+0 | tail_structure_first | 67 | 67 | None | False | [11, 18, 22, 25, 29] | None |
| 25083 | 4+1 | baseline_window | 9837 | 8494 | None | False | [12, 17, 18, 20, 34] | None |
| 25089 | 4+0 | baseline_window | 15492 | 13836 | None | False | [2, 11, 12, 32, 34] | None |
| 25104 | 4+0 | baseline_window | 22485 | 17273 | None | False | [2, 6, 9, 22, 34] | None |
| 25118 | 4+1 | baseline_window | 14827 | 11897 | None | False | [2, 8, 9, 12, 21] | None |
| 25119 | 4+0 | clean_release_adjusted | 13508 | 10641 | None | False | [8, 15, 27, 29, 31] | None |
| 25124 | 4+1 | repeat_safe | 3235 | 3012 | None | False | [6, 9, 14, 26, 27] | None |
| 25129 | 4+1 | tail_structure_first | 101 | 101 | None | False | [3, 9, 14, 28, 35] | None |
| 25137 | 4+1 | baseline_window | 3679 | 3580 | None | False | [7, 8, 9, 11, 22] | None |
| 25142 | 4+1 | entity_structure_first | 19965 | 17942 | None | False | [9, 10, 14, 27, 29] | None |
| 25143 | 4+0 | tail_structure_first | 3693 | 3451 | None | False | [3, 4, 18, 24, 29] | None |
