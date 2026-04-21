# Front4 Skeleton Rank Diagnostics

- created_at: 2026-04-20T20:25:41
- candidate_id: clean_release_adjusted
- method_id: support_top5000
- front4_space_count: 52360
- front5_space_count: 324632

## Combined

- rank_summary: {'issue_count': 190, 'top50': 2, 'top100': 2, 'top500': 6, 'top1000': 17, 'top2000': 29, 'top5000': 59, 'top10000': 103, 'median_rank': 8964.0, 'avg_rank': 12399.526, 'best_rank': 5, 'worst_rank': 46657}
- reason_summary: {'reason_counts': {'no_top_support': 98, 'same_support_lower_best_extension': 2, 'weaker_support_density': 90}, 'avg_true_support_count': 1.579, 'median_true_support_count': 0.0, 'avg_blockers_higher_support': 6096.821, 'median_blockers_higher_support': 7712.0, 'avg_blockers_same_support_higher_max_ext': 6301.705, 'median_blockers_same_support_higher_max_ext': 1922.0}

## Period Summary

| period | issues | top100 | top500 | top1000 | top2000 | top5000 | median | avg | worst | main reasons |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 2025 | 150 | 2 | 3 | 11 | 21 | 45 | 9536.5 | 12873.673 | 46657 | {'no_top_support': 78, 'same_support_lower_best_extension': 2, 'weaker_support_density': 70} |
| 2026 | 40 | 0 | 3 | 6 | 8 | 14 | 8479.5 | 10621.475 | 34693 | {'no_top_support': 20, 'weaker_support_density': 20} |

## Worst Ranked True Skeletons

| phase | issue | rank | truth_front | best_front4 | support | higher_support_blockers | same_support_score_blockers | reason | top_blockers |
|---|---|---:|---|---|---:|---:|---:|---|---|
| 2025 | 25087 | 46657 | [5, 13, 14, 16, 20] | [13, 14, 16, 20] | 0 | 9637 | 37019 | no_top_support | [{'front4': [2, 8, 15, 29], 'support': 21, 'max_ext': -9.35965}, {'front4': [8, 12, 15, 29], 'support': 20, 'max_ext': -9.781002}, {'front4': [15, 18, 22, 29], 'support': 20, 'max_ext': -10.009395}] |
| 2025 | 25108 | 46137 | [14, 18, 21, 24, 29] | [14, 18, 24, 29] | 0 | 8569 | 37567 | no_top_support | [{'front4': [5, 9, 18, 32], 'support': 22, 'max_ext': -10.183178}, {'front4': [9, 15, 18, 32], 'support': 22, 'max_ext': -10.195106}, {'front4': [5, 9, 12, 18], 'support': 22, 'max_ext': -10.225906}] |
| 2025 | 25148 | 45792 | [3, 4, 14, 30, 32] | [3, 14, 30, 32] | 0 | 9243 | 36548 | no_top_support | [{'front4': [5, 9, 28, 34], 'support': 16, 'max_ext': -11.190374}, {'front4': [5, 8, 14, 29], 'support': 15, 'max_ext': -10.675182}, {'front4': [5, 8, 24, 29], 'support': 15, 'max_ext': -10.758026}] |
| 2025 | 25052 | 45622 | [2, 4, 11, 29, 30] | [2, 4, 29, 30] | 0 | 9118 | 36503 | no_top_support | [{'front4': [8, 20, 25, 34], 'support': 16, 'max_ext': -10.189888}, {'front4': [5, 8, 20, 34], 'support': 16, 'max_ext': -10.283756}, {'front4': [6, 8, 11, 22], 'support': 16, 'max_ext': -10.687431}] |
| 2025 | 25029 | 45320 | [5, 9, 26, 31, 33] | [5, 9, 31, 33] | 0 | 8987 | 36332 | no_top_support | [{'front4': [3, 7, 20, 22], 'support': 15, 'max_ext': -9.52866}, {'front4': [3, 7, 10, 22], 'support': 13, 'max_ext': -9.790577}, {'front4': [3, 5, 22, 29], 'support': 13, 'max_ext': -10.304453}] |
| 2025 | 25115 | 38872 | [3, 12, 14, 21, 35] | [12, 14, 21, 35] | 0 | 8325 | 30546 | no_top_support | [{'front4': [1, 5, 18, 22], 'support': 14, 'max_ext': -10.554267}, {'front4': [1, 15, 18, 22], 'support': 14, 'max_ext': -10.586659}, {'front4': [5, 9, 18, 22], 'support': 13, 'max_ext': -10.24408}] |
| 2025 | 25013 | 37405 | [14, 16, 18, 20, 35] | [14, 18, 20, 35] | 0 | 9270 | 28134 | no_top_support | [{'front4': [5, 22, 30, 34], 'support': 15, 'max_ext': -10.404772}, {'front4': [5, 10, 32, 34], 'support': 15, 'max_ext': -10.627317}, {'front4': [5, 22, 24, 30], 'support': 14, 'max_ext': -10.36869}] |
| 2025 | 25041 | 36120 | [3, 4, 21, 22, 27] | [4, 21, 22, 27] | 0 | 9419 | 26700 | no_top_support | [{'front4': [5, 8, 20, 24], 'support': 12, 'max_ext': -10.35918}, {'front4': [5, 20, 24, 28], 'support': 12, 'max_ext': -10.35918}, {'front4': [8, 20, 24, 35], 'support': 12, 'max_ext': -10.38559}] |
| 2026 | 26008 | 34693 | [3, 6, 17, 21, 33] | [3, 6, 21, 33] | 0 | 8984 | 25708 | no_top_support | [{'front4': [4, 9, 18, 29], 'support': 16, 'max_ext': -9.883671}, {'front4': [4, 8, 18, 29], 'support': 16, 'max_ext': -9.900183}, {'front4': [4, 9, 14, 18], 'support': 16, 'max_ext': -9.908587}] |
| 2026 | 26023 | 34319 | [9, 25, 26, 27, 28] | [9, 25, 26, 28] | 0 | 8191 | 26127 | no_top_support | [{'front4': [4, 8, 14, 29], 'support': 18, 'max_ext': -10.841835}, {'front4': [4, 8, 14, 19], 'support': 17, 'max_ext': -11.048557}, {'front4': [4, 8, 19, 29], 'support': 16, 'max_ext': -11.147467}] |
| 2025 | 25039 | 33404 | [3, 7, 14, 15, 19] | [3, 7, 15, 19] | 0 | 9595 | 23808 | no_top_support | [{'front4': [6, 8, 22, 25], 'support': 13, 'max_ext': -9.898944}, {'front4': [5, 8, 16, 22], 'support': 13, 'max_ext': -10.277801}, {'front4': [6, 22, 25, 28], 'support': 13, 'max_ext': -10.322908}] |
| 2025 | 25093 | 32984 | [1, 7, 9, 16, 30] | [1, 7, 9, 16] | 0 | 9277 | 23706 | no_top_support | [{'front4': [12, 18, 25, 29], 'support': 18, 'max_ext': -10.122272}, {'front4': [18, 22, 25, 29], 'support': 18, 'max_ext': -10.124929}, {'front4': [2, 18, 25, 29], 'support': 18, 'max_ext': -10.127253}] |

## Best Ranked True Skeletons

| phase | issue | rank | truth_front | best_front4 | support | max_ext |
|---|---|---:|---|---|---:|---:|
| 2025 | 25076 | 5 | [11, 18, 22, 25, 29] | [18, 22, 25, 29] | 15 | -10.105902 |
| 2025 | 25129 | 31 | [3, 9, 14, 28, 35] | [9, 14, 28, 35] | 14 | -10.632396 |
| 2026 | 26006 | 275 | [5, 12, 18, 23, 35] | [5, 12, 18, 23] | 9 | -10.623106 |
| 2026 | 26004 | 293 | [5, 18, 23, 25, 32] | [5, 18, 23, 32] | 9 | -11.257734 |
| 2026 | 26002 | 392 | [4, 8, 15, 20, 31] | [4, 8, 15, 31] | 8 | -11.314333 |
| 2025 | 25059 | 460 | [3, 9, 10, 11, 26] | [3, 10, 11, 26] | 7 | -10.783378 |
| 2025 | 25005 | 552 | [5, 6, 8, 31, 32] | [5, 6, 8, 32] | 7 | -11.471588 |
| 2026 | 26033 | 553 | [3, 5, 7, 9, 18] | [3, 5, 9, 18] | 7 | -10.78715 |
| 2026 | 26030 | 581 | [2, 13, 22, 28, 34] | [2, 13, 22, 28] | 7 | -10.71776 |
| 2025 | 25023 | 591 | [10, 20, 22, 24, 25] | [20, 22, 24, 25] | 7 | -11.694254 |
| 2025 | 25009 | 654 | [3, 19, 21, 30, 32] | [3, 19, 21, 30] | 6 | -11.038107 |
| 2025 | 25045 | 702 | [8, 11, 21, 23, 27] | [8, 21, 23, 27] | 7 | -11.305639 |
