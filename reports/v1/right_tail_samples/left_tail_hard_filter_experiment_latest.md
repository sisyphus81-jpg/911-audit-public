# Left-Tail Hard Filter Experiment

- created_at: 2026-04-20T19:08:53
- period: validation 2026-01-01 ~ 2026-12-31
- line_roles: ['near', 'best_truth']
- quantiles: {'pair': 0.9, 'tail': 0.9, 'raw': 0.9}
- issue_line_count: 14
- selection_rule: diagnostic hard filters on high pair/tail/raw score components, with and without front4 skeleton protection

## Filter Summary

| filter | survived | killed | top1000 | top5000 | median_rank | avg_rank | median_improve | killed_share |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| any_high_anywhere | 4 | 10 | 0 | 0 | 2322131.5 | 2616838.75 | 3242175.5 | 0.259546 |
| outside_front4_all | 14 | 0 | 2 | 12 | 3346.5 | 3203.0 | 1566223.5 | 0.999535 |
| outside_front4_any_high | 14 | 0 | 0 | 2 | 117489.0 | 873061.928571 | 1452185.5 | 0.259243 |
| outside_front4_or_any_high | 4 | 10 | 2 | 4 | 1156.0 | 1400.75 | 5563151.0 | 0.999837 |
| outside_front4_or_pair_tail_high | 8 | 6 | 2 | 8 | 1565.5 | 1653.125 | 2429805.0 | 0.99968 |
| outside_front4_pair_high | 14 | 0 | 0 | 0 | 573264.5 | 1651631.928571 | 927533.0 | 0.107642 |
| outside_front4_pair_or_tail_high | 14 | 0 | 0 | 0 | 325631.0 | 1097217.642857 | 1254848.0 | 0.179425 |
| outside_front4_raw_high | 14 | 0 | 0 | 0 | 1121618.5 | 2112468.428571 | 409264.5 | 0.099788 |
| outside_front4_tail_high | 14 | 0 | 0 | 0 | 1349512.0 | 1887861.428571 | 647276.0 | 0.080446 |
| pair_high_anywhere | 12 | 2 | 0 | 0 | 1139376.5 | 1890518.25 | 1115161.0 | 0.107692 |
| pair_or_tail_high_anywhere | 8 | 6 | 0 | 0 | 768365.0 | 1677918.875 | 1662905.0 | 0.179569 |
| raw_high_anywhere | 10 | 4 | 0 | 0 | 2303249.0 | 2628604.9 | 428165.0 | 0.100003 |
| tail_high_anywhere | 10 | 4 | 0 | 0 | 1349512.0 | 2214507.2 | 500141.0 | 0.080552 |

## Issue Lines

| issue | role | line | baseline_rank | truth_flags | best_filters |
|---|---|---|---:|---|---|
| 26002 | near | tail_structure_first | 6484934 | {'raw_high': False, 'tail_high': False, 'pair_high': False, 'front4_protected': True} | outside_front4_or_any_high=914, outside_front4_or_pair_tail_high=1747, outside_front4_all=5094 |
| 26002 | best_truth | clean_release_adjusted | 3072205 | {'raw_high': False, 'tail_high': False, 'pair_high': False, 'front4_protected': True} | outside_front4_or_any_high=403, outside_front4_or_pair_tail_high=805, outside_front4_all=3534 |
| 26003 | near | repeat_safe | 387551 | {'raw_high': False, 'tail_high': False, 'pair_high': True, 'front4_protected': True} | outside_front4_all=600, outside_front4_any_high=12139, outside_front4_pair_or_tail_high=25694 |
| 26003 | best_truth | repeat_safe | 387551 | {'raw_high': False, 'tail_high': False, 'pair_high': True, 'front4_protected': True} | outside_front4_all=600, outside_front4_any_high=12139, outside_front4_pair_or_tail_high=25694 |
| 26004 | near | clean_release_adjusted | 2731414 | {'raw_high': False, 'tail_high': True, 'pair_high': False, 'front4_protected': True} | outside_front4_all=3513, outside_front4_any_high=730344, outside_front4_pair_or_tail_high=889782 |
| 26004 | best_truth | clean_release_adjusted | 2731414 | {'raw_high': False, 'tail_high': True, 'pair_high': False, 'front4_protected': True} | outside_front4_all=3513, outside_front4_any_high=730344, outside_front4_pair_or_tail_high=889782 |
| 26006 | near | tail_structure_first | 1022750 | {'raw_high': False, 'tail_high': True, 'pair_high': False, 'front4_protected': True} | outside_front4_all=2453, outside_front4_any_high=9885, outside_front4_pair_or_tail_high=61236 |
| 26006 | best_truth | entity_structure_first | 602100 | {'raw_high': False, 'tail_high': True, 'pair_high': False, 'front4_protected': True} | outside_front4_all=2006, outside_front4_any_high=6031, outside_front4_pair_or_tail_high=26576 |
| 26010 | near | baseline_window | 1790335 | {'raw_high': True, 'tail_high': False, 'pair_high': False, 'front4_protected': True} | outside_front4_or_pair_tail_high=2125, outside_front4_all=3180, outside_front4_any_high=170533 |
| 26010 | best_truth | tail_structure_first | 1349014 | {'raw_high': True, 'tail_high': False, 'pair_high': False, 'front4_protected': True} | outside_front4_or_pair_tail_high=715, outside_front4_all=3722, outside_front4_any_high=64445 |
| 26030 | near | entity_structure_first | 9130281 | {'raw_high': False, 'tail_high': False, 'pair_high': False, 'front4_protected': True} | outside_front4_or_any_high=2888, outside_front4_or_pair_tail_high=3183, outside_front4_all=6708 |
| 26030 | best_truth | clean_release_adjusted | 4643680 | {'raw_high': False, 'tail_high': False, 'pair_high': False, 'front4_protected': True} | outside_front4_or_any_high=1398, outside_front4_or_pair_tail_high=1612, outside_front4_all=4785 |
| 26033 | near | baseline_window | 908689 | {'raw_high': True, 'tail_high': False, 'pair_high': False, 'front4_protected': True} | outside_front4_or_pair_tail_high=1519, outside_front4_all=2567, outside_front4_any_high=2567 |
| 26033 | best_truth | baseline_window | 908689 | {'raw_high': True, 'tail_high': False, 'pair_high': False, 'front4_protected': True} | outside_front4_or_pair_tail_high=1519, outside_front4_all=2567, outside_front4_any_high=2567 |

## Reading

- *_anywhere filters are aggressive hard kills and may kill the truth ticket.
- outside_front4_* filters protect tickets sharing at least 4 front-zone numbers with the current near-hit skeleton.
- outside_front4_all is an upper-bound skeleton-only filter, not a production rule by itself.
- A filter is only promotable if it moves truth ranks forward while killing zero right-tail truth tickets in broader history.
