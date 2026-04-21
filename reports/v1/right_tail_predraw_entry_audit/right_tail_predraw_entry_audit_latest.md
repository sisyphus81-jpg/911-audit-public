# 右尾赛前入口穷举审计

- created_at: 2026-04-21T02:11:45
- source_file: E:\911\data\raw\dlt_clean_20260420_26041_merged.json
- source_hash: 791d644c175874820b930fdb7db4055911723dae372fc2ae436578d17a323364
- period: 2007-05-30 ~ 2026-04-18
- issue_count: 2859
- label_key: label_right_tail_k500
- label_positive_count: 527
- label_positive_rate: 0.18433
- topk_levels: [1, 5, 20, 100, 500]
- score_device: gpu

## 结论口径

- 标签：事后看当前候选池 topK 是否出现 4+ 前区或高等级候选。
- 信号：只用开奖前已经存在的候选池形态特征，不使用 front_hits、back_hits、中奖金额、开奖结果。
- walk-forward：每个目标年只用该年之前历史选规则，再测该年。

## 最强样本内规则

- rule: k20_front_entropy ge 3.701172 AND k500_front_high_count_avg ge 1.38
- precision: 0.22561
- recall: 0.702087
- f1: 0.341486
- lift: 1.223944
- tp/fp/fn/tn: 370/1270/157/1062

## 2025-2026 留出验证

- rule: k500_front_high_count_avg ge 1.38 AND k20_front_entropy ge 3.701441
- precision: 0.3
- recall: 0.257143
- f1: 0.276923
- lift: 1.637143
- tp/fp/fn/tn: 9/21/26/135

## 逐年前推验证

- precision: 0.202035
- recall: 0.484321
- f1: 0.285128
- lift: 1.190387
- tp/fp/fn/tn: 139/549/148/855

## 年度右尾标签率

| year | issues | right_tail | rate |
|---:|---:|---:|---:|
| 2007 | 93 | 18 | 0.193548 |
| 2008 | 154 | 30 | 0.194805 |
| 2009 | 153 | 39 | 0.254902 |
| 2010 | 153 | 25 | 0.163399 |
| 2011 | 154 | 23 | 0.149351 |
| 2012 | 154 | 37 | 0.24026 |
| 2013 | 153 | 36 | 0.235294 |
| 2014 | 154 | 32 | 0.207792 |
| 2015 | 153 | 20 | 0.130719 |
| 2016 | 154 | 24 | 0.155844 |
| 2017 | 153 | 27 | 0.176471 |
| 2018 | 154 | 26 | 0.168831 |
| 2019 | 150 | 22 | 0.146667 |
| 2020 | 134 | 29 | 0.216418 |
| 2021 | 150 | 30 | 0.2 |
| 2022 | 150 | 27 | 0.18 |
| 2023 | 150 | 27 | 0.18 |
| 2024 | 152 | 20 | 0.131579 |
| 2025 | 150 | 28 | 0.186667 |
| 2026 | 41 | 7 | 0.170732 |

## Top Rules

| rank | type | rule | precision | recall | f1 | lift | tp | fp |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1 | and | k20_front_entropy ge 3.701172 AND k500_front_high_count_avg ge 1.38 | 0.22561 | 0.702087 | 0.341486 | 1.223944 | 370 | 1270 |
| 2 | and | k20_front_entropy ge 3.701172 AND k500_front_high_count_avg ge 1.379906 | 0.22561 | 0.702087 | 0.341486 | 1.223944 | 370 | 1270 |
| 3 | and | k500_front_high_count_avg ge 1.38 AND k20_front_entropy ge 3.701441 | 0.22561 | 0.702087 | 0.341486 | 1.223944 | 370 | 1270 |
| 4 | and | k500_front_high_count_avg ge 1.38 AND k20_front_entropy ge 3.701394 | 0.22561 | 0.702087 | 0.341486 | 1.223944 | 370 | 1270 |
| 5 | and | k500_front_high_count_avg ge 1.379906 AND k20_front_entropy ge 3.701441 | 0.22561 | 0.702087 | 0.341486 | 1.223944 | 370 | 1270 |
| 6 | and | k500_front_high_count_avg ge 1.379906 AND k20_front_entropy ge 3.701394 | 0.22561 | 0.702087 | 0.341486 | 1.223944 | 370 | 1270 |
| 7 | and | k500_front_high_count_avg ge 1.38 AND k20_front_entropy ge 3.69871 | 0.225395 | 0.703985 | 0.341463 | 1.222778 | 371 | 1275 |
| 8 | and | k500_front_high_count_avg ge 1.379906 AND k20_front_entropy ge 3.69871 | 0.225395 | 0.703985 | 0.341463 | 1.222778 | 371 | 1275 |
| 9 | and | k20_front_entropy ge 3.708441 AND k500_front_high_count_avg ge 1.38 | 0.226345 | 0.694497 | 0.341418 | 1.227933 | 366 | 1251 |
| 10 | and | k20_front_entropy ge 3.708441 AND k500_front_high_count_avg ge 1.379906 | 0.226345 | 0.694497 | 0.341418 | 1.227933 | 366 | 1251 |
| 11 | and | k20_front_entropy ge 3.701172 AND k500_front_high_count_avg ge 1.379787 | 0.225472 | 0.702087 | 0.341328 | 1.223198 | 370 | 1271 |
| 12 | and | k20_front_entropy ge 3.701101 AND k500_front_high_count_avg ge 1.38 | 0.225472 | 0.702087 | 0.341328 | 1.223198 | 370 | 1271 |
| 13 | and | k20_front_entropy ge 3.701101 AND k500_front_high_count_avg ge 1.379906 | 0.225472 | 0.702087 | 0.341328 | 1.223198 | 370 | 1271 |
| 14 | and | k500_front_high_count_avg ge 1.379787 AND k20_front_entropy ge 3.701441 | 0.225472 | 0.702087 | 0.341328 | 1.223198 | 370 | 1271 |
| 15 | and | k500_front_high_count_avg ge 1.379787 AND k20_front_entropy ge 3.701394 | 0.225472 | 0.702087 | 0.341328 | 1.223198 | 370 | 1271 |
| 16 | and | k500_front_high_count_avg ge 1.38 AND k20_front_entropy ge 3.698703 | 0.225258 | 0.703985 | 0.341306 | 1.222036 | 371 | 1276 |
| 17 | and | k500_front_high_count_avg ge 1.379906 AND k20_front_entropy ge 3.698703 | 0.225258 | 0.703985 | 0.341306 | 1.222036 | 371 | 1276 |
| 18 | and | k500_front_high_count_avg ge 1.379787 AND k20_front_entropy ge 3.69871 | 0.225258 | 0.703985 | 0.341306 | 1.222036 | 371 | 1276 |
| 19 | and | k500_front_high_count_avg ge 1.38 AND k20_front_entropy ge 3.713208 | 0.22665 | 0.690702 | 0.341303 | 1.229587 | 364 | 1242 |
| 20 | and | k500_front_high_count_avg ge 1.38 AND k20_front_entropy ge 3.712338 | 0.22665 | 0.690702 | 0.341303 | 1.229587 | 364 | 1242 |
