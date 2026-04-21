# RightTail Mainline v1 当前风险审计草稿

生成时间：2026-04-21 19:51:57 +09:00

性质：只读审计草稿。本文只引用现有 latest 报告，不运行 backtest/predict，不覆盖任何 latest 文件。

## 结论

当前证据不支持把 latest iterative hard blocker 作为默认主线。它在样本和当前预测上都出现明显 all_killed 风险，且会把 layer2 已保住的召回空间直接清空。下一步应做 `none / soft / hard` 三档 blocker 对照，默认策略不应直接 hard。

## 证据 1：hard blocker 当前不适合作为默认主线

来源：`reports/v2/blocker_ablation_soft_rerank_latest.json`

- `latest_iterative_hard_blocker`：`truth_survives_count=4/35`。
- `latest_iterative_hard_blocker`：`all_killed_count=17`。
- 对照 `no_blocker`：`truth_survives_count=18/35`，`all_killed_count=0`。
- 对照 `soft_penalty_reranker`：`truth_survives_count=18/35`，`all_killed_count=0`。

来源：`reports/v1/right_tail_mainline_v1/right_tail_mainline_v1_backtest_latest.json`

- v1 backtest 的 `blocker_status_counts` 包含 `all_killed=15`。

判断：hard blocker 的样本生存率和 all_killed 频率都不可接受，不适合作为默认主线策略。

## 证据 2：layer2 top2000 只保住 18/35 exact front4

来源：`reports/v2/layer2_recall_cost_curve_latest.json`

- top2000：`sample_issue_count=35`。
- top2000：`exact_true_front4_protected_count=18`。
- top2000：`truth_front4_present_in_surviving_front5_count=35`。
- top2000：`avg_surviving_front5_count=46021.6`。
- top2000：`avg_surviving_ticket_count=3037425.6`。

判断：必须区分两个概念。A 是真实 front4 骨架本身被保护，top2000 只有 18/35；B 是生存 front5 空间偶然包含 4 个真实前区号，top2000 是 35/35。B 不能替代 A，当 hard blocker 再次裁剪时，A 的不足会被进一步放大。

## 证据 3：predraw 审计不足以做硬入口

来源：`reports/v1/right_tail_predraw_entry_audit/right_tail_predraw_entry_audit_latest.json`

- 全量 best rule：`precision=0.22561`，`recall=0.702087`，`lift=1.223944`。
- 全量 best rule：`tp=370`，`fp=1270`。
- 2025/2026 holdout selected rule：`precision=0.3`，`recall=0.257143`，`lift=1.637143`。

判断：predraw 规则可作为提示或分层信号，但精度和 false positive 规模不足以承担硬入口职责。尤其当后续 hard blocker 已有 all_killed 风险时，入口层再硬化会放大误杀。

## 证据 4：predict 26042 当前 all_killed / ticket_rows=0

来源：`reports/v1/right_tail_mainline_v1/right_tail_mainline_v1_predict_latest.json`

- `source_latest_issue=26041`。
- `prediction_issue_id=26042`。
- `mainline.summary.blocker_status_counts={'all_killed': 1}`。
- `row_counts.ticket_rows=0`。

判断：当前 26042 预测在主线 hard blocker 下没有生存 ticket。该事实本身足以说明 hard blocker 不能作为默认预测策略直接输出。

## 下一步建议

1. 不默认 hard blocker。
2. 建立 `none / soft / hard` 三档 blocker 对照，固定同一 entry、layer2 和排序输入。
3. soft blocker 只能降分，不能硬杀，必须禁止 all_killed。
4. 每期输出 truth survival audit，并同时报告 exact front4 rank top3/top10/top50/top100。
5. 在没有稳定跨期证据前，hard blocker 只能作为审计对象或人工候选，不作为默认主线。
