# README_FOR_GPT

## 项目目标

本包用于外部项目军师复核 RightTail Mainline v1/v2。重点不是只看结论，而是复现 v1 backtest/predict，审计 dummy 污染，审计 blocker 过拟合，以及审计 layer2 召回成本。

## 当前主线 v1 定义

- 入口：`scripts/run_right_tail_mainline_v1.py`。
- layer1：候选池 entry，使用 topK ticket 候选识别 right-tail entry 期。
- layer2：front4 skeleton 大切，按 `clean_release_adjusted` 的 top front5 support 保护 topN front4 skeleton，默认 support_window=5000、skeleton_level=2000。
- layer3：front4 blocker，默认使用 `front4_iterative_blocker_sweeper_latest.json` 作为 hard blocker。
- layer4：在剩余 front5 空间内生成/排序 ticket，后区不在 layer2 阶段裁剪。

## v1 报告

- `reports/v1/right_tail_mainline_v1/*latest*`
- `reports/v1/right_tail_predraw_entry_audit/*latest*`
- `reports/v1/right_tail_structure_miner/*latest*`
- `reports/v1/right_tail_samples/*latest*`
- `reports/v1/window_combo_entity_feature_exact/*latest*`

## v2 报告

- `reports/v2/dummy_guard_audit_latest.md/json`
- `reports/v2/layer2_recall_cost_curve_latest.md/json`
- `reports/v2/layer2_recall_cost_curve_rows_latest.jsonl`
- `reports/v2/blocker_ablation_soft_rerank_latest.md/json`
- `reports/v2/blocker_ablation_soft_rerank_rows_latest.jsonl`

## 数据源和 dummy 隔离

- 真实历史源：`data/raw/dlt_clean_20260420_26041_merged.json` 和同名 CSV。
- dummy 文件：`data/quarantine/dlt_clean_20260420_26042_dummy_for_prediction.json`。
- dummy 已在包内隔离到 quarantine。formal train/backtest/predict 不应读取 quarantine。

## 一键复现 v1 backtest

```powershell
$env:PYTHONPATH=(Get-Location).Path
python scripts\run_right_tail_mainline_v1.py --mode backtest --source-file data\raw\dlt_clean_20260420_26041_merged.json --phase verify2025 --start 2025-01-01 --end 2025-12-31 --topk-levels 1,5,20,100,500 --prediction-topk 500 --skeleton-level 2000 --support-window 5000 --blocker-policy latest_iterative --score-device cpu
```

## 一键复现 v2 三个实验

```powershell
$env:PYTHONPATH=(Get-Location).Path
python scripts\run_gptpro_v2_audit.py --reports-only
```

## 当前最大 10 个风险

1. 旧 latest v1 backtest 曾指向 dummy 源，必须以本包内 dummy guard 为准复核。
2. hard blocker 在样本上存在 all_killed，可能把 layer2 召回完全抹掉。
3. blocker 来自小样本迭代搜索，存在严重过拟合风险。
4. layer2 成本随 front4 topN 快速上升，需要看 front5/ticket 成本曲线而不是只看召回。
5. A exact skeleton protected 与 B front5 overlap 容易混淆，报告已分开统计。
6. GPU/CPU 排序必须持续回归测试，尤其在分数并列或 float32 精度边界。
7. 缓存文件可能掩盖源码变更，外部复核建议清缓存重跑关键链路。
8. 无 Git 仓库上下文时不能确认提交一致性，本包记录了该事实。
9. 历史开奖数据口径变化会直接改变所有排名和 blocker 结论。
10. predraw entry label 仍是 post-result label 的训练/审计视角，不能直接当作真实预测成功率。
