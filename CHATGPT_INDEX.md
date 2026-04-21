# CHATGPT_INDEX

更新时间：2026-04-21 19:32:08
当前分支：main
当前 commit：3d91d18d7484ed749a2090bb220cde77b6e3078a

## 每次开工必读

1. 规则书.txt
2. 开发记录.txt
3. 项目总览.md
4. README_FOR_GPT.md
5. CHATGPT_INDEX.md

## 当前主线入口

- scripts/run_right_tail_mainline_v1.py
- scripts/run_gptpro_v2_audit.py

## 当前权威数据

- data/raw/dlt_clean_20260420_26041_merged.json
- data/raw/dlt_clean_20260420_26041_merged.csv

## dummy / quarantine

- data/quarantine/dlt_clean_20260420_26042_dummy_for_prediction.json

正式 train/backtest/predict 不准读取 quarantine。

## 当前关键报告

### v1
- reports/v1/right_tail_mainline_v1/right_tail_mainline_v1_backtest_latest.md
- reports/v1/right_tail_mainline_v1/right_tail_mainline_v1_backtest_latest.json
- reports/v1/right_tail_mainline_v1/right_tail_mainline_v1_predict_latest.md
- reports/v1/right_tail_mainline_v1/right_tail_mainline_v1_predict_latest.json

### v2
- reports/v2/dummy_guard_audit_latest.md
- reports/v2/dummy_guard_audit_latest.json
- reports/v2/layer2_recall_cost_curve_latest.md
- reports/v2/layer2_recall_cost_curve_latest.json
- reports/v2/blocker_ablation_soft_rerank_latest.md
- reports/v2/blocker_ablation_soft_rerank_latest.json

## 给 ChatGPT 的读取建议

不要先搜索。
优先按路径读取：

1. CHATGPT_INDEX.md
2. 规则书.txt
3. 开发记录.txt
4. 项目总览.md
5. README_FOR_GPT.md
6. MANIFEST_files.txt
7. MANIFEST_sha256.txt

如果搜索不到中文文件名，直接按路径读取。

重点：这个文件必须永远保持在根目录，名字不要变。

## 更新索引命令

```powershell
python scripts/update_chatgpt_context.py
git add CHATGPT_INDEX.md REPO_SNAPSHOT.json MANIFEST_files.txt MANIFEST_sha256.txt
git commit -m "Update ChatGPT context index"
git push
```

## 生成 ChatGPT 上下文包

```powershell
python scripts/build_chatgpt_context_pack.py
```
