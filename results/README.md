# 结果文件

## report_results_final.json

最终报告的汇总指标，包含：

- 100 篇消融集上三种模型的 `full / no_product / no_source / no_window`；
- 每组 20 篇的准确率、`reference_hit_rate`、`supported_positive_rate`、耗时；
- `accuracy_mean`、`accuracy_sample_std`、`sum_seconds`。

对应报告表格：

| 配置（Qwen3.8-27B） | 准确率 | 时间（s/100 篇） |
|---|---:|---:|
| full | 98.75% | 118.25 |
| no_product | 98.25% | 120.00 |
| no_source | 95.25% | 112.00 |
| no_window | 97.00% | 134.50 |

## report_results_comparison.json

早期三模型对照版本的汇总指标，字段结构与上表相同，用于报告对比章节。

## 说明

- 结果文件只含汇总统计与分组记录，不含论文正文或逐篇证据文本；
- 逐篇输出（`evidence_*.jsonl`、`group_*.jsonl`）被 `.gitignore` 排除；
- 复现命令见 `docs/REPRODUCE.md`。

## released_full_budget_replay.json

四卡全量运行的计时基线（JSON 摘要），供 `run_full_candidate.sh` / `check_full_budget.py` 的 `--baseline` 参数使用。包含 1,000 篇的四分片耗时、输入 token 统计与校验结果。
