# 基于结构化科学文献的证据抽取与溯源校准算法

从结构化科学文献中抽取四类研究证据，并为每条结论给回原文段落、字符区间与引文锚点。

本项目面向生态与生命科学领域的全文文献，输入为带段落坐标与引文标注的 JSONL，输出为结构化的四类判断和条目级证据：

1. **新采数据**：是否通过实验、观测、测量、调查、问卷等新获取数据；
2. **已有数据**：是否使用公共数据库、已发表数据、遥感/统计年鉴等既有数据；
3. **模拟/计算数据**：是否产生或使用模型模拟、再分析、插值融合等计算产物；
4. **AI 使用**：是否使用机器学习、深度学习或生成式 AI，并给出类别、方法、用途与证据。

每条肯定判断都带有“什么数据—干什么用—来源哪里”，以及可回查的证据段落和 C/I 引文坐标。

---

## 核心特性

- **四路相关性重排**：新采 / 已有 / 计算 / AI 各自排序，按名次交替取证，8,750 字符预算内保证四类都进入上下文。
- **产物与来源重排**：模拟计算方向奖励“方法 + 对象 + 生成动作”共现；已有数据方向识别外部库、前序研究、病历与档案线索。
- **受控句子窗口**：长段按完整句边界裁剪，含来源线索的段 ≤550 字符，普通段 ≤345 字符，窗口外引文自动剔除。
- **双路引文索引**：结构化 `C` 键 + 正文扫描 `I` 键，支持方括号数字引文与作者年份引文。
- **受限贪心解码**：xgrammar 编译 JSON Schema，`temperature=0`，`minItems=1` / `maxItems=3`，输出结构可解析。
- **无标签后验校准**：对“纯病历/爬取误归新采”“地理编码/招募名录误报”等做规则纠偏，不接触测试标签。
- **坐标级核验**：每条证据保留 `paragraph_idx / ordinal / start / end`，引文区间必须落在证据区间内。

---

## 方法流程

```text
JSONL 全文
  │
  ├─ 1. 预检：题录、正文、参考文献完整性
  ├─ 2. 噪音过滤 + C/I 双路引文坐标索引
  ├─ 3. 四类相关性打分与交替排序（8,750 字符预算）
  ├─ 4. 受控来源句子窗口裁剪（≤550 / ≤345 字符）
  ├─ 5. 组装 messages + Chat Template + 分词
  ├─ 6. vLLM 受限贪心解码（xgrammar JSON Schema）
  ├─ 7. 后验校准 + E 编号 / 坐标 / 引文核验
  └─ 8. 结构化 JSONL 落盘
```

排序分数（节选）：

```text
r_已有 = r0_已有 + 2.5·I(取得动作) + 1.3·I(来源章节) + 3.5·I(来源线索)
r_计算 = r0_计算 + 2.8·I(计算动作) + 1.5·I(计算章节) + 4.0·I(产物关系)
```

其中 `r0` 为基础词法分：章节起评分 + 对象词对数分 + 动作词封顶分。

更完整的公式、提示词结构和校准规则见 [docs/METHOD.md](docs/METHOD.md)。

---

## 仓库结构

```text
.
├── ecology_delivery/            # 基础抽取与评分
│   ├── extract.py               # 索引、选择、messages、validate
│   ├── evaluate.py              # 结果合并、坐标核验、条目级 P/R/F1
│   └── run_remote.sh            # 多卡分片运行
├── ecology_iteration/           # 早期迭代与角色化排序
│   ├── replay.py                # relation_score、交替选择
│   ├── evidence_guard.py        # 证据守卫
│   └── run_*.py / score_round.py
├── ecology_generalization/      # 最终算法与消融
│   ├── provenance_decision.py   # 四类重排、交替取证
│   ├── calibrated_provenance.py # 后验校准
│   ├── passage_windows.py       # 句子窗口裁剪
│   ├── source_cues.py           # 来源线索与提示
│   ├── run_groups.py            # vLLM 运行入口
│   ├── run_qwen36_gguf.py       # llama.cpp / GGUF 入口
│   ├── score_groups.py          # 分组评分
│   └── report_matrix.py         # 消融与种子实验编排
├── data/
│   ├── labels/                  # gold.tsv 与开发集标签
│   └── manifests/               # 冻结样本清单（行号 + UUID + 哈希）
├── docs/                        # 方法、数据格式、复现、实验笔记
├── results/                     # 汇总指标（不含逐篇正文）
├── requirements.txt
└── README.md
```

> 原始语料 `date_ecology_v3(1).jsonl`、逐篇抽取结果、模型权重与 PPT/PDF 不在仓库中，避免提交大文件与正文内容。

---

## 环境要求

- Linux + NVIDIA GPU（实验使用 L40S 48GB）
- Python 3.10+
- CUDA 与 PyTorch 匹配
- vLLM（实验环境 0.19.1）
- Transformers（实验环境 4.56.1）

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

GGUF 路径使用 `llama.cpp` 的 `llama-server` 可执行文件，不属于 Python 依赖；通过 `run_qwen36_gguf.py --server /path/to/llama-server` 指定。

---

## 数据格式

输入 JSONL 每行一篇文献，关键字段：

```json
{
  "uuid": "…",
  "content": {
    "title": "…",
    "paragraphs": [
      {
        "paragraph_idx": 17,
        "type": "body_div",
        "paragraph": "正文……",
        "cite": [
          {"start": 1781, "end": 1794, "text": "(IATA, 2017b)", "ref_id": "…"}
        ]
      }
    ],
    "references": [
      {"ref_id": "…", "ref_idx": 12, "authors": [{"last": "IATA"}], "year": 2017, "ref_text": "…"}
    ]
  },
  "records": {"article": {"title": "…", "doi": "…"}}
}
```

- `paragraph_idx` 是段落序号，`ordinal` 是 `content.paragraphs` 数组下标；
- 证据坐标 `[start, end)` 是 `paragraph` 字符串的字符区间，起点包含、终点排除；
- `C{ordinal}_{i}` 来自结构化 `cite`，`I{ordinal}_{i}` 来自正文正则补扫。

完整字段说明见 [docs/DATA_FORMAT.md](docs/DATA_FORMAT.md)。

---

## 快速开始

### 1. 基础抽取（单模型，vLLM）

```bash
python ecology_delivery/extract.py \
  --input /path/to/date_ecology_v3.jsonl \
  --model /path/to/Qwen3.8-27B-FP8 \
  --mode evidence \
  --context 5120 --max-output 1100 \
  --gpu-fraction 0.90 \
  --output runs/baseline
```

### 2. 最终算法（分组 / 消融 / 种子实验）

```bash
python ecology_generalization/run_groups.py \
  --input /path/to/date_ecology_v3.jsonl \
  --model /path/to/Qwen3.8-27B-FP8 \
  --variant activity_calibrated_windows \
  --manifest data/manifests/dev_manifest_19.json \
  --output runs/dev19 \
  --context 5120 --max-output 1100 \
  --max-concurrent-sequences 20 \
  --gpu-fraction 0.90 --compact-json --text-only
```

常用变体：

| 变体 | 说明 |
|---|---|
| `activity_evidence` | 四类重排，无窗口/无校准 |
| `activity_guarded_windows` | 产物 + 来源 + 保来源窗口 |
| `activity_calibrated_windows` | 在 guarded 基础上加入后验校准与双阈值窗口 |

### 3. 评分

```bash
python ecology_generalization/score_groups.py \
  --input /path/to/date_ecology_v3.jsonl \
  --manifest data/manifests/dev_manifest_19.json \
  --gold data/labels/gold_dev19.tsv \
  --runs runs/dev19 \
  --output results/dev19_scores.json
```

### 4. GGUF / llama.cpp

```bash
python ecology_generalization/run_qwen36_gguf.py \
  --server /path/to/llama-server \
  --gguf /path/to/model.gguf \
  --tokenizer /path/to/tokenizer \
  --input /path/to/date_ecology_v3.jsonl \
  --output runs/gguf \
  --slots 8 --context 5120 --max-output 1100
```

---

## 评测口径

- 每篇文献 4 个字段：`new / prior / computed / ai`，每个字段取 `yes / no / unclear`；
- 100 篇 × 4 字段 = **400 个状态**；
- 准确率 = 与参考标签一致的状态数 / 400；
- 无法解析的输出，四个字段均记为错误；
- 五组（每组 20 篇）分别计算后再取平均，并报告组间样本标准差；
- 时间包含证据准备、分词、推理、校验和写出，不含模型初始化与语料装载。

---

## 实验结果

100 篇消融集，Qwen3.8-27B，单张 L40S：

| 配置 | 准确率 | 时间（s/100 篇） |
|---|---:|---:|
| 完整算法 | **98.75%** | 118.25 |
| 移除产物重排 | 98.25% | 120.00 |
| 移除来源提示 | 95.25% | 112.00 |
| 移除证据窗口 | 97.00% | 134.50 |

三随机种子（11 / 42 / 999，各 100 篇）均值：

| 模型 | 准确率 | 时间（s/100 篇） |
|---|---:|---:|
| Qwen3-30B-A3B | 84.08% | 29.58 |
| Qwen3.6-35B-A3B | 92.67% | 40.54 |
| Qwen3.8-27B | **95.08%** | 111.23 |

> 具体数值与分组记录见 `results/report_results_final.json` 和 `docs/experiments-generalization.md`。

---

## 引文回溯

每条数据条目的 `citations` 可能包含：

```json
{
  "id": "I17_2",
  "marker": "(IATA, 2017b)",
  "author": "IATA",
  "year": 2017,
  "start": 1781,
  "end": 1794,
  "paragraph_idx": 17,
  "ref_id": null
}
```

- `C` 键来自结构化引文，带 `ref_id / ref_index / title`，可继续跳到参考文献表；
- `I` 键来自正文补扫，只保证回到正文引文文字，`ref_id` 为空；
- 核验时断言 `paragraph[start:end] == marker`，且引文区间落在证据区间内；
- 当前回溯范围是“被选中的证据窗口”，不是全文所有引文；跨文献引文网络尚未构建。

---

## 已知限制

- 只支持结构化 JSONL 输入，不直接解析 PDF；
- 坐标是“段落序号 + 字符偏移”，不是 PDF 页码；
- `I` 键没有参考文献表 `ref_id`，需要额外做作者年份消歧；
- 句子窗口与 8,750 字符预算会丢弃窗口外引文；
- AI 条目不挂引文；
- 最终输出为单次确定性推理，没有官方三票一致性/人工复核层。

---

## 数据与复现

原始语料约 58 MB，未提交到 Git。运行时通过 `--input` 传入路径即可。逐篇输出、日志、模型权重均被 `.gitignore` 排除。

如需复现实验，请准备：

1. `date_ecology_v3(1).jsonl`（或同 schema 的语料）；
2. Qwen3.8-27B-FP8 权重与匹配的 vLLM 环境；
3. `data/manifests/` 中对应的冻结清单；
4. `data/labels/` 中对应的 gold TSV。

更完整的复现步骤见 [docs/REPRODUCE.md](docs/REPRODUCE.md)。
