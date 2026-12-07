# 复现指南

## 1. 准备环境

```bash
git clone <repo-url>
cd structured-evidence-extraction
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

实验环境：

- 1–4 张 NVIDIA L40S（48GB）；
- vLLM 0.19.1；
- Transformers 4.56.1；
- PyTorch 2.8.0；
- Python 3.10+。

不同 CUDA 驱动请选择匹配的 PyTorch/vLLM 版本。`requirements.txt` 只给下限。

---

## 2. 放置语料

语料不入库。将 `date_ecology_v3(1).jsonl` 放在任意路径，运行时通过 `--input` 指定：

```bash
export CORPUS=/data/date_ecology_v3.jsonl
```

校验 SHA-256（与清单中的 `input_sha256` 一致）：

```bash
sha256sum "$CORPUS"
# 5f1cd605c68a8c5f1f0b6b1f2722c7072e3b2562879b4617fcb33f2cfc90f7f1
```

如果使用其他语料，请同时替换 `data/manifests/` 中清单的哈希与 UUID，或直接用 `--input` 跑全量（不使用 `--manifest`）。

---

## 3. 基础管线

```bash
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_USE_FLASHINFER_SAMPLER=0

python ecology_delivery/extract.py \
  --input "$CORPUS" \
  --model /models/Qwen3.8-27B-FP8 \
  --mode evidence \
  --context 5120 --max-output 1100 \
  --gpu-fraction 0.90 \
  --output runs/baseline
```

输出：`runs/baseline/evidence_*.jsonl` 与 `*.metrics.json`。

---

## 4. 最终算法

以开发清单 19 为例（5 组 × 20 篇，已带标签）：

```bash
python ecology_generalization/run_groups.py \
  --input "$CORPUS" \
  --model /models/Qwen3.8-27B-FP8 \
  --variant activity_calibrated_windows \
  --manifest data/manifests/dev_manifest_19.json \
  --output runs/dev19 \
  --label dev19_calibrated \
  --context 5120 --max-output 1100 \
  --max-concurrent-sequences 20 \
  --gpu-fraction 0.90 --compact-json --text-only
```

常用参数：

| 参数 | 作用 |
|---|---|
| `--variant` | `activity_evidence` / `activity_guarded_windows` / `activity_calibrated_windows` |
| `--manifest` | 五组冻结清单；省略则跑全量 |
| `--shards` / `--shard` | 数据并行分片 |
| `--tensor-parallel` | 单模型多卡张量并行 |
| `--max-concurrent-sequences` | 同时在跑的序列数，默认 20（benchmark）/32（全量） |
| `--compact-json` | 启用 xgrammar 紧凑 JSON 约束 |
| `--text-only` | 关闭多模态输入 |
| `--mtp-draft-tokens` / `--suffix-draft-tokens` | 投机解码（可选） |
| `--retry-length-stops` | 长度截断样本重试 |

### 多卡全量

```bash
bash ecology_generalization/run_full_candidate.sh \
  python "$CORPUS" /models/Qwen3.8-27B-FP8 \
  activity_calibrated_windows \
  results/released_full_budget_replay.json \
  runs/full
```

脚本会检查 4 张 L40S 是否空闲；也可用 `run_groups.py --shards 4 --shard N` 手动分片。

---

## 5. 评分

```bash
python ecology_generalization/score_groups.py \
  --input "$CORPUS" \
  --manifest data/manifests/dev_manifest_19.json \
  --gold data/labels/gold_dev19.tsv \
  --runs runs/dev19 \
  --output results/dev19_scores.json
```

输出包括：

- `accuracy_mean`：五组状态准确率均值；
- `accuracy_sample_std`：组间样本标准差；
- `sum_seconds`：五组耗时之和；
- `reference_hit_rate`：证据段落命中金标锚点的比例；
- `supported_positive_rate`：证据命中且状态为 yes 的比例；
- `by_field`：逐类混淆矩阵；
- `judgments`：逐篇诊断。

准确率定义：100 篇 × 4 字段 = 400 个状态，正确数 / 400。解析失败四类全错。

---

## 6. 复现报告中的数值

`results/report_results_final.json` 保存了 100 篇消融与三模型的汇总指标。该实验使用的冻结消融清单与最终种子标签未随仓库提交（涉及逐篇标注与正文派生内容），因此无法仅凭本仓库逐位复算 98.75% 这一格；可复现的是：

- 算法流程与消融开关；
- 开发集 19 的五组评分（`dev_manifest_19.json` + `gold_dev19.tsv`）；
- 三个种子清单的推理（`final_manifest_11/42/999.json`，标签需按 `assemble_final_gold.py` 的格式提供）。

若你有对应的 `gold_final_{seed}.tsv`，把上面的 `--manifest/--gold` 换成种子文件即可：

```bash
python ecology_generalization/score_groups.py \
  --input "$CORPUS" \
  --manifest data/manifests/final_manifest_42.json \
  --gold /path/to/gold_final_42.tsv \
  --runs runs/final_42 \
  --output results/final_42_scores.json
```

---

## 7. GGUF / llama.cpp

```bash
python ecology_generalization/run_qwen36_gguf.py \
  --server /opt/llama.cpp/build/bin/llama-server \
  --gguf /models/qwen.gguf \
  --tokenizer /models/qwen-tokenizer \
  --input "$CORPUS" \
  --output runs/gguf \
  --slots 8 --context 5120 --max-output 1100
```

该入口不依赖 vLLM，但仍使用 Transformers 分词器与同一套 messages/schema。

---

## 8. 常见问题

**OOM**

- 降低 `--max-concurrent-sequences`；
- 降低 `--context` 或 `--evidence-chars`；
- 提高 `--gpu-fraction` 前先确认没有其他进程占用显存。

**vLLM 启动失败**

- 检查 CUDA 与 PyTorch 版本；
- 设置 `VLLM_USE_FLASHINFER_SAMPLER=0`；
- 离线环境设置 `HF_HUB_OFFLINE=1`，并确保模型目录含 tokenizer。

**找不到模块**

- 从仓库根目录运行；
- 脚本会按 `Path(__file__).parent.parent` 自动把 `ecology_delivery` / `ecology_iteration` 加入 `sys.path`；
- 交互式运行时设置：

```bash
export PYTHONPATH="$PWD/ecology_delivery:$PWD/ecology_iteration:$PWD/ecology_generalization"
```

**清单哈希不匹配**

- 语料被替换或换行符改变；
- 重新生成清单，或去掉 `--manifest` 跑全量。
