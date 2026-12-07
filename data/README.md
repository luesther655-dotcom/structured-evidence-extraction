# 数据与标签说明

本目录只提交小体积、可复核的清单与标签；不包含原始全文、逐篇抽取结果或模型权重。

## labels/

| 文件 | 内容 |
|---|---|
| `gold.tsv` | 交付集的参考标签（状态 + 条目级锚点） |
| `gold_dev01.tsv` … `gold_dev22.tsv` | 开发轮次 1–22 的五组样本标签 |
| `gold_round1.tsv` … `gold_round3.tsv` | 早期迭代轮次的标签 |

最终评测使用的 `gold_final_11/42/999.tsv` 由独立复核后生成，未随仓库提交；格式与 `gold.tsv` 一致。

### 最终标签格式

```tsv
line	status	new	prior	computed	ai
622	ynny	0,3	17	14	-1
```

- `status` 四个字符依次对应 `new / prior / computed / ai`；
- `y=yes`，`n=no`，`u=unclear`；
- 每类列是判为 yes 的 `paragraph_idx` 列表。

### 开发标签格式

```tsv
line	group	kind	status_or_item	name_pattern	paragraphs	source_citation
1	challenge	status	ynnn
1	challenge	new	Household kitchen and personal CO measurements	\bCO\b|carbon monoxide	0,3,10,11
```

`status` 行给状态；条目行给名称正则、锚点段落与来源引用，用于条目级 P/R/F1。

## manifests/

| 文件 | 内容 |
|---|---|
| `dev_manifest_01.json` … `dev_manifest_22.json` | 开发轮次五组清单 |
| `final_manifest_11/42/999.json` | 三个最终随机种子各 100 篇 |
| `sample_manifest_round1/2/3.json` | 早期迭代清单 |

清单字段：

```json
{
  "seed": 42,
  "input_sha256": "…",
  "groups": {"group_1": [1, 7, 12], "group_2": []},
  "uuids": {"1": "…", "7": "…"}
}
```

- 每组 20 篇，组内互不重叠；
- `input_sha256` 用于校验语料；
- `uuids` 用于校验行号与文献身份。

## 未提交的内容

- `date_ecology_v3(1).jsonl`（约 58 MB，原始全文）；
- `extraction.jsonl` / `full_extraction.jsonl`（逐篇抽取结果）；
- 开发轮次的 `dev*_results.json`（单文件约 200–400 KB，累计数 MB）；
- 模型权重、GGUF、日志与 PPT/PDF。

这些文件由 `.gitignore` 排除，运行时通过 `--input` / `--output` 指定路径。
