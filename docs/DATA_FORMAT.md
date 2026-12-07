# 数据格式

## 1. 输入：结构化全文 JSONL

每行一篇文献。关键字段如下（只列出本项目使用的部分）：

```json
{
  "uuid": "6af89f7f559d9993917cba73c4eb82e1",
  "content": {
    "title": "Modelling airport catchment areas ...",
    "paragraphs": [
      {
        "paragraph_idx": 17,
        "type": "body_div",
        "paragraph": "…… calculated total outbound international travellers ... from IATA (IATA, 2017b).",
        "cite": [
          {
            "start": 1781,
            "end": 1794,
            "text": "(IATA, 2017b)",
            "ref_id": "ref_123"
          }
        ]
      }
    ],
    "references": [
      {
        "ref_id": "ref_123",
        "ref_idx": 12,
        "authors": [{"last": "IATA"}],
        "year": 2017,
        "ref_text": "IATA. (2017b). ..."
      }
    ]
  },
  "records": {
    "article": {
      "title": "Modelling airport catchment areas ...",
      "doi": "10.1016/j.sste.2020.100380"
    }
  }
}
```

要点：

- `content.paragraphs` 是段落数组；`paragraph_idx` 是业务序号，`ordinal` 是数组下标；
- `paragraph` 是纯文本；`cite` 是解析器给出的结构化引文；
- `start/end` 是相对于 `paragraph` 的字符偏移，`[start, end)`；
- `references` 以 `ref_id` 关联 `cite.ref_id`。

索引器还会在 `paragraph` 内正则补扫未收录的引文，形成 `I` 键。

---

## 2. 输出：抽取结果 JSONL

```json
{
  "line": 622,
  "uuid": "6af89f7f559d9993917cba73c4eb82e1",
  "title": "Modelling airport catchment areas ...",
  "declared_doi": "10.1016/j.sste.2020.100380",
  "disposition": "extracted",
  "identity_check": {},
  "evidence_input": [{"paragraph_idx": 17, "ordinal": 17, "start": 1343, "end": 1795}],
  "extraction": {
    "new": {"status": "no", "items": []},
    "prior": {
      "status": "yes",
      "items": [
        {
          "name": "IATA 2016 passenger flight itinerary data",
          "use": "Calculate airport attractiveness",
          "source": "International Air Transport Association",
          "evidence": [
            {"section": "2.1 Case Study 1", "type": "body_div",
             "paragraph_idx": 17, "ordinal": 17, "start": 1343, "end": 1795}
          ],
          "citations": [
            {"id": "I17_2", "marker": "(IATA, 2017b)", "ref_id": null,
             "ref_index": null, "author": "IATA", "year": 2017, "title": null,
             "origin": "inline_text", "paragraph_idx": 17, "ordinal": 17,
             "start": 1781, "end": 1794}
          ]
        }
      ]
    },
    "computed": {"status": "yes", "items": []},
    "ai": {"status": "no", "items": []}
  },
  "validation": {
    "invalid_evidence": 0,
    "invalid_citations": 0,
    "orphaned_items": 0
  },
  "error": null
}
```

字段：

| 字段 | 说明 |
|---|---|
| `extraction.{field}.status` | `yes / no / unclear` |
| `items[].name` | 数据或方法名称 |
| `items[].use` | 用途 |
| `items[].source` | 获取方式或来源 |
| `items[].evidence` | 证据段落与字符区间 |
| `items[].citations` | C/I 引文键、标记、作者年份、坐标 |
| `validation` | 越界证据、无效引文、孤立条目计数 |

AI 条目没有 `source/citations`，改为：

```json
{"name": "...", "category": "machine_learning", "use": "...", "data": "...", "evidence": [...]}
```

---

## 3. 参考标签 TSV

### 3.1 最终评测标签

```tsv
line	status	new	prior	computed	ai
622	ynny	0,3	17	14	-1
```

- `status`：四个字符，依次对应 `new / prior / computed / ai`；`y=yes / n=no / u=unclear`；
- 每类列：判为 `yes` 的证据段落 `paragraph_idx` 列表，逗号分隔；无则为空。

### 3.2 开发集标签

```tsv
line	group	kind	status_or_item	name_pattern	paragraphs	source_citation
1	challenge	status	ynnn
1	challenge	new	Household kitchen and personal CO measurements	\bCO\b|carbon monoxide	0,3,10,11
```

`status` 行给出四类状态；其余行给出条目级名称正则、锚点段落与来源引用，用于条目级 P/R/F1。

---

## 4. 冻结样本清单

`data/manifests/*.json`：

```json
{
  "seed": 42,
  "input_sha256": "5f1cd605c68a8c5f1f0b6b1f2722c7072e3b2562879b4617fcb33f2cfc90f7f1",
  "groups": {
    "group_1": [1, 7, 12, ...],
    "group_2": [...],
    "group_3": [...],
    "group_4": [...],
    "group_5": [...]
  },
  "uuids": {"1": "…", "7": "…"}
}
```

- 五组各 20 篇，组内互不重叠；
- `input_sha256` 用于校验语料未被替换；
- `uuids` 用于校验行号与文献身份。

---

## 5. 坐标约定

- `paragraph_idx`：业务段落序号（可用于回查原文）；
- `ordinal`：`content.paragraphs` 数组下标；
- `start / end`：`paragraph` 字符串内的字符偏移，左闭右开；
- 证据坐标是**裁剪后的句子窗口**坐标，不是整段坐标；
- 引文坐标必须是证据坐标的子区间。
