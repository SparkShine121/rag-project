# 检索分组键（group key）设计方案

> 状态：**已实现**（2026-11-27，feature/group-key）；本文档保留为设计快照。
>
> 2026-12-01 起 `max_chunks_per_note` 默认改为 0（不限），见 `2026-12-01-chunk-mode-unlimited-design.md`。
>
> 2026-12-02 起候选层相邻抑制移除，改为返回层 ±1 窗口去重，见 `2026-12-02-chunk-window-dedupe-design.md`。
>
> 背景：三次实测（求职 / 主要矛盾 / 抗战策略）显示，按 `source_id` 去重的候选选择会让同一长文（尤其 2480 块的 PDF）无法同时返回不同页；用户希望「同一 PDF 的不同页、同一笔记的不同段落」能各自成为结果，同时保持 `source_id` 的文件身份不变。

## 1. 目标

- 返回粒度**可配置**：默认按笔记（现状不变），可切换为按块/页。
- `source_id` 继续等于文件身份，同步、存储、移动检测、笔记浏览、引用语义全部不动。
- chunk 模式下，同一文件的不同页/段落可以各占一条结果。
- 不引入内容级去重：正文重复段落只要位于不同块，就不合并。

## 2. 非目标

- 修改 `source_id` 的生成规则，或迁移已有数据。
- section（章节）级分组——本方案预留扩展位，不实现。
- 跨笔记的相同内容合并。
- 检索前的关键词抽取 / 查询改写。

## 3. 现状回顾

```text
嵌入 → 混合召回 20 块（RRF）
     → 候选去重：按 source_id，每篇只留 1 块，最多 rerank_top_k=5 篇   ← 本次要改的是这里
     → 精排（≤5 对）→ 分数下限 min_rerank_score=0.01
     → 排序取 top_k
     → 聚合：按 source_id 再兜底去重一次，一篇一条，±1 邻块拼片段，token 预算裁剪
```

两处去重都只认 `source_id`，因此「一篇 = 一条结果」是硬约束。

## 4. 方案

### 4.1 新增配置（`ragdb.toml` / `Settings`）

| 键 | 默认 | 生效范围 | 说明 |
|---|---|---|---|
| `group_by` | `"note"` | 全局 | 结果分组粒度：`note`（现状）或 `chunk`（每块/页一条） |
| `max_chunks_per_note` | `2` | 仅 chunk 模式 | 同一篇笔记最多入选的块数，防长文垄断 |
| `snippet_token_cap` | `1200` | 仅 chunk 模式 | 单条片段 token 上限（字符近似截断）；0 = 不限制 |

全部带默认值，`group_by="note"` 时行为与当前完全一致，零迁移。

### 4.2 候选选择（`Retriever.search`）

**note 模式**：保持现状（按 `source_id` 去重、每篇留 RRF 最高块、最多 `rerank_top_k` 篇）。

**chunk 模式**：

```text
selected = []
per_note = Counter()
for hit in hits:                       # RRF 分降序的 20 块
    if per_note[hit.source_id] >= max_chunks_per_note:      continue
    if 同篇已有入选块与 hit 的 |Δchunk_index| <= 2:          continue   # 窗口不重叠
    selected.append(hit); per_note[hit.source_id] += 1
    if len(selected) >= rerank_top_k:                       break
```

两个约束的理由：

- **|Δ| ≤ 2 抑制**：片段窗口是 ±1 邻块；两个入选块相距 ≤2 时窗口必然重叠，返回会出现重复文字。要求间距 ≥3 即可保证窗口互不重叠，**无需事后合并窗口**。
- **每篇上限 2**：不设上限会重现 11-26 的单篇垄断（一篇占满 5 个精排名额），且 token 预算被同篇多段吃光。

候选总数仍受 `rerank_top_k` 约束，精排成本不变（≤5 对，约 100ms/对）。

### 4.3 精排与下限

不变。

### 4.4 聚合（`aggregate`）

**note 模式**：完全不变。

**chunk 模式**：

- 一条结果 = 一个入选块，`source_id` 可重复；页/段定位由 `heading_path` 承载。
- 片段 = 命中块 + ±1 邻块（与现在相同），**不启用 whole_note 规则**——否则短笔记被多块命中时会整篇重复多次。
- 每条片段先按 `snippet_token_cap` 截断，再计入总预算；预算耗尽即停。
- 结果总数仍受 `top_k` 约束：精排后按分数降序取前 `top_k` 条（与现状一致）。
- `score_rerank` 为该块自己的精排分，`score_dense` 为其 RRF 分。

为什么需要 `snippet_token_cap`：本次实测中毛选单条 ±1 窗口约 2500–3000 token，若沿用「每段按剩余预算整取」，第一条就会吃光 3000 预算，后面的结果永远拿不到额度，chunk 模式等于失效。cap=1200 时两条结果约 2400，可同时返回。

### 4.5 返回契约

- `SearchResult` 结构不变。
- chunk 模式新增约定：同一 `source_id` 可出现多次，`heading_path` 区分页/段落；`whole_note` 恒为 `false`。
- REST `/search`、MCP `search` 无代码改动，仅文档与描述更新。

## 5. 预期效果（基于 2026-11-27「抗战策略」实测数据）

| 模式 | 候选 | 最终结果 |
|---|---|---|
| note（现状） | 毛选#230、LangChain#2 | 1 条：第 231 页 0.6499 |
| chunk（本方案） | 毛选#230、毛选#630、LangChain#2（被下限丢弃） | 2 条：第 231、631 页，分数 0.6499 / 待实测 |

「主要矛盾」查询同理：候选会从「1 篇笔记」扩展为「毛选不同页 + 毛泽东思想.md」，返回条数由 2 提升到 3–5（受上限与预算约束）。

## 6. 影响面

| 面 | 改动 |
|---|---|
| `config.py` / `ragdb.toml` | 新增 3 个配置项 |
| `Retriever.search` | 候选选择分支 |
| `aggregate` | chunk 模式分支（whole_note 关闭、单片段 cap） |
| 测试 | 新增 chunk 模式用例 + note 模式回归 |
| 文档 | README、设计规格 §5.6、MCP/API 接入说明 |
| 同步 / 存储 / source_id / 引用 | **零改动** |

## 7. 测试计划（TDD）

1. 配置默认值：`group_by=="note"`、`max_chunks_per_note==2`、`snippet_token_cap==1200`。
2. note 模式回归：现有全部用例不变仍绿。
3. chunk 模式：同篇 3 个相距较远的块 → 只取前 2 个（上限）。
4. chunk 模式：相邻块（Δ≤2）只保留高分块（窗口不重叠）。
5. chunk 模式：返回可出现重复 `source_id`，且 `whole_note=False`。
6. chunk 模式：短笔记（<600 token）命中多块时不重复整篇。
7. 预算：`snippet_token_cap` 生效，两条结果在 3000 预算内都能返回。
8. 变异验证：把 `max_chunks_per_note` 改成 1 → 用例 3 必须变红；把 Δ 抑制去掉 → 用例 4 必须变红。

## 8. 风险与取舍

- **调用方假设**：现有消费者可能默认「source_id 唯一」。chunk 模式下需明确告知；默认 note 模式保证不破坏现状。
- **预算语义**：chunk 模式下单条片段被 cap 限制，可能与 note 模式的「尽量长」不同；属预期行为。
- **多样性**：每篇上限 2 仍可能让单篇占 2/5 名额；若实测发现挤压其他笔记，可下调到 1（等于回到现状但保留页级定位）。
- **heading_path 质量**：PDF 的标题链是「文件名 > 第 N 页」，页级定位可靠；Obsidian 笔记依赖标题链，若某块没有标题，定位会退化到文件名。

## 9. 待确认问题（需用户拍板）

1. `max_chunks_per_note` 默认 2 是否合适？
2. `snippet_token_cap=1200` 是否合适（直接决定 3000 预算内能放几条）？
3. 是否接受 chunk 模式下返回结果出现重复 `source_id`？
4. `group_by` 默认保持 `note`（零行为变化）是否同意？
