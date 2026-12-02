# chunk 候选去抑制与返回层窗口去重——设计规格（2026-12-02）

## 1. 背景

2026-12-01 的双路召回测试显示：

- 候选层的 `|Δchunk_index| <= 2` 相邻抑制会在精排前误杀页面（如第 168 页被第 167 页抑制、第 130 页被第 132 页抑制），而这些页本身精排分很高；
- 去掉抑制后，相邻页会同时进入精排，但最终返回的「±1 相邻窗口」片段会重叠，出现重复文字。

本设计把「防重复」从**候选层前置抑制**移到**返回层窗口去重**：让所有候选都参与精排，再在聚合阶段按窗口集合去重/合并。

## 2. 决策

| 决策点 | 结论 |
|---|---|
| 候选层 | 删除 `|Δchunk_index| <= 2` 相邻抑制；只保留 `max_chunks_per_note`（0=不限）与 `rerank_top_k` 截断 |
| 返回层 | chunk 模式新增窗口去重：完全覆盖跳过、部分重叠合并、不重叠保留 |
| note 模式 | 行为完全不变 |
| 窗口定义 | 命中块 ±1 的 chunk 序号集合，取实际存在的块 |
| 合并内容 | 并集窗口按 chunk 序号顺序拼接；超过 `snippet_token_cap` 时不合并、保留为两条 |
| `top_k` | 在去重之后计数；由聚合层继续向后扫描补足 |
| 章节切块 | 尚未实现；未来加「同章」判断，跨章不合并 |

## 3. 改动点

### 3.1 `Retriever._chunk_candidates`

删除相邻抑制分支，只保留每篇上限与 `rerank_top_k`：

```python
for hit in hits:
    sid = hit.source_id
    if (self._max_chunks_per_note
            and per_note.get(sid, 0) >= self._max_chunks_per_note):
        continue
    out.append(hit)
    per_note[sid] = per_note.get(sid, 0) + 1
    if len(out) >= self._rerank_top_k:
        break
```

### 3.2 `Retriever.search` 的截断位置

- chunk 模式：把完整 `ranked`（≤`rerank_top_k` 条）交给 `aggregate`，并传 `limit=top_k`；
- note 模式：维持 `ranked[:top_k]`，行为不变。

### 3.3 `aggregate` 返回层去重（chunk 模式）

两阶段：

**阶段 A：收集与去重**

```text
accepted = []                     # 已接受结果（含 hit、score、window 集合、content）
per_source = {}                   # source_id -> accepted 条目
seen = set()                      # (source_id, chunk_index) 精确去重

for hit, score in ranked:
    if (source_id, chunk_index) in seen: continue
    seen.add(...)
    window = {i for i in (idx-1, idx, idx+1) if i 存在}
    covered = False
    for acc in per_source[source_id]:
        if window <= acc.window:          # 完全覆盖
            covered = True; break
        if window & acc.window:           # 部分重叠
            union = window | acc.window
            content = 按 union 排序拼接
            if token_count(content) <= snippet_token_cap:
                acc.window, acc.content = union, content
                covered = True; break
            # 装不下：不合并，继续尝试其它窗口
    if not covered:
        accepted.append({hit, score, window, content})
        if len(accepted) >= limit: break
```

**阶段 B：按原顺序应用片段上限、预算与最小长度**

- 每条先按 `snippet_token_cap` 截断；
- 再按 `token_budget` 扣减，剩余预算不足时截断；
- chunk 模式下截断后不足 200 字符的残句丢弃（沿用现有规则）；
- 最终结果分数取创建该窗口的命中块分数（处理顺序按精排分降序，创建者即最高分）。

### 3.4 文档

- `README.md`：把「相邻块抑制」改为「返回层窗口去重」；
- `ragdb.toml` 的 `rerank_top_k` 注释同步；
- 本规格与实现计划提交。

## 4. 预期行为

以「许三观几次卖血是因为什么」为例（当前配置 `recall_k=60`、`rerank_top_k=20`、`top_k=10`）：

- 第 168、130、61 页进入精排；
- 150/152、167/168、60/61、132/130 等重叠窗口在返回层合并或跳过；
- 最终列表无重复文字，`top_k` 由去重后的结果数决定；
- 第 5 幕（125 页）仍需更大的 `recall_k`/`rerank_top_k` 或换查询，不在本设计范围。

## 5. 测试（TDD）

1. `test_chunk_mode_keeps_adjacent_chunks`：相邻块不再被抑制，全部进入精排；
2. `test_chunk_mode_partial_overlap_merges`：部分重叠窗口合并为一条，内容为并集；
3. `test_chunk_mode_full_overlap_skips`：完全覆盖的窗口被跳过；
4. `test_chunk_mode_no_merge_when_union_exceeds_cap`：并集超过片段上限时保留两条；
5. `test_chunk_mode_fills_top_k_after_dedupe`：去重后继续向后扫描补足 `top_k`；
6. `test_note_mode_unchanged`：note 模式既有行为不变；
7. 全量 `pytest` 与 `ruff`。

## 6. 风险与非目标

- 合并窗口会让单条片段变长，但受 `snippet_token_cap` 约束；
- 完全覆盖且被截断的极端场景仍可能隐藏尾部内容（已知取舍）；
- 不重写 RRF、不做相邻块召回、不做章节切块；
- 单篇垄断与 `top_k` 上限不变。
