# chunk 模式解除每篇块数限制——设计规格（2026-12-01）

## 1. 背景

2026-11-27 的检索分组设计引入了 `max_chunks_per_note=2`，目的是防止单篇长文占满精排名额、吃光 token 预算。2026-12-01 的《许三观卖血记》召回测试暴露了副作用：

- 查询「许三观几次卖血是因为什么」的 `recall_k=20` 候选中，18 页可对应 6 幕卖血情节；
- 但 `_chunk_candidates` 对同一 `source_id` 只放 2 块进精排，最终只返回 2 页，仅覆盖最后一幕；
- `rerank_top_k=5` 的名额实际只用了 2 个。

用户裁定：接受单篇垄断，解除每篇块数限制，优先保证同一长文档多段落问题的召回全面性。

## 2. 决策

| 决策点 | 结论 |
|---|---|
| 本次改动范围 | 只拆「每篇上限」；`rerank_top_k=5`、`top_k=5` 不变 |
| 单篇垄断 | 接受 |
| 参数形态 | 保留 `max_chunks_per_note`，语义改为 **0 = 不限**，默认 0 |
| token 预算 | 默认 3000 → 6000；预算截断后短于 200 字符的结果丢弃 |
| 相邻块抑制 | 保持 `|Δchunk_index| <= 2` 不变 |
| note 模式 | 完全不受影响 |

## 3. 改动点

### 3.1 配置（`src/ragdb/config.py`、`ragdb.toml`）

- `max_chunks_per_note`：`Field(default=0, ge=0)`，注释「0=不限」；
- `token_budget`：`3000` → `6000`；
- `ragdb.toml` 同步改值与注释；两项均为检索参数，改动无需 `rebuild`，重启进程生效。

### 3.2 候选选择（`src/ragdb/retrieve/retriever.py`）

```python
if self._max_chunks_per_note and per_note.get(sid, 0) >= self._max_chunks_per_note:
    continue
```

`0` 为假值时跳过上限判断，其余逻辑（相邻抑制、`rerank_top_k` 截断、每篇计数）不变。

### 3.3 聚合（`src/ragdb/retrieve/aggregator.py`）

新增模块常量 `_MIN_TRUNCATED_SNIPPET_CHARS = 200`。仅在 chunk 模式且「因预算不足被截断」分支启用最小长度检查（note 模式行为不变）：

```python
if tok > remaining:
    content = content[:remaining]
    if group_by == "chunk" and len(content) < _MIN_TRUNCATED_SNIPPET_CHARS:
        continue          # 残句不占返回位、不消耗预算
    tok = token_counter(content)
    if not content:
        break
    snippets = [content]
```

自然短内容（`tok <= remaining`、未被预算截断）保持原样，不套用 200 字符门槛。

### 3.4 文档

- `README.md`：检索质量段落改为「`chunk`=每篇最多 `max_chunks_per_note` 块（0=不限），相邻块抑制」；
- 旧规格 `docs/superpowers/specs/2026-11-27-retrieval-group-key-design.md` 顶部加一行指向本规格，避免默认值出现两处权威；
- `ragdb.toml` 注释同步。

## 4. 预期行为

「许三观几次卖血是因为什么」：

- 进入精排的候选从 2 块变为 5 块（第 144、162、152、60、54 页，同一本书）；
- 精排 5 对（约 0.5s），返回 5 条，每条约 1200 字符；
- 覆盖从 1 幕扩展到 2 幕（一乐治病 + 方铁匠赎家具、松林休克）。

「抗日战争的游击战需要注意哪些问题？采取哪些战略？」应同样从 2 条扩到最多 5 条，不劣化。

## 5. 测试（TDD）

1. `tests/test_config.py::test_retrieval_group_key_defaults`：`max_chunks_per_note == 0`、`token_budget == 6000`；
2. `tests/test_config.py`：`max_chunks_per_note = 0` 可通过校验，`-1` 被拒绝；
3. `tests/test_retriever.py::test_chunk_mode_unlimited_chunks_per_note`：同一 source 的 4 个互不重叠块在 0 时全部进入精排；
4. 既有 `test_chunk_mode_keeps_multiple_chunks_per_note`（上限 2）保持通过，证明上限仍可配置生效；
5. `tests/test_aggregator.py`：预算截断后短于 200 字符的结果被丢弃；未被截断的自然短块保留；
6. `tests/test_core.py`：默认配置下 `retriever._max_chunks_per_note == 0`。

## 6. 风险与非目标

- 单篇垄断：技术类宽查询可能被一篇长文占满 5 席（用户已接受）；
- 不提高 `rerank_top_k`/`top_k`；若实测仍不够，另立项目；
- 长篇小说按页切块的粒度问题不在本次范围内；
- 旧召回测试报告作为历史快照保留，不改写。
