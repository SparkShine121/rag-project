# chunk 候选去抑制与返回层窗口去重——实现计划

> **For agentic workers:** 用 dev-workflow 阶段四（TDD 实现）逐任务执行本计划。步骤用 checkbox（`- [ ]`）跟踪。

**Goal:** chunk 模式不再在候选层抑制相邻块；改为在聚合层按「±1 窗口」去重/合并，保证返回结果无重复文字且尽量覆盖更多页。

**Architecture:** `Retriever._chunk_candidates` 去掉 ±2 抑制；`aggregate` 增加 chunk 专用的两阶段处理（窗口去重 → 片段/预算）。note 模式保持不变。

**Tech Stack:** Python 3.12、pytest、uv。

## Global Constraints

- 只影响 `group_by == "chunk"`；note 模式行为零变化。
- 窗口 = 命中块及其前后各一块，取实际存在的 chunk。
- 完全覆盖：跳过；部分重叠：并集可装进 `snippet_token_cap` 才合并，否则保留两条。
- `top_k` 在去重后计数，由聚合层继续扫描补足。
- 不使用脚本批量改源码；一律 Edit/Write。

---

### Task 1: 候选层去抑制

**Files:**
- Modify: `src/ragdb/retrieve/retriever.py:86-101`
- Test: `tests/test_retriever.py`

- [ ] **Step 1: 写失败测试**

把 `test_chunk_mode_suppresses_adjacent_chunks` 替换为：

```python
def test_chunk_mode_keeps_adjacent_chunks(tmp_path: Path):
    hits = [_hit("a", "a#10", 10), _hit("a", "a#12", 12), _hit("a", "a#15", 15)]
    rr = DictReranker({})
    retriever = Retriever(FakeEmbedder(dim=DIM), rr, RecordingStore(hits),
                          token_counter=len, recall_k=20, top_k=5,
                          rerank_top_k=5, group_by="chunk",
                          max_chunks_per_note=0)
    retriever.search("查询")
    assert rr.calls[0][1] == ["a#10", "a#12", "a#15"]  # 相邻块不再抑制
```

- [ ] **Step 2: 确认失败** `uv run pytest tests/test_retriever.py::test_chunk_mode_keeps_adjacent_chunks -q` → FAIL（a#12 被抑制）

- [ ] **Step 3: 实现**：删除 `_chunk_candidates` 中的相邻抑制分支。

- [ ] **Step 4: 确认通过** `uv run pytest tests/test_retriever.py -q`

- [ ] **Step 5: 提交**（测试+实现同笔）

---

### Task 2: 聚合层窗口去重

**Files:**
- Modify: `src/ragdb/retrieve/aggregator.py`
- Test: `tests/test_aggregator.py`

- [ ] **Step 1: 写失败测试**

```python
def test_chunk_mode_partial_overlap_merges():
    # chunks 0..3；命中 1 的窗口 {0,1,2}，命中 2 的窗口 {1,2,3} → 合并为 {0,1,2,3}
    ranked = [(_hit("a.md", 1, "乙"), 0.9), (_hit("a.md", 2, "丙"), 0.8)]
    store = FakeStore({"a.md": ["甲", "乙", "丙", "丁"]})
    results = aggregate(ranked, store=store, token_counter=_len,
                        group_by="chunk", snippet_token_cap=100)
    assert len(results) == 1
    assert results[0].snippets == ["甲\n\n乙\n\n丙\n\n丁"]


def test_chunk_mode_full_overlap_skips():
    # 命中 1 的窗口 {0,1,2} 覆盖命中 0 的 {0,1} → 跳过
    ranked = [(_hit("a.md", 1, "乙"), 0.9), (_hit("a.md", 0, "甲"), 0.8)]
    store = FakeStore({"a.md": ["甲", "乙", "丙"]})
    results = aggregate(ranked, store=store, token_counter=_len, group_by="chunk")
    assert len(results) == 1
    assert results[0].snippets == ["甲\n\n乙\n\n丙"]


def test_chunk_mode_no_merge_when_union_exceeds_cap():
    ranked = [(_hit("a.md", 1, "乙"), 0.9), (_hit("a.md", 2, "丙"), 0.8)]
    store = FakeStore({"a.md": ["甲", "乙", "丙", "丁"]})
    results = aggregate(ranked, store=store, token_counter=_len,
                        group_by="chunk", snippet_token_cap=2)
    assert len(results) == 2  # 并集装不下 → 不合并
```

- [ ] **Step 2: 确认失败** `uv run pytest tests/test_aggregator.py -q` → 新用例 FAIL

- [ ] **Step 3: 实现**：`aggregate` chunk 路径改为两阶段（收集去重 → 片段/预算）。

- [ ] **Step 4: 确认通过** `uv run pytest tests/test_aggregator.py -q`

- [ ] **Step 5: 提交**

---

### Task 3: top_k 在去重后计数

**Files:**
- Modify: `src/ragdb/retrieve/retriever.py`（chunk 模式不预切 `[:k]`）
- Modify: `src/ragdb/retrieve/aggregator.py`（`limit` 参数）
- Test: `tests/test_aggregator.py`

- [ ] **Step 1: 写失败测试**

```python
def test_chunk_mode_fills_top_k_after_dedupe():
    # 前两条重叠合并成一条；limit=2 时应继续取第三条
    ranked = [(_hit("a.md", 1, "乙"), 0.9), (_hit("a.md", 2, "丙"), 0.8),
              (_hit("a.md", 6, "庚"), 0.7)]
    store = FakeStore({"a.md": ["甲", "乙", "丙", "丁", "戊", "己", "庚"]})
    results = aggregate(ranked, store=store, token_counter=_len,
                        group_by="chunk", limit=2)
    assert [r.snippets[0][:1] for r in results] == ["甲", "戊"]
```

- [ ] **Step 2: 确认失败** → 当前只返回 1 条

- [ ] **Step 3: 实现**：`aggregate(..., limit=None)`；chunk 路径在收集阶段用 limit 截断；`Retriever.search` 在 chunk 模式传完整 ranked 与 `limit=k`，note 模式维持 `ranked[:k]`。

- [ ] **Step 4: 确认通过** `uv run pytest tests/test_retriever.py tests/test_aggregator.py -q`

- [ ] **Step 5: 提交**

---

### Task 4: 文档与全量验证

- [ ] 更新 `README.md` 与 `ragdb.toml` 中「相邻块抑制」表述；
- [ ] `uv run pytest -q`（全绿）；
- [ ] `uv run ruff check .`；
- [ ] 用「许三观几次卖血是因为什么」实跑，确认：无重复窗口、168/130/61 可进入结果、top_k 由去重后补足；记录到对照报告。
- [ ] 提交文档与报告。
