# chunk 模式解除每篇块数限制——实现计划

> **For agentic workers:** 用 dev-workflow 阶段四（TDD 实现）逐任务执行本计划。步骤用 checkbox（`- [ ]`）语法跟踪。

**Goal:** 让 chunk 模式默认不限制单篇入选块数（0=不限），并在预算截断时丢弃残句，提升跨段落/多幕问题的召回全面性。

**Architecture:** 只改检索配置与两个纯函数级行为：`Settings` 默认值与校验、`Retriever._chunk_candidates` 的上限判断、`aggregate` 的预算截断分支。排序、相邻抑制、`rerank_top_k`/`top_k` 均不变。

**Tech Stack:** Python 3.12、pydantic-settings、pytest、uv。

## Global Constraints

- `max_chunks_per_note` 语义：`0 = 不限`；默认 0；负数拒绝（`ge=0`）。
- `token_budget` 默认 6000。
- 预算截断后短于 200 字符的结果丢弃；未被预算截断的自然短内容保留。
- `|Δchunk_index| <= 2` 相邻抑制保持不变。
- `rerank_top_k=5`、`top_k=5`、`group_by` 默认值不变。
- 源码修改只用 Edit/Write 工具；先看测试失败再写实现。
- 文档同步：`ragdb.toml`、`README.md`、旧规格顶部提示。

---

### Task 1: Settings 默认值与校验

**Files:**
- Modify: `src/ragdb/config.py:78,84`
- Modify: `ragdb.toml:37-42`
- Test: `tests/test_config.py:12,193-211`

**Interfaces:**
- Produces: `Settings.max_chunks_per_note: int = 0`、`Settings.token_budget: int = 6000`

- [ ] **Step 1: 写失败测试**

修改 `tests/test_config.py::test_retrieval_group_key_defaults`：

```python
    assert s.group_by == "note"
    assert s.max_chunks_per_note == 0
    assert s.snippet_token_cap == 1200
```

修改 `tests/test_config.py:12` 的默认断言：

```python
    assert s.recall_k == 20 and s.top_k == 5 and s.token_budget == 6000
```

替换 `test_max_chunks_per_note_rejects_nonpositive`：

```python
def test_max_chunks_per_note_accepts_zero_as_unlimited(tmp_path: Path,
                                                       monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("RAGDB_MAX_CHUNKS_PER_NOTE", raising=False)
    cfg = tmp_path / "ragdb.toml"
    cfg.write_text("max_chunks_per_note = 0\n", encoding="utf-8")
    assert Settings.load(path=cfg).max_chunks_per_note == 0


def test_max_chunks_per_note_rejects_negative(tmp_path: Path,
                                              monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("RAGDB_MAX_CHUNKS_PER_NOTE", raising=False)
    cfg = tmp_path / "ragdb.toml"
    cfg.write_text("max_chunks_per_note = -1\n", encoding="utf-8")
    with pytest.raises(ValidationError):
        Settings.load(path=cfg)
```

- [ ] **Step 2: 跑测试确认失败**

Run: `uv run pytest tests/test_config.py -q`
Expected: FAIL（默认值仍为 2/3000；0 被 ValidationError 拒绝）

- [ ] **Step 3: 写最小实现**

`src/ragdb/config.py`：

```python
    max_chunks_per_note: int = Field(default=0, ge=0)  # chunk 模式每篇最多入选块数，0=不限
```

```python
    token_budget: int = 6000  # 单次检索返回内容的 token 预算（chunk 模式 5×1200 需要约 6000）
```

`ragdb.toml`：

```toml
# chunk 模式下同一篇笔记最多入选的块数（0 = 不限，防长文垄断按需设值）
max_chunks_per_note = 0
...
token_budget = 6000
```

- [ ] **Step 4: 跑测试确认通过**

Run: `uv run pytest tests/test_config.py -q`
Expected: PASS

- [ ] **Step 5: 提交**

```bash
git add tests/test_config.py src/ragdb/config.py ragdb.toml
git commit -m "feat: chunk 模式每篇块数默认不限，token 预算提到 6000"
```

---

### Task 2: Retriever 上限判断支持 0=不限

**Files:**
- Modify: `src/ragdb/retrieve/retriever.py:88-101`
- Test: `tests/test_retriever.py`

**Interfaces:**
- Consumes: `max_chunks_per_note=0` 语义
- Produces: `_chunk_candidates` 在 0 时不按篇截断，仅保留相邻抑制与 `rerank_top_k` 截断

- [ ] **Step 1: 写失败测试**

在 `tests/test_retriever.py` 追加：

```python
def test_chunk_mode_unlimited_chunks_per_note(tmp_path: Path):
    hits = [_hit("a", f"a#{i}", i) for i in (0, 10, 20, 30)]
    rr = DictReranker({})
    retriever = Retriever(FakeEmbedder(dim=DIM), rr, RecordingStore(hits),
                          token_counter=len, recall_k=20, top_k=5,
                          rerank_top_k=5, group_by="chunk",
                          max_chunks_per_note=0)
    retriever.search("查询")
    assert rr.calls[0][1] == ["a#0", "a#10", "a#20", "a#30"]
```

- [ ] **Step 2: 跑测试确认失败**

Run: `uv run pytest tests/test_retriever.py::test_chunk_mode_unlimited_chunks_per_note -q`
Expected: FAIL（0 被当成上限 0，候选为空）

- [ ] **Step 3: 写最小实现**

`src/ragdb/retrieve/retriever.py`：

```python
            if (self._max_chunks_per_note
                    and per_note.get(sid, 0) >= self._max_chunks_per_note):
                continue
```

- [ ] **Step 4: 跑测试确认通过**

Run: `uv run pytest tests/test_retriever.py -q`
Expected: PASS（含既有 `test_chunk_mode_keeps_multiple_chunks_per_note`，上限 2 仍生效）

- [ ] **Step 5: 提交**

```bash
git add tests/test_retriever.py src/ragdb/retrieve/retriever.py
git commit -m "feat: chunk 候选选择支持 max_chunks_per_note=0 不限"
```

---

### Task 3: 聚合层丢弃预算截断残句

**Files:**
- Modify: `src/ragdb/retrieve/aggregator.py:65-74`
- Test: `tests/test_aggregator.py`

**Interfaces:**
- Produces: `_MIN_TRUNCATED_SNIPPET_CHARS = 200`；预算截断后不足 200 字符的结果被跳过

- [ ] **Step 1: 写失败测试**

在 `tests/test_aggregator.py` 追加：

```python
def test_chunk_mode_drops_tiny_truncated_snippet():
    ranked = [(_hit("a.md", 0, "甲" * 500), 0.9)]
    results = aggregate(ranked, store=FakeStore({"a.md": ["甲" * 500]}),
                        token_counter=_len, group_by="chunk", budget=100)
    assert results == []  # 截断到 100 字符 < 200，残句不返回


def test_chunk_mode_keeps_natural_short_snippet():
    ranked = [(_hit("a.md", 0, "短" * 50), 0.9)]
    results = aggregate(ranked, store=FakeStore({"a.md": ["短" * 50]}),
                        token_counter=_len, group_by="chunk", budget=1000)
    assert len(results) == 1  # 自然短内容（未被预算截断）保留
```

- [ ] **Step 2: 跑测试确认失败**

Run: `uv run pytest tests/test_aggregator.py -q`
Expected: FAIL（第一条返回 100 字符残句）

- [ ] **Step 3: 写最小实现**

`src/ragdb/retrieve/aggregator.py`：

```python
_MIN_TRUNCATED_SNIPPET_CHARS = 200
```

预算分支改为：

```python
        if tok > remaining:
            content = content[:remaining]
            if len(content) < _MIN_TRUNCATED_SNIPPET_CHARS:
                continue
            tok = token_counter(content)
            if not content:
                break
            snippets = [content]
```

- [ ] **Step 4: 跑测试确认通过**

Run: `uv run pytest tests/test_aggregator.py -q`
Expected: PASS

- [ ] **Step 5: 提交**

```bash
git add tests/test_aggregator.py src/ragdb/retrieve/aggregator.py
git commit -m "feat: chunk 聚合丢弃预算截断后的残句"
```

---

### Task 4: Core 装配默认值回归

**Files:**
- Test: `tests/test_core.py`

**Interfaces:**
- Consumes: Task 1 的默认值

- [ ] **Step 1: 写失败测试**

在 `tests/test_core.py` 追加：

```python
def test_core_defaults_unlimited_chunks(tmp_path):
    settings = Settings.load(path=None).model_copy(
        update={"data_dir": tmp_path, "vault_path": tmp_path}
    )
    core = Core.from_settings(settings)
    assert core.retriever._max_chunks_per_note == 0
```

- [ ] **Step 2: 跑测试确认失败**

Run: `uv run pytest tests/test_core.py::test_core_defaults_unlimited_chunks -q`
Expected: FAIL（默认仍为 2）

- [ ] **Step 3: 实现**

依赖 Task 1，无需新代码；若仍失败，检查 `core.py` 是否透传 `settings.max_chunks_per_note`。

- [ ] **Step 4: 跑测试确认通过**

Run: `uv run pytest tests/test_core.py -q`
Expected: PASS

- [ ] **Step 5: 提交**

```bash
git add tests/test_core.py
git commit -m "test: 覆盖 chunk 每篇上限默认不限的装配"
```

---

### Task 5: 文档同步

**Files:**
- Modify: `README.md:11`
- Modify: `docs/superpowers/specs/2026-11-27-retrieval-group-key-design.md`（顶部加提示）

- [ ] **Step 1: 更新 README**

把「`chunk`=每篇最多 `max_chunks_per_note` 块」改为：

```text
`chunk`=每篇最多 `max_chunks_per_note` 块（0=不限），相邻块抑制
```

- [ ] **Step 2: 旧规格加历史提示**

在 `2026-11-27-retrieval-group-key-design.md` 第 1 行后插入：

```markdown
> 2026-12-01 起 `max_chunks_per_note` 默认改为 0（不限），见 `2026-12-01-chunk-mode-unlimited-design.md`。
```

- [ ] **Step 3: 提交**

```bash
git add README.md docs/superpowers/specs/2026-11-27-retrieval-group-key-design.md
git commit -m "docs: 同步 chunk 每篇块数默认不限"
```

---

### Task 6: 全量验证与真实检索对比

- [ ] **Step 1: 全量测试**

Run: `uv run pytest -q`
Expected: 全部通过

- [ ] **Step 2: ruff**

Run: `uv run ruff check .`
Expected: 0 errors

- [ ] **Step 3: 真实检索对比**

用同步后的索引分别跑：

```python
q1 = "许三观几次卖血是因为什么"
q2 = "抗日战争的游击战需要注意哪些问题？采取哪些战略？"
```

记录条数、`heading_path`、`score_rerank`、片段字符数；预期 q1 返回 5 条、覆盖 ≥2 幕、无短于 200 字符残句；q2 条数 ≥2 且不劣化。

- [ ] **Step 4: 写验证报告**

保存到 `docs/召回效果测试-2026-12-01-无上限对照.md`，包含改前/改后条数与覆盖对比。

- [ ] **Step 5: 提交**

```bash
git add docs/召回效果测试-2026-12-01-无上限对照.md
git commit -m "docs: 记录 chunk 每篇不限后的召回对照"
```
