# 检索分组键（group by）实现计划

> **For agentic workers:** 用 dev-workflow 阶段四（TDD 实现）逐任务执行本计划。步骤用 checkbox（`- [ ]`）语法跟踪。

**Goal:** 新增可配置的检索分组粒度：`group_by="chunk"` 时同一文件的不同块/页各自成为一条结果；`source_id` 身份与同步/存储语义不变。

**Architecture:** `source_id`（文件身份）与 `group_key`（展示粒度）解耦。配置层新增 3 个字段；`Retriever` 按模式选择候选；`aggregate` 按模式决定去重键、是否整篇返回、以及单片段上限。

**Tech Stack:** Python 3.12、pydantic-settings、pytest。

## Global Constraints

- `source_id` 生成规则、同步引擎、存储 schema、笔记浏览 API **零改动**。
- 默认值 `group_by="note"`，行为与当前完全一致；`ragdb.toml` 按用户决定显式设为 `"chunk"`。
- 所有验证命令用主仓 venv：`PYTHONPATH="$PWD/src" <main>/.venv/bin/python -m pytest …`，禁止在 worktree 内装配新 venv。
- TDD：每个任务先看到失败测试（RED），再写最小实现（GREEN）。
- 不修改设计文档 `docs/superpowers/specs/2026-11-27-retrieval-group-key-design.md`。
- 常量：`max_chunks_per_note=2`、`snippet_token_cap=1200`、相邻抑制阈值 `|Δchunk_index| <= 2`。

---

### Task 1: 配置字段

**Files:**
- Modify: `src/ragdb/config.py`
- Test: `tests/test_config.py`

**Interfaces:**
- Produces: `Settings.group_by: Literal["note","chunk"]`、`Settings.max_chunks_per_note: int`、`Settings.snippet_token_cap: int`（后续任务消费）。

- [ ] **Step 1: 写失败测试**

```python
def test_retrieval_group_key_defaults():
    s = Settings.load(path=None)
    assert s.group_by == "note"
    assert s.max_chunks_per_note == 2
    assert s.snippet_token_cap == 1200
```

- [ ] **Step 2: 跑测试确认失败**

Run: `PYTHONPATH="$PWD/src" /Users/xuxu/Documents/Claude项目/RAG项目/.venv/bin/python -m pytest tests/test_config.py::test_retrieval_group_key_defaults -q`
Expected: FAIL —— `'Settings' object has no attribute 'group_by'`

- [ ] **Step 3: 写最小实现**

`src/ragdb/config.py`，紧接 `min_rerank_score` 之后：

```python
    group_by: Literal["note", "chunk"] = "note"  # 结果分组粒度：note=按笔记去重；chunk=每块/页一条
    max_chunks_per_note: int = Field(default=2, ge=1)  # chunk 模式每篇最多入选块数
    snippet_token_cap: int = Field(default=1200, ge=0)  # chunk 模式单条片段 token 上限（0=不限）
```

- [ ] **Step 4: 跑测试确认通过**

Run: `PYTHONPATH="$PWD/src" /Users/xuxu/Documents/Claude项目/RAG项目/.venv/bin/python -m pytest tests/test_config.py -q`
Expected: PASS

- [ ] **Step 5: 提交**

```bash
git add src/ragdb/config.py tests/test_config.py
git commit -m "feat: 新增检索分组配置 group_by/max_chunks_per_note/snippet_token_cap"
```

---

### Task 2: Retriever 候选选择与参数透传

**Files:**
- Modify: `src/ragdb/retrieve/retriever.py`
- Test: `tests/test_retriever.py`

**Interfaces:**
- Consumes: Task 1 的三个配置字段（由 Task 4 接线，本任务只接收构造参数）。
- Produces: `Retriever(..., group_by: str = "note", max_chunks_per_note: int = 2, snippet_token_cap: int = 1200)`；`aggregate(..., group_by=..., snippet_token_cap=...)` 调用点。

- [ ] **Step 1: 写失败测试**

`tests/test_retriever.py` 中，先把 `RecordingStore` 改为支持独立的窗口块列表：

```python
class RecordingStore:
    def __init__(self, hits, chunks=None):
        self.hits = hits
        self.chunks = chunks if chunks is not None else hits
        self.calls = []

    def search(self, vector, k, *, query=None, source_type=None, folder=None):
        self.calls.append({"vector": vector, "k": k, "query": query,
                           "folder": folder})
        return self.hits

    def fetch_by_source(self, sid):
        return [h for h in self.chunks if h.source_id == sid]
```

新增用例：

```python
def test_chunk_mode_keeps_multiple_chunks_per_note(tmp_path: Path):
    hits = [
        _hit("a", "a#0", 0), _hit("a", "a#100", 100), _hit("a", "a#200", 200),
        _hit("b", "b#5", 5), _hit("b", "b#50", 50),
    ]
    rr = DictReranker({})
    retriever = Retriever(FakeEmbedder(dim=DIM), rr, RecordingStore(hits),
                          token_counter=len, recall_k=20, top_k=5,
                          rerank_top_k=5, group_by="chunk",
                          max_chunks_per_note=2)
    retriever.search("查询")
    assert rr.calls[0][1] == ["a#0", "a#100", "b#5", "b#50"]  # 每篇上限 2


def test_chunk_mode_suppresses_adjacent_chunks(tmp_path: Path):
    hits = [_hit("a", "a#10", 10), _hit("a", "a#12", 12), _hit("a", "a#15", 15)]
    rr = DictReranker({})
    retriever = Retriever(FakeEmbedder(dim=DIM), rr, RecordingStore(hits),
                          token_counter=len, recall_k=20, top_k=5,
                          rerank_top_k=5, group_by="chunk",
                          max_chunks_per_note=2)
    retriever.search("查询")
    assert rr.calls[0][1] == ["a#10", "a#15"]  # |12-10|=2 抑制，窗口会重叠


def test_chunk_mode_returns_one_result_per_chunk(tmp_path: Path):
    recall = [_hit("a", "A0", 0), _hit("a", "A3", 3)]
    chunks = [_hit("a", f"A{i}", i) for i in range(5)]
    store = RecordingStore(recall, chunks=chunks)
    rr = DictReranker({"A0": 0.9, "A3": 0.8})
    retriever = Retriever(FakeEmbedder(dim=DIM), rr, store, token_counter=len,
                          recall_k=20, top_k=5, rerank_top_k=5,
                          group_by="chunk", max_chunks_per_note=2)
    results = retriever.search("查询")
    assert [r.source_id for r in results] == ["a", "a"]
    assert results[0].whole_note is False  # 整篇 10 token < 600，但 chunk 模式不整篇返回
    assert results[0].snippets == ["A0\n\nA1"]
    assert results[1].snippets == ["A2\n\nA3\n\nA4"]


def test_chunk_mode_caps_snippet_tokens(tmp_path: Path):
    hits = [_hit("a", "A" * 50, 0)]
    retriever = Retriever(FakeEmbedder(dim=DIM), DictReranker({}), RecordingStore(hits),
                          token_counter=len, top_k=5, rerank_top_k=5,
                          group_by="chunk", snippet_token_cap=10)
    assert retriever.search("查询")[0].snippets == ["A" * 10]


def test_chunk_mode_budget_fits_multiple_results(tmp_path: Path):
    hits = [_hit("a", "A" * 20, 0), _hit("b", "B" * 20, 0)]
    retriever = Retriever(FakeEmbedder(dim=DIM), DictReranker({}), RecordingStore(hits),
                          token_counter=len, top_k=5, rerank_top_k=5,
                          group_by="chunk", snippet_token_cap=20,
                          token_budget=40)
    assert len(retriever.search("查询")) == 2
```

- [ ] **Step 2: 跑测试确认失败**

Run: `PYTHONPATH="$PWD/src" /Users/xuxu/Documents/Claude项目/RAG项目/.venv/bin/python -m pytest tests/test_retriever.py -q`
Expected: FAIL —— `TypeError: unexpected keyword argument 'group_by'`

- [ ] **Step 3: 写最小实现**

`src/ragdb/retrieve/retriever.py`：构造器新增三个关键字参数并存为 `self._group_by`、`self._max_chunks_per_note`、`self._snippet_token_cap`；`search()` 中把候选选择改为按模式分派，并把两个参数传给 `aggregate`：

```python
        if self._group_by == "chunk":
            candidates = self._chunk_candidates(hits)
        else:
            candidates = self._note_candidates(hits)
```

新增两个私有方法（放在 `search` 之后）：

```python
    def _note_candidates(self, hits: list[Hit]) -> list[Hit]:
        out: list[Hit] = []
        seen: set[str] = set()
        for hit in hits:
            if hit.source_id in seen:
                continue
            seen.add(hit.source_id)
            out.append(hit)
            if len(out) >= self._rerank_top_k:
                break
        return out

    def _chunk_candidates(self, hits: list[Hit]) -> list[Hit]:
        out: list[Hit] = []
        per_note: dict[str, int] = {}
        for hit in hits:
            sid = hit.source_id
            if per_note.get(sid, 0) >= self._max_chunks_per_note:
                continue
            # 窗口为 ±1 邻块：同篇间距 ≤2 时窗口必然重叠，直接抑制
            if any(h.source_id == sid
                   and abs(h.chunk_index - hit.chunk_index) <= 2 for h in out):
                continue
            out.append(hit)
            per_note[sid] = per_note.get(sid, 0) + 1
            if len(out) >= self._rerank_top_k:
                break
        return out
```

`aggregate(...)` 调用追加：`group_by=self._group_by, snippet_token_cap=self._snippet_token_cap`。

- [ ] **Step 4: 跑测试确认通过**

Run: `PYTHONPATH="$PWD/src" /Users/xuxu/Documents/Claude项目/RAG项目/.venv/bin/python -m pytest tests/test_retriever.py -q`
Expected: PASS（含全部既有用例）

- [ ] **Step 5: 提交**

```bash
git add src/ragdb/retrieve/retriever.py tests/test_retriever.py
git commit -m "feat: Retriever 支持 chunk 分组候选（每篇上限+相邻抑制）"
```

---

### Task 3: Aggregate chunk 模式

**Files:**
- Modify: `src/ragdb/retrieve/aggregator.py`
- Test: `tests/test_aggregator.py`

**Interfaces:**
- Consumes: Task 2 的调用参数 `group_by`、`snippet_token_cap`。
- Produces: `aggregate(..., group_by: str = "note", snippet_token_cap: int = 0)`。

- [ ] **Step 1: 写失败测试**

```python
def test_chunk_mode_one_result_per_chunk():
    ranked = [(_hit("a.md", 0, "甲"), 0.9), (_hit("a.md", 1, "乙"), 0.8)]
    results = aggregate(ranked, store=FakeStore({"a.md": ["甲", "乙"]}),
                        token_counter=_len, group_by="chunk")
    assert [r.source_id for r in results] == ["a.md", "a.md"]
    assert all(r.whole_note is False for r in results)
    assert results[0].snippets == ["甲\n\n乙"]  # ±1 窗口


def test_chunk_mode_dedupes_identical_chunk():
    ranked = [(_hit("a.md", 0, "甲"), 0.9), (_hit("a.md", 0, "甲"), 0.8)]
    results = aggregate(ranked, store=FakeStore({"a.md": ["甲"]}),
                        token_counter=_len, group_by="chunk")
    assert len(results) == 1


def test_chunk_mode_applies_snippet_cap():
    ranked = [(_hit("a.md", 0, "甲" * 20), 0.9)]
    results = aggregate(ranked, store=FakeStore({"a.md": ["甲" * 20]}),
                        token_counter=_len, group_by="chunk",
                        snippet_token_cap=10)
    assert results[0].snippets == ["甲" * 10]
```

- [ ] **Step 2: 跑测试确认失败**

Run: `PYTHONPATH="$PWD/src" /Users/xuxu/Documents/Claude项目/RAG项目/.venv/bin/python -m pytest tests/test_aggregator.py -q`
Expected: FAIL —— `TypeError: unexpected keyword argument 'group_by'`

- [ ] **Step 3: 写最小实现**

`src/ragdb/retrieve/aggregator.py` 改为：

```python
def aggregate(
    ranked: list[tuple[Hit, float]], *, store,
    token_counter: TokenCounter, budget: int = 3000,
    short_note_tokens: int = 600,
    group_by: str = "note", snippet_token_cap: int = 0,
) -> list[SearchResult]:
    """ranked：重排后降序的 (Hit, 分数)。

    note 模式：按笔记去重、一篇一条；chunk 模式：按 (source_id, chunk_index)
    去重、一块一条，且不做整篇返回。
    """
    results: list[SearchResult] = []
    used = 0
    seen: set = set()

    for hit, score in ranked:
        key = (
            (hit.source_id, hit.chunk_index)
            if group_by == "chunk" else hit.source_id
        )
        if key in seen:
            continue
        seen.add(key)

        chunks = store.fetch_by_source(hit.source_id)
        full_tokens = sum(token_counter(c.content) for c in chunks)
        if group_by == "note" and full_tokens < short_note_tokens:
            content = "\n\n".join(c.content for c in chunks)
            snippets, whole = [content], True
        else:
            by_idx = {c.chunk_index: c.content for c in chunks}
            idxs = sorted(
                i for i in (hit.chunk_index - 1, hit.chunk_index, hit.chunk_index + 1)
                if i in by_idx
            )
            content = "\n\n".join(by_idx[i] for i in idxs)
            snippets, whole = [content], False

        tok = token_counter(content)
        if group_by == "chunk" and snippet_token_cap and tok > snippet_token_cap:
            content = content[:snippet_token_cap]
            tok = token_counter(content)
            snippets = [content]

        remaining = budget - used
        if remaining <= 0:
            break
        if tok > remaining:
            content = content[:remaining]  # 字符近似截断（budget 按 token 计的工程近似）
            tok = token_counter(content)
            if not content:
                break
            snippets = [content]

        used += tok
        results.append(
            SearchResult(
                source_id=hit.source_id, title=hit.title,
                heading_path=hit.heading_path, snippets=snippets,
                whole_note=whole, score_rerank=score,
                score_dense=hit.score_dense, tags=list(hit.tags),
            )
        )
    return results
```

- [ ] **Step 4: 跑测试确认通过**

Run: `PYTHONPATH="$PWD/src" /Users/xuxu/Documents/Claude项目/RAG项目/.venv/bin/python -m pytest tests/test_aggregator.py -q`
Expected: PASS（含既有 note 模式用例）

- [ ] **Step 5: 提交**

```bash
git add src/ragdb/retrieve/aggregator.py tests/test_aggregator.py
git commit -m "feat: aggregate 支持 chunk 分组（按块去重、单片段上限）"
```

---

### Task 4: 接线、配置与文档

**Files:**
- Modify: `src/ragdb/core.py`
- Modify: `ragdb.toml`
- Modify: `README.md`
- Modify: `docs/superpowers/specs/2026-09-08-rag-database-design.md`（§5.6）
- Test: `tests/test_core.py`

**Interfaces:**
- Consumes: Task 1 配置字段、Task 2 Retriever 参数。

- [ ] **Step 1: 写失败测试**

`tests/test_core.py` 新增：

```python
def test_core_wires_group_key_settings(tmp_path):
    settings = Settings.load(path=None).model_copy(update={
        "data_dir": tmp_path, "vault_path": tmp_path,
        "group_by": "chunk", "max_chunks_per_note": 3,
        "snippet_token_cap": 900,
    })
    core = Core.from_settings(settings)
    assert core.retriever._group_by == "chunk"
    assert core.retriever._max_chunks_per_note == 3
    assert core.retriever._snippet_token_cap == 900
```

- [ ] **Step 2: 跑测试确认失败**

Run: `PYTHONPATH="$PWD/src" /Users/xuxu/Documents/Claude项目/RAG项目/.venv/bin/python -m pytest tests/test_core.py::test_core_wires_group_key_settings -q`
Expected: FAIL —— `AttributeError: 'Retriever' object has no attribute '_group_by'`

- [ ] **Step 3: 接线与配置**

`src/ragdb/core.py` 的 `Retriever(...)` 追加三行：

```python
            group_by=self.settings.group_by,
            max_chunks_per_note=self.settings.max_chunks_per_note,
            snippet_token_cap=self.settings.snippet_token_cap,
```

`ragdb.toml` 在 `min_rerank_score` 之后追加（按用户决定启用 chunk 模式）：

```toml
# 结果分组粒度：note=一篇笔记一条；chunk=每块/页一条（同一 source_id 可重复出现）
group_by = "chunk"
# chunk 模式下同一篇笔记最多入选的块数（防长文垄断候选槽）
max_chunks_per_note = 2
# chunk 模式单条片段 token 上限（0 = 不限制）
snippet_token_cap = 1200
```

`README.md` 检索质量一行补充：`group_by="chunk"` 时按块返回、`source_id` 可重复。

`docs/superpowers/specs/2026-09-08-rag-database-design.md` §5.6 管线行追加修订说明：新增 `group_by`（note/chunk）分组粒度；chunk 模式下不启用整篇返回、单片段受 `snippet_token_cap` 限制。

- [ ] **Step 4: 跑全量测试与 lint**

Run: `PYTHONPATH="$PWD/src" /Users/xuxu/Documents/Claude项目/RAG项目/.venv/bin/python -m pytest -q && /Users/xuxu/Documents/Claude项目/RAG项目/.venv/bin/ruff check .`
Expected: 全部 PASS、ruff 无输出

- [ ] **Step 5: 提交**

```bash
git add src/ragdb/core.py ragdb.toml README.md docs/superpowers/specs/2026-09-08-rag-database-design.md tests/test_core.py
git commit -m "feat: 接线分组配置，ragdb.toml 启用 chunk 模式并同步文档"
```

---

## 验收（收尾时由控制器执行）

1. `PYTHONPATH="$PWD/src" <main>/.venv/bin/python -m pytest -q` 全绿。
2. `ruff check .` 通过。
3. 变异验证：把 `_chunk_candidates` 的相邻抑制条件删掉 → `test_chunk_mode_suppresses_adjacent_chunks` 必须变红；把 `max_chunks_per_note` 固定为 1 → `test_chunk_mode_keeps_multiple_chunks_per_note` 必须变红。
4. 合回 dev 后重启 serve，用「抗战策略 / 主要矛盾 / 求职」三条查询实测并出报告。
