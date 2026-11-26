# 混合检索（dense + BM25/RRF）与检索侧 tags 移除 实现计划

> **For agentic workers:** 用 dev-workflow 阶段四（TDD 实现）逐任务执行本计划。步骤用 checkbox（`- [ ]`）语法跟踪。每个任务先写失败测试、看到真失败，再写最小实现。

> **执行后修订（最终评审，2026-11-26）：** 索引构建权已移到写者路径——`SyncEngine.run()` 每轮（含零变更轮）调用 `ensure_fts_index()`；读路径（MCP / REST / CLI search）只用 `_probe_fts_index()` 只读探测、绝不建索引，索引缺失时降级纯稠密。本文任务正文中「首次 `search()` 懒建索引」的旧描述均以此修订为准；验收口径见文末「手工验收」。

**Goal:** 把召回从纯稠密向量改为 dense + BM25（ngram 分词，content/title 双列）+ RRF 融合，并移除检索侧的 tags 过滤参数。

**Architecture:** 索引与检索都在 `VectorStore` 内完成：`ensure_fts_index()` 懒建两个单列 FTS 索引，`search()` 在 `recall_mode="hybrid"` 且索引就绪时走 LanceDB 原生 hybrid 查询，否则退回现有稠密路径。`Retriever` 只多透传一个 `query`；REST/MCP 两层收缩掉 `tags` 入参。

**Tech Stack:** Python 3.12 / lancedb 0.38.0（`lancedb.index.FTS`、`lancedb.rerankers.RRFReranker`）/ pytest / FastAPI / MCP。

**设计依据:** `docs/superpowers/specs/2026-11-26-hybrid-recall-design.md`

## Global Constraints

- 工作分支：worktree 分支 `worktree-hybrid-recall`（worktree 位于 `.claude/worktrees/hybrid-recall`，已快进到设计+计划提交）。**不得直接提交到 `main`**（pre-commit hook 会拦截）。
- 所有命令先 `set -o pipefail`；**禁止**管道尾接 `| head`（SIGPIPE 误报，hook 会拦截）。
- 测试零模型零网络：`uv run pytest`（热启动约 18s；新 venv 首次冷启动约 148s，之后稳定）。真实模型用例只在 `RAGDB_SLOW=1 uv run pytest -m slow` 下跑。
- 索引 API 只允许 `table.create_index(col, config=FTS(**VectorStore.FTS_TOKENIZER), name=...)`；`create_fts_index` 在 0.38 已废弃，禁止使用。
- LanceDB 原生 FTS **只支持单列**；`content` 与 `title` 必须各建一个索引，禁止尝试传列表。
- 分词参数写死：`base_tokenizer="ngram"`, `ngram_min_length=2`, `ngram_max_length=3`, `lower_case=True`, `stem=False`, `remove_stop_words=False`。
- 配置默认值：`recall_mode="hybrid"`、`rrf_k=60`；环境变量前缀 `RAGDB_`。
- 铁律不变：vault 只读、单写者、MCP/REST 只读。
- 每个任务结束时全量 `uv run pytest` 必须绿；新增实现文件与测试同笔提交。

---

### Task 1: 配置项 `recall_mode` 与 `rrf_k`

**Files:**
- Modify: `src/ragdb/config.py:66-86`（`Settings` 字段区）
- Modify: `ragdb.toml:18-27`（`# ── 检索 ──` 段）
- Test: `tests/test_config.py`（追加用例）

**Interfaces:**
- Consumes: 无（首个任务）
- Produces: `Settings.recall_mode: Literal["hybrid", "dense"] = "hybrid"`；`Settings.rrf_k: int = 60`。Task 3 的 `VectorStore` 由 `Core` 传入这两个值（Task 1 不改 `core.py`，装配在 Task 3 的 Step 3 完成）。

- [ ] **Step 1: 写失败测试**

追加到 `tests/test_config.py` 末尾：

```python
def test_recall_defaults():
    s = Settings.load(path=None)
    assert s.recall_mode == "hybrid"
    assert s.rrf_k == 60


def test_recall_toml_and_env_override(tmp_path: Path, monkeypatch):
    cfg = tmp_path / "ragdb.toml"
    cfg.write_text('recall_mode = "dense"\nrrf_k = 30\n', encoding="utf-8")
    s = Settings.load(path=cfg)
    assert s.recall_mode == "dense" and s.rrf_k == 30
    monkeypatch.setenv("RAGDB_RRF_K", "10")
    # RAGDB_ 环境变量优先于 toml（既有 load 语义）
    assert Settings.load(path=cfg).rrf_k == 10
    assert Settings.load(path=cfg).recall_mode == "dense"


def test_recall_mode_rejects_unknown(tmp_path: Path):
    cfg = tmp_path / "ragdb.toml"
    cfg.write_text('recall_mode = "bm25"\n', encoding="utf-8")
    with pytest.raises(ValidationError):
        Settings.load(path=cfg)
```

- [ ] **Step 2: 跑测试确认失败**

```bash
cd "/Users/xuxu/Documents/Claude项目/RAG项目" && set -o pipefail && uv run pytest tests/test_config.py -k recall -v
```

Expected: FAIL —— `AttributeError: 'Settings' object has no attribute 'recall_mode'`（前两个），第三个不抛 `ValidationError`。

- [ ] **Step 3: 最小实现**

`src/ragdb/config.py` 在 `Settings` 类中 `rerank_top_k` 之后插入：

```python
    recall_mode: Literal["hybrid", "dense"] = "hybrid"
    rrf_k: int = 60
```

`ragdb.toml` 在 `# ── 检索 ──` 段的 `recall_k` 之前插入：

```toml
# 召回方式：hybrid = 稠密向量 + BM25 双路 RRF 融合；dense = 仅稠密（回滚开关）
recall_mode = "hybrid"
# RRF 融合常数 K（仅 hybrid 生效）：官方默认 60，越大越平滑
rrf_k = 60
```

- [ ] **Step 4: 跑测试确认通过**

```bash
cd "/Users/xuxu/Documents/Claude项目/RAG项目" && set -o pipefail && uv run pytest tests/test_config.py -v && uv run pytest
```

Expected: 新用例 PASS，全量 PASS。

- [ ] **Step 5: 提交**

```bash
cd "/Users/xuxu/Documents/Claude项目/RAG项目" && git add src/ragdb/config.py ragdb.toml tests/test_config.py && git commit -m "feat: recall_mode/rrf_k 配置项（混合检索开关与融合常数）"
```

---

### Task 2: FTS 索引生命周期（`ensure_fts_index` / `fts_ready`）

**Files:**
- Modify: `src/ragdb/store/vector_store.py:1-45`（导入、常量、`__init__`）
- Test: `tests/test_vector_store.py`（追加用例）

**Interfaces:**
- Consumes: 无
- Produces:
  - `VectorStore(db_dir, dim=1024, *, recall_mode="hybrid", rrf_k=60)`
  - `VectorStore.fts_ready -> bool | None`（`None`=未检查，`True`=两列索引齐全，`False`=建失败）
  - `VectorStore.ensure_fts_index(*, force: bool = False) -> bool`
  - `VectorStore.FTS_INDEXES: dict[str, str] = {"content": "content_idx", "title": "title_idx"}`
  - `VectorStore.FTS_TOKENIZER: dict`（Task 3 与测试复用）

- [ ] **Step 1: 写失败测试**

追加到 `tests/test_vector_store.py` 末尾：

```python
def test_ensure_fts_index_creates_both(tmp_path: Path):
    store = VectorStore(tmp_path / "db", dim=DIM)
    store.upsert([_chunk("a.md", 0, "混合检索实现")], _unit(DIM, 0)[None, :])
    assert store.fts_ready is None
    assert store.ensure_fts_index() is True
    names = {i.name for i in store._table.list_indices() if i.index_type == "FTS"}
    assert names == {"content_idx", "title_idx"}
    assert store.fts_ready is True


def test_ensure_fts_index_fills_only_missing(tmp_path: Path):
    from lancedb.index import FTS

    store = VectorStore(tmp_path / "db", dim=DIM)
    store.upsert([_chunk("a.md", 0, "混合检索")], _unit(DIM, 0)[None, :])
    store._table.create_index(
        "content", config=FTS(**VectorStore.FTS_TOKENIZER), name="content_idx"
    )
    assert store.ensure_fts_index() is True
    names = {i.name for i in store._table.list_indices() if i.index_type == "FTS"}
    assert names == {"content_idx", "title_idx"}


def test_ensure_fts_index_failure_degrades_and_warns_once(
    tmp_path: Path, monkeypatch, caplog
):
    import logging

    caplog.set_level(logging.WARNING, logger="ragdb.store")
    store = VectorStore(tmp_path / "db", dim=DIM)
    store.upsert([_chunk("a.md", 0, "混合检索")], _unit(DIM, 0)[None, :])

    def boom(*args, **kwargs):
        raise RuntimeError("index boom")

    monkeypatch.setattr(store._table, "create_index", boom)
    assert store.ensure_fts_index() is False
    assert store.fts_ready is False
    assert store.ensure_fts_index() is False  # 再次失败不重复告警
    warnings = [r for r in caplog.records if "FTS 索引不可用" in r.message]
    assert len(warnings) == 1


def test_ensure_fts_index_force_rebuilds(tmp_path: Path):
    store = VectorStore(tmp_path / "db", dim=DIM)
    store.upsert([_chunk("a.md", 0, "混合检索")], _unit(DIM, 0)[None, :])
    assert store.ensure_fts_index() is True
    before = {i.name for i in store._table.list_indices() if i.index_type == "FTS"}
    assert store.ensure_fts_index(force=True) is True
    after = {i.name for i in store._table.list_indices() if i.index_type == "FTS"}
    assert before == after == {"content_idx", "title_idx"}
```

- [ ] **Step 2: 跑测试确认失败**

```bash
cd "/Users/xuxu/Documents/Claude项目/RAG项目" && set -o pipefail && uv run pytest tests/test_vector_store.py -k fts -v
```

Expected: FAIL —— `TypeError: __init__() got an unexpected keyword argument` / `AttributeError: 'VectorStore' object has no attribute 'ensure_fts_index'`。

- [ ] **Step 3: 最小实现**

`src/ragdb/store/vector_store.py` 顶部导入区改为：

```python
import logging
import threading
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import lancedb
import numpy as np
import pyarrow as pa
from lancedb.index import FTS

from ragdb.ingest.schema import Chunk

logger = logging.getLogger("ragdb.store")
```

`VectorStore` 类头与 `__init__` 改为：

```python
class VectorStore:
    TABLE = "chunks"
    # LanceDB 原生 FTS 只支持单列：每列一个索引，查询不带 fts_columns 时合并命中
    FTS_INDEXES = {"content": "content_idx", "title": "title_idx"}
    FTS_TOKENIZER = {
        "base_tokenizer": "ngram",
        "ngram_min_length": 2,
        "ngram_max_length": 3,
        "lower_case": True,
        "stem": False,
        "remove_stop_words": False,
    }

    def __init__(
        self, db_dir: Path, dim: int = 1024, *,
        recall_mode: str = "hybrid", rrf_k: int = 60,
    ):
        self.dim = dim
        self._mode = recall_mode
        self._rrf_k = rrf_k
        self._fts_ready: bool | None = None
        self._fts_warned = False
        self._fts_lock = threading.Lock()
        self._db = lancedb.connect(db_dir)
        # —— 以下建表逻辑保持原样不动 ——
```

在 `__init__` 之后追加三个成员：

```python
    @property
    def fts_ready(self) -> bool | None:
        return self._fts_ready

    def _fts_index_names(self) -> set[str]:
        return {i.name for i in self._table.list_indices() if i.index_type == "FTS"}

    def ensure_fts_index(self, *, force: bool = False) -> bool:
        """懒建 content/title 两个 FTS 索引；失败只告警一次并降级，不抛异常。"""
        with self._fts_lock:
            try:
                existing = self._fts_index_names()
                if force:
                    for name in set(self.FTS_INDEXES.values()) & existing:
                        self._table.drop_index(name)
                    existing = self._fts_index_names()
                for column, name in self.FTS_INDEXES.items():
                    if name not in existing:
                        self._table.create_index(
                            column, config=FTS(**self.FTS_TOKENIZER), name=name
                        )
                self._fts_ready = True
            except Exception as exc:  # noqa: BLE001 —— 索引失败不致命，降级稠密
                if not self._fts_warned:
                    logger.warning("FTS 索引不可用，降级为稠密召回: %s", exc)
                    self._fts_warned = True
                self._fts_ready = False
            return self._fts_ready is True
```

- [ ] **Step 4: 跑测试确认通过**

```bash
cd "/Users/xuxu/Documents/Claude项目/RAG项目" && set -o pipefail && uv run pytest tests/test_vector_store.py -v && uv run pytest
```

Expected: 4 个新用例 PASS，全量 PASS（旧用例不受影响：默认 `recall_mode="hybrid"` 但 `ensure_fts_index` 尚未在 `search` 中调用）。

- [ ] **Step 5: 提交**

```bash
cd "/Users/xuxu/Documents/Claude项目/RAG项目" && git add src/ragdb/store/vector_store.py tests/test_vector_store.py && git commit -m "feat: VectorStore FTS 索引生命周期——双列懒建、失败降级、force 重建"
```

---

### Task 3: 混合召回分支与装配

**Files:**
- Modify: `src/ragdb/store/vector_store.py:110-143`（`search` 拆分）
- Modify: `src/ragdb/core.py:52-58`（`store` 装配传参）
- Test: `tests/test_vector_store.py`（追加用例）

**Interfaces:**
- Consumes: Task 1 的 `Settings.recall_mode` / `Settings.rrf_k`；Task 2 的 `ensure_fts_index` / `fts_ready`
- Produces: `VectorStore.search(vector, k, *, query: str | None = None, source_type=None, folder=None, tags=None) -> list[Hit]`。本任务**保留 `tags` 入参**（Task 4 统一删除），混合分支下 tags 仍是后置过滤，行为与现状一致。

- [ ] **Step 1: 写失败测试**

追加到 `tests/test_vector_store.py` 末尾：

```python
def _store_hybrid(tmp_path: Path) -> VectorStore:
    return VectorStore(tmp_path / "db", dim=DIM, recall_mode="hybrid")


def test_hybrid_lifts_keyword_match(tmp_path: Path):
    store = _store_hybrid(tmp_path)
    kw = Chunk("kw.md", "关键词", 0, "h", "混合检索的融合实现", 9, [])
    other = Chunk("other.md", "其他", 0, "h", "完全无关内容", 6, [])
    store.upsert([kw], _unit(DIM, 0)[None, :])
    store.upsert([other], _unit(DIM, 1)[None, :])
    # 查询向量更接近 other（稠密会先排 other），但关键词只命中 kw
    hits = store.search(_unit(DIM, 1), k=2, query="混合检索")
    assert hits[0].source_id == "kw.md"
    assert hits[0].score_dense > 0


def test_hybrid_matches_title_only(tmp_path: Path):
    store = _store_hybrid(tmp_path)
    titled = Chunk("t.md", "混合检索实践", 0, "h", "正文完全不相关", 7, [])
    decoy = Chunk("d.md", "无关", 0, "h", "无关正文", 4, [])
    store.upsert([titled], _unit(DIM, 0)[None, :])
    store.upsert([decoy], _unit(DIM, 1)[None, :])
    hits = store.search(_unit(DIM, 1), k=2, query="混合检索")
    assert hits[0].source_id == "t.md"


def test_hybrid_respects_folder_prefilter(tmp_path: Path):
    store = _store_hybrid(tmp_path)
    inside = Chunk("目录/内.md", "内", 0, "h", "混合检索", 4, [])
    outside = Chunk("其它/外.md", "外", 0, "h", "混合检索", 4, [])
    store.upsert([inside], _unit(DIM, 0)[None, :])
    store.upsert([outside], _unit(DIM, 1)[None, :])
    hits = store.search(_unit(DIM, 1), k=5, query="混合检索", folder="目录/")
    assert {h.source_id for h in hits} == {"目录/内.md"}


def test_dense_mode_never_builds_fts(tmp_path: Path):
    store = VectorStore(tmp_path / "db", dim=DIM, recall_mode="dense")
    store.upsert([_chunk("a.md", 0, "混合检索")], _unit(DIM, 0)[None, :])
    store.search(_unit(DIM, 0), k=1, query="混合检索")
    assert store.fts_ready is None
    assert store._fts_index_names() == set()


def test_search_without_query_stays_dense(tmp_path: Path):
    store = _store_hybrid(tmp_path)
    store.upsert([_chunk("a.md", 0, "混合检索")], _unit(DIM, 0)[None, :])
    store.search(_unit(DIM, 0), k=1)  # query 缺省 → 不触碰 FTS
    assert store.fts_ready is None
    assert store._fts_index_names() == set()


def test_hybrid_falls_back_when_index_fails(tmp_path: Path, monkeypatch):
    store = _store_hybrid(tmp_path)
    store.upsert([_chunk("a.md", 0, "混合检索")], _unit(DIM, 0)[None, :])

    def boom(*args, **kwargs):
        raise RuntimeError("index boom")

    monkeypatch.setattr(store._table, "create_index", boom)
    hits = store.search(_unit(DIM, 0), k=1, query="混合检索")
    assert [h.source_id for h in hits] == ["a.md"]  # 稠密结果仍返回
    assert store.fts_ready is False
```

- [ ] **Step 2: 跑测试确认失败**

```bash
cd "/Users/xuxu/Documents/Claude项目/RAG项目" && set -o pipefail && uv run pytest tests/test_vector_store.py -k "hybrid or dense_mode or without_query" -v
```

Expected: FAIL —— `test_hybrid_lifts_keyword_match` 的第一个命中是 `other.md`（说明 FTS 腿没生效）；`dense_mode`/`without_query` 因 `fts_ready` 属性存在但从未被 `search` 触发而**可能先过**，此时以 `hybrid_lifts` 的失败为准。

- [ ] **Step 3: 最小实现**

`src/ragdb/store/vector_store.py`：把现有 `search` 方法整体替换为下面四个方法（`tags` 后置过滤暂时保留，Task 4 删除）：

```python
    def _filter_conditions(
        self, *, source_type: str | None, folder: str | None,
    ) -> list[str]:
        conds: list[str] = []
        if source_type is not None:
            conds.append(f"source_type = '{_esc(source_type)}'")
        if folder is not None:
            # 目录边界语义：my_notes → 其子路径 + 同名 .md；my_notes/ → 仅子路径；
            # 均不命中兄弟目录（my_notes2/）
            base = folder.rstrip("/")
            esc_base = _esc(_esc_like(base))
            sub = f"source_id LIKE '{esc_base}/%' ESCAPE '\\'"
            if folder.endswith("/"):
                conds.append(sub)
            else:
                conds.append(f"({sub} OR source_id = '{_esc(base)}.md')")
        return conds

    @staticmethod
    def _hit_of(row: dict, score: float) -> Hit:
        return Hit(
            source_id=row["source_id"], title=row["title"],
            chunk_index=row["chunk_index"], heading_path=row["heading_path"],
            content=row["content"], tags=list(row["tags"]),
            score_dense=score,
        )

    def search(
        self, vector: np.ndarray, k: int, *, query: str | None = None,
        source_type: str | None = None, folder: str | None = None,
        tags: list[str] | None = None,
    ) -> list[Hit]:
        q = np.asarray(vector, dtype="float32")
        conds = self._filter_conditions(source_type=source_type, folder=folder)
        if self._mode == "hybrid" and query:
            if self._fts_ready is None:
                self.ensure_fts_index()
            if self._fts_ready:
                builder = self._table.search(query_type="hybrid").vector(q).text(query)
                if conds:
                    builder = builder.where(" AND ".join(conds), prefilter=True)
                rows = (
                    builder.rerank(RRFReranker(K=self._rrf_k), normalize="rank")
                    .limit(k).to_list()
                )
                hits = [
                    self._hit_of(r, float(r.get("_relevance_score", 0.0)))
                    for r in rows
                ]
                return self._apply_tags(hits, tags)
        builder = self._table.search(q).limit(k)
        if conds:
            builder = builder.where(" AND ".join(conds), prefilter=True)
        hits = [
            self._hit_of(r, 1.0 / (1.0 + r["_distance"]))
            for r in builder.to_list()
        ]
        return self._apply_tags(hits, tags)

    @staticmethod
    def _apply_tags(hits: list[Hit], tags: list[str] | None) -> list[Hit]:
        if tags is None:  # Task 4 删除本方法与全部调用
            return hits
        want = set(tags)
        return [h for h in hits if want & set(h.tags)]
```

顶部导入追加：

```python
from lancedb.rerankers import RRFReranker
```

`src/ragdb/core.py` 的 `store` 属性改为：

```python
    @cached_property
    def store(self):
        from ragdb.store.vector_store import VectorStore

        # dim 由嵌入模型声明推导，杜绝换模型后魔法数字静默建错表
        return VectorStore(
            self.settings.data_dir / "lancedb",
            dim=self.embedder.dim,
            recall_mode=self.settings.recall_mode,
            rrf_k=self.settings.rrf_k,
        )
```

- [ ] **Step 4: 跑测试确认通过**

```bash
cd "/Users/xuxu/Documents/Claude项目/RAG项目" && set -o pipefail && uv run pytest tests/test_vector_store.py -v && uv run pytest
```

Expected: 6 个新用例 PASS，全量 PASS。

- [ ] **Step 5: 提交**

```bash
cd "/Users/xuxu/Documents/Claude项目/RAG项目" && git add src/ragdb/store/vector_store.py src/ragdb/core.py tests/test_vector_store.py && git commit -m "feat: 混合召回分支——hybrid 查询 + RRF 融合 + 失败回退稠密"
```

---

### Task 4: 移除检索侧 `tags`，`Retriever` 透传 `query`

**Files:**
- Modify: `src/ragdb/store/vector_store.py`（删 `tags` 入参与 `_apply_tags`）
- Modify: `src/ragdb/retrieve/retriever.py:30-38`
- Modify: `src/ragdb/api/app.py:38-45`（`SearchRequest`）
- Modify: `src/ragdb/mcp_server.py:34-40`（`search` 工具）
- Test: `tests/test_vector_store.py`、`tests/test_retriever.py`、`tests/test_api.py`、`tests/test_mcp_tools.py`

**Interfaces:**
- Consumes: Task 3 的 `VectorStore.search(..., query=...)`
- Produces:
  - `Retriever.search(query: str, *, top_k: int | None = None, folder: str | None = None) -> list[SearchResult]`
  - `POST /api/v1/search` 接受 `{query, top_k?, folder?}`，未知字段（含 `tags`）→ 422
  - MCP `search(query, top_k=5, folder=None)`，无 `tags`

- [ ] **Step 1: 写失败测试**

**(a)** `tests/test_retriever.py`：把 `RecordingStore.search` 与断言改为无 tags、带 query：

```python
    def search(self, vector, k, *, query=None, source_type=None, folder=None):
        self.calls.append({"vector": vector, "k": k, "query": query,
                           "folder": folder})
        return self.hits
```

`test_retriever_pipeline` 中的两行断言改为：

```python
    results = retriever.search("查询", folder="目录/")

    assert store.calls[0]["k"] == 20 and store.calls[0]["folder"] == "目录/"
    assert store.calls[0]["query"] == "查询"
```

**(b)** `tests/test_api.py`：`FakeRetriever.search` 去掉 `tags`，`test_search_endpoint` 的断言改为：

```python
    assert retriever.calls[0] == {"query": "测试查询", "top_k": 3,
                                  "folder": "目录/"}
```

追加新用例：

```python
def test_search_rejects_removed_tags_field(client):
    tc, *_ = client
    resp = tc.post("/api/v1/search", json={"query": "测试", "tags": ["RAG"]})
    assert resp.status_code == 422
    assert resp.json()["error"]["code"] == "validation_error"
```

**(c)** `tests/test_mcp_tools.py`：`StubRetriever.search` 去掉 `tags`，并改 `test_tool_search_params_passthrough_and_empty`：

```python
    assert _tool_search(core, "查询", top_k=2, folder="目录/") == "未找到相关内容。"
    assert retriever.calls[0] == {"query": "查询", "top_k": 2, "folder": "目录/"}
```

追加契约用例：

```python
def test_search_tool_has_no_tags_param():
    core = StubCore(StubRetriever([]), StubStore({}))
    mcp = build_mcp(core)
    tools = asyncio.run(mcp.list_tools())
    search = next(t for t in tools if t.name == "search")
    assert "tags" not in (search.inputSchema.get("properties") or {})
```

**(d)** `tests/test_vector_store.py`：删除 `test_search_filters` 中两行 tags 断言：

```python
    by_tags = store.search(_unit(DIM, 0), k=10, tags=["RAG"])
    assert [h.source_id for h in by_tags] == ["目录/甲.md"]
```

- [ ] **Step 2: 跑测试确认失败**

```bash
cd "/Users/xuxu/Documents/Claude项目/RAG项目" && set -o pipefail && uv run pytest tests/test_retriever.py tests/test_api.py tests/test_mcp_tools.py -v
```

Expected: FAIL —— `TypeError: Retriever.search() got an unexpected keyword argument 'tags'`、`422` 用例因 `extra` 未禁止而返回 200、MCP 契约用例因 schema 仍含 `tags` 而失败。

- [ ] **Step 3: 最小实现**

`src/ragdb/retrieve/retriever.py` 的 `search`：

```python
    def search(
        self, query: str, *, top_k: int | None = None,
        folder: str | None = None,
    ) -> list[SearchResult]:
        k = top_k if top_k is not None else self._top_k
        vector = self._embedder.embed_query(query)
        hits: list[Hit] = self._store.search(
            vector, self._recall_k, query=query, folder=folder
        )
```

`src/ragdb/store/vector_store.py`：`search` 签名删去 `tags`，`_filter_conditions` 删去 `tags` 参数，删除 `_apply_tags` 方法与两处调用。

`src/ragdb/api/app.py`：

```python
from pydantic import BaseModel, ConfigDict, Field, field_validator
...

class SearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")  # tags 等未知字段显式报错，不静默放宽
    query: str
    top_k: int | None = Field(default=None, ge=1, le=50)
    folder: str | None = None
```

并把 `/api/v1/search` 里的调用改为：

```python
            results = core.retriever.search(
                req.query, top_k=req.top_k, folder=req.folder
            )
```

`src/ragdb/mcp_server.py`：

```python
    @mcp.tool()
    def search(query: str, top_k: int = 5, folder: str | None = None) -> str:
        """语义检索个人知识库（只读）。返回带出处的笔记片段。"""
        return _tool_search(core, query, top_k=top_k, folder=folder)
```

`_tool_search` 签名同步去掉 `tags` 并改调用 `core.retriever.search(query, top_k=top_k, folder=folder)`。

- [ ] **Step 4: 跑测试确认通过**

```bash
cd "/Users/xuxu/Documents/Claude项目/RAG项目" && set -o pipefail && uv run pytest tests/test_retriever.py tests/test_api.py tests/test_mcp_tools.py tests/test_vector_store.py -v && uv run pytest
```

Expected: 全量 PASS（含新 422 用例与 MCP 契约用例）。

- [ ] **Step 5: 提交**

```bash
cd "/Users/xuxu/Documents/Claude项目/RAG项目" && git add src/ragdb/store/vector_store.py src/ragdb/retrieve/retriever.py src/ragdb/api/app.py src/ragdb/mcp_server.py tests/test_vector_store.py tests/test_retriever.py tests/test_api.py tests/test_mcp_tools.py && git commit -m "refactor: 移除检索侧 tags 过滤（四层接口收缩），Retriever 透传 query"
```

---

### Task 5: health 暴露召回模式与索引状态

**Files:**
- Modify: `src/ragdb/api/app.py:59-71`（`_health_payload`）
- Test: `tests/test_api.py`（追加用例）

**Interfaces:**
- Consumes: `VectorStore.fts_ready`（Task 2）
- Produces: `GET /api/v1/health` 响应新增 `recall_mode: str`、`fts_index: "ready" | "missing" | "unknown"`

- [ ] **Step 1: 写失败测试**

追加到 `tests/test_api.py`：

```python
def test_health_reports_recall_mode_and_fts(client):
    tc, *_ = client
    body = tc.get("/api/v1/health").json()
    assert body["recall_mode"] == "hybrid"
    assert body["fts_index"] in {"unknown", "ready", "missing"}
```

- [ ] **Step 2: 跑测试确认失败**

```bash
cd "/Users/xuxu/Documents/Claude项目/RAG项目" && set -o pipefail && uv run pytest tests/test_api.py -k health -v
```

Expected: FAIL —— `KeyError: 'recall_mode'`。

- [ ] **Step 3: 最小实现**

`src/ragdb/api/app.py` 的 `_health_payload` 改为：

```python
def _fts_index_state(core) -> str:
    try:
        ready = core.store.fts_ready
    except Exception:  # noqa: BLE001 —— health 只反映，不传播故障
        return "unknown"
    if ready is None:
        return "unknown"
    return "ready" if ready else "missing"


def _health_payload(core) -> dict:
    try:
        note_count = len(core.state.get_all())
        db_ok = True
        last_sync = core.state.get_meta("last_sync_at")
    except Exception:  # noqa: BLE001 —— health 必须反映而非传播故障
        note_count, db_ok, last_sync = 0, False, None
    models_loaded = core.hub._embedder is not None
    idle = core.hub.idle_secs()
    return {"status": "ok" if db_ok else "degraded", "db_ok": db_ok,
            "models_loaded": models_loaded, "note_count": note_count,
            "last_sync_at": last_sync, "model_ttl_secs": core.hub._ttl_secs,
            "model_idle_secs": round(idle, 1) if idle is not None else None,
            "recall_mode": core.settings.recall_mode,
            "fts_index": _fts_index_state(core)}
```

- [ ] **Step 4: 跑测试确认通过**

```bash
cd "/Users/xuxu/Documents/Claude项目/RAG项目" && set -o pipefail && uv run pytest tests/test_api.py -v && uv run pytest
```

Expected: 全量 PASS。

- [ ] **Step 5: 提交**

```bash
cd "/Users/xuxu/Documents/Claude项目/RAG项目" && git add src/ragdb/api/app.py tests/test_api.py && git commit -m "feat: health 暴露 recall_mode 与 fts_index 状态"
```

---

### Task 6: 真实模型慢测与文档同步

**Files:**
- Modify: `tests/test_models_real.py`（追加 slow 用例）
- Modify: `README.md:11`（检索质量描述）、`README.md:60-63`（版本记录表）
- Modify: `CLAUDE.md`（「架构一分钟版」的 retrieve 一行）

**Interfaces:**
- Consumes: Task 1-5 全部产物
- Produces: 无新接口，只补验证与文档

- [ ] **Step 1: 写失败测试**

`tests/test_models_real.py` 去掉模块级 `pytestmark` 中「全部用例都慢」的假设不需要改动，直接追加：

```python
def test_real_hybrid_recall_identifier(tmp_path):
    """标识符型查询：稠密容易漏，BM25 腿应把它顶到第一。"""
    from ragdb.ingest.schema import Chunk
    from ragdb.models.hub import BGEM3Embedder
    from ragdb.store.vector_store import VectorStore

    emb = BGEM3Embedder()
    store = VectorStore(tmp_path / "db", dim=1024)
    docs = [
        Chunk("a.md", "BGEM3FlagModel 用法", 0, "h",
              "BGEM3FlagModel 需要显式传 devices 参数，否则回落到 CPU", 24, []),
        Chunk("b.md", "水果", 0, "h", "苹果是一种水果，适合饭后食用", 15, []),
    ]
    store.upsert(docs, emb.embed([d.content for d in docs]))
    hits = store.search(emb.embed_query("BGEM3FlagModel"), k=2,
                        query="BGEM3FlagModel")
    assert hits and hits[0].source_id == "a.md"
```

- [ ] **Step 2: 跑测试确认失败（若实现不完整）**

```bash
cd "/Users/xuxu/Documents/Claude项目/RAG项目" && set -o pipefail && RAGDB_SLOW=1 uv run pytest tests/test_models_real.py -k hybrid -v
```

Expected: 若 Task 1-5 已完成则 PASS；若 `query` 未透传或索引未建，则第一条命中为 `b.md` 或抛 FTS 相关异常 —— 后者说明前面的任务没做完，回到对应任务修复。

- [ ] **Step 3: 文档同步**

`README.md` 第 11 行「检索质量」整行替换为：

```
- **检索质量**：稠密向量 + BM25（ngram 分词，正文/标题双列）双路召回 top-20 → RRF 融合 → 交叉编码精排前 5 → small-to-big 聚合（块检索单位、笔记返回单位、token 预算裁剪）；`recall_mode = "dense"` 可一键回滚纯向量
```

`README.md` 版本记录表追加一行（放在 v0.1.3 之后）：

```
| v0.1.4 | 混合检索：dense + BM25（ngram，正文/标题双列）+ RRF 融合；`recall_mode`/`rrf_k` 可配；移除检索侧 tags 过滤（浏览仍可用 `list_notes(tag=)`） |
```

`CLAUDE.md` 的「核心链」一行：

```
- **核心链**：`ingest`（ObsidianConnector→Parser→Chunker）→ `sync`（mtime→hash 两级增量，移动零重嵌入）→ `store`（LanceDB 向量 + FTS 索引 + SQLite 状态）→ `retrieve`（混合召回 dense+BM25→RRF→rerank_top_k 精排→small-to-big 聚合）。
```

- [ ] **Step 4: 跑全量验证**

```bash
cd "/Users/xuxu/Documents/Claude项目/RAG项目" && set -o pipefail && uv run pytest && RAGDB_SLOW=1 uv run pytest -m slow
```

Expected: 快速套件全绿；慢测全绿（真实模型已下载）。

- [ ] **Step 5: 提交**

```bash
cd "/Users/xuxu/Documents/Claude项目/RAG项目" && git add tests/test_models_real.py README.md CLAUDE.md && git commit -m "test: 混合召回真实模型慢测；docs: README/CLAUDE.md 同步混合检索"
```

---

## 手工验收（Task 6 之后，由执行者运行）

```bash
cd "/Users/xuxu/Documents/Claude项目/RAG项目" && set -o pipefail && RAGDB_RECALL_MODE=dense uv run ragdb search "BGEM3FlagModel" --top-k 3
```

再跑一次不带环境变量的 hybrid 版本，对比三条查询的 top3：`LangChain Agent 记忆机制`、`BGEM3FlagModel`、`独立开发 接单`。至少一条应出现「dense 漏、hybrid 中」的改善；`hybrid` 的 top1 不得比 `dense` 更差。

> 前提：CLI 对比检索前，必须已由 serve 或 `ragdb sync` 完成至少一轮 sync（写者路径建好索引）；否则读路径按设计只探测、无索引即降级稠密，hybrid 与 dense 结果相同。

索引由写者路径构建，验收必须在 serve 运行并完成至少一轮 sync 后查看 health：

```bash
cd "/Users/xuxu/Documents/Claude项目/RAG项目" && set -o pipefail && uv run ragdb status
```

预期（serve 进程内）：`recall_mode == "hybrid"`、`fts_index == "ready"`。serve 未运行时 `ragdb status` 走本地分支，不显示 `fts_index` 字段；此时 CLI 检索在无索引时退化为稠密，属预期降级。**不得**再以「首次 search 后 `fts_index == "ready"`」作为验收口径。

## 规格覆盖自检

| 规格条目 | 对应任务 |
|---|---|
| §4 决策 1 ngram 分词 | Task 2 `FTS_TOKENIZER` |
| §4 决策 2 双列索引 | Task 2 `FTS_INDEXES` + `test_ensure_fts_index_creates_both` |
| §4 决策 3 RRF(K=60) | Task 3 `RRFReranker(K=self._rrf_k)` |
| §4 决策 4 懒建+降级 | Task 2 失败用例 + Task 3 `test_hybrid_falls_back_when_index_fails` |
| §4 决策 5 删除 tags | Task 4 四层收缩 + 422/MCP 契约用例 |
| §5.3 索引生命周期 | Task 2 四个用例（建/补/失败/force） |
| §6 精确签名 | Task 1-5 的 Interfaces 段 |
| §8 错误处理 | Task 3 回退 + Task 4 422 + Task 2 告警一次 |
| §9 可观测性 | Task 5 |
| §10 测试计划 | Task 2/3/4/5/6 全部用例 |
| §11 迁移无需 rebuild | 手工验收的 `ragdb status` 步骤 |
| §13 验收标准 | Task 6 Step 4 + 手工验收 |

## 附录：执行与验收记录（2026-11-26）

**实施结果**：6 个任务全部按 TDD 完成，逐任务独立评审；共 4 轮评审修复（Task 2 force 测试补强、Task 4 文档漂移、Task 5 health 副作用、Task 6 慢测判别力与文档）。全分支最终评审判定「需修复后合并」，6 条 Important 修复后复审通过并合并入 `dev`。

**最终形态调整**（最终评审决定）：FTS 索引只由写者路径（`SyncEngine.run()`）构建；读路径只做只读探测并降级稠密；`rrf_k` 增加 `ge=1`；版本统一 0.1.4。

**真实库验收（1234 chunk）**：已建 `content_idx` / `title_idx`，`fts_ready=True`。三条查询 dense vs hybrid 的 **top1 全部相同，未观察到改善**——这些查询 bge-m3 稠密已能答对，BM25 无发挥空间；未达本规格 §13 第 3 条「至少一条 dense 漏、hybrid 中」。另观察到 Q1「LangChain Agent 记忆机制」hybrid 返回 2 条而 dense 返回 3 条，融合后候选笔记多样性下降。结论：功能无回归、可随时用 `recall_mode = "dense"` 回滚；真实收益需用更难的字面型查询继续观察。

**残余 backlog（合并后按需处理）**：
- `engine.py` 在 `recall_mode=dense` 时仍会建 FTS 索引（无谓写）
- 慢测的 `fts_ready is True` 在显式 ensure 后恒真，失去 hybrid 判别力
- 扫描级失败早退的那轮不建索引（下一轮补）
- 设计 §7 `rrf_k` 注释缺「最小 1」
- 旧规格 148 行仍残留伪关键字 `VectorStore.search(recall_k=20)`
- `_fts_index_names` 只按名字判定、不校验索引列
- `unknown` 三态无日志，排障不可区分
- 融合后候选多样性可调（`rrf_k` / `rerank_top_k`）
