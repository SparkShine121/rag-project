# 混合检索（dense + BM25/RRF）与检索侧 tags 移除 设计

- 日期：2026-11-26
- 状态：待审阅
- 关联：`2026-09-08-rag-database-design.md`（本文件对其 §7.2 召回管线、§7.4 Store 接口、§8 REST、§9 MCP 作出修订）

## 1. 背景

当前召回只有一路稠密向量：`bge-m3` 嵌入 → LanceDB 取 `recall_k=20` → 交叉编码精排前 `rerank_top_k` → 聚合。稠密召回对语义相似有效，但对**字面精确**的查询天然弱：专有名词、版本号、函数名、编号、中文术语的精确片段容易沉底。个人知识库里这类查询占比不低（如「BGEM3FlagModel 怎么传 devices」「v1.3.2 的三态语义」）。

同时发现两处既有缺陷：

1. `tags` 过滤是**后置**的（先 `limit(k)` 再在 Python 里筛），传 tags 会把候选池削小甚至削空。
2. 量化后该功能在本库**没有可用区间**（见 §4 决策 5）。

## 2. 目标与成功标准

**目标**：召回阶段同时利用语义与字面两条信号，用 RRF 融合，保持现有延迟量级与接口形态。

**成功标准**（可验证）：

1. 中文关键词型查询（如「混合检索」「LangChain Agent」）能召回仅靠稠密向量会漏的块，且由精排保证 top1 正确。
2. 索引缺失、创建失败、查询无 FTS 词元时，检索链路**不抛异常**，退化为纯稠密且结果可用。
3. 不再需要 `ragdb rebuild` 即可启用新的召回方式；已有 1234 行库升级后由写者路径（serve/sync）首轮同步建好索引，检索即可用混合。
4. 全量快速测试 + 一条真实模型慢测通过。

## 3. 非目标（YAGNI）

- **不做 bge-m3 稀疏向量（lexical_weights）**：需新增列并重建索引，且与本方案的关键词信号高度重叠。
- **不做 ColBERT 多向量**：存储与检索开销量级上升，个人规模无收益。
- **不做查询改写 / 多查询扩召回 / HyDE**：延迟翻倍，且需额外模型调用。
- **不做离线召回评测集**：无标注语料，改为「单测 + 一条慢测断言」。
- **不做标签层级（`python/学习`）、前缀匹配、同义词表**：当前库无嵌套标签，且见 §4 决策 5。
- **不建向量 ANN 索引**：1234 行暴力扫已足够，加索引只增加失效面。
- **不改分块、嵌入模型、精排模型**。

## 4. 关键决策

| # | 决策 | 选择 | 否决的方案 | 理由 |
|---|---|---|---|---|
| 1 | 中文分词器 | `base_tokenizer="ngram"`, `ngram_min_length=2`, `ngram_max_length=3` | `jieba/default`、`lindera/*` | 后者是**模型文件型**分词器，需把词表放进 Lance 语言模型目录并跨机器重复配置；ngram 零额外依赖，实测中文查询「混合检索」命中目标块（3.89 vs 无关块 0.50） |
| 2 | FTS 索引列 | `content` + `title`，**每列一个 FTS 索引**（`content_idx`、`title_idx`） | 只索引 `content` | 实测标题几乎从不出现在正文中（1234 个 chunk 里仅 1 个），只索引 content 会丢掉最典型的 BM25 命中场景。LanceDB 0.38 的原生 FTS **只支持单列**（多列入参会报错），但多个单列索引可共存，且不带 `fts_columns` 时查询默认合并全部索引——实测标题命中与正文命中同时返回 |
| 3 | 融合算法 | `RRFReranker(K=60)`, `normalize="rank"` | `LinearCombinationReranker` | 向量距离与 BM25 分尺度不可比，线性组合需按查询分布调权重；RRF 只用排名，参数仅 K 一个 |
| 4 | 索引缺失时 | **写者路径**（`sync` / `serve` 同步循环）每轮同步校验并补齐索引；读路径只读探测，缺失即降级 dense | 读路径懒建 / 启动阻塞建 / 后台线程建 / 要求手动 `rebuild` | 单写者边界不被读路径跨越；启动不阻塞；升级后首轮 sync 零操作建好；失败不致命。不用后台线程是因为同步循环本身已按周期运行，另起线程只增加状态复杂度 |
| 5 | 检索侧 `tags` | **删除** | 修正为 `array_has` 前置过滤 | 见下方量化 |

**决策 5 的量化依据**（真实索引，1234 个 chunk / 22 个标签）：

- `LangChain` 489 chunk（40%）、`Agent` 489（40%）、`学习笔记` 451（37%）——筛了等于没筛，且三者为同一批核心笔记。
- 其余 15 个标签各只覆盖 **1 篇**笔记——用 `list_notes(tag=)` + `get_note` 直接打开更直接。
- **366 个 chunk（30%）完全没有标签**，任何 tag 域检索都会把它们静默排除。
- `array_has` 实测**大小写敏感**（`LangChain` ≠ `langchain`），`_normalize_tags` 只做 `strip()`，标签词表需长期人工维护。

结论：标签在本库是**导航维度**，不是**检索维度**；保留它是持续的维护契约，换来的收益 dense + 精排已能近似达到。`folder` 继续承担「圈范围」职责。

**被删除的具体契约**：`Retriever.search(tags=)`、`VectorStore.search(tags=)`、`POST /api/v1/search` 的 `tags`、MCP `search` 工具的 `tags` 参数、以及原设计规格 §7.4/§8/§9 中对应描述。

**保留**：`SearchResult.tags`（结果输出）、`Hit.tags`、`GET /api/v1/notes?tag=` 与 MCP `list_notes(tag=)`（浏览）、摄取侧 frontmatter 解析与 `chunks.tags` 列。

## 5. 架构

### 5.1 组件职责

| 组件 | 职责 | 变更 |
|---|---|---|
| `Retriever` | 编排：嵌入 → 召回 → 精排 → 聚合 | 召回时把 `query` 原文透传给 Store；移除 `tags` |
| `VectorStore` | 双路召回与索引生命周期 | 新增 `ensure_fts_index()`、混合查询分支；移除后置 tags 过滤 |
| `Settings` | 新配置项 | `recall_mode`、`rrf_k` |
| `api` / `mcp_server` | 薄壳 | 移除 `tags` 入参；REST 拒绝未知字段 |

### 5.2 数据流

```
Retriever.search(query, top_k, folder)
  └─ embedder.embed_query(query) ──> vector
       └─ store.search(vector, recall_k, query=query, folder=folder)
            ├─ [recall_mode=hybrid 且 FTS 就绪]
            │    table.search(query_type="hybrid")
            │         .vector(vector).text(query)
            │         .where(folder条件, prefilter=True)
            │         .rerank(RRFReranker(K=rrf_k), normalize="rank")
            │         .limit(recall_k)
            │    → 两路各自排名 → RRF 融合 → 同域内取 recall_k 条
            └─ [否则 / 失败] 稠密：table.search(vector).where(...).limit(recall_k)
  └─ 精排前 rerank_top_k 条 → 聚合 → token 预算
```

`where` 使用 `prefilter=True`：过滤在**两条召回腿内部**生效，不是融合后剔除（实测验证：带 folder 约束时 FTS 腿也只返回域内行）。

### 5.3 索引生命周期

| 时机 | 行为 |
|---|---|
| `VectorStore.__init__` | 不建索引、不阻塞启动；`fts_ready` 初始为 `None`（未知） |
| 写者路径：`sync` / `serve` 同步循环 | 每轮结束（含零变更）调用 `ensure_fts_index()`：两列齐全则置 `True`；缺哪列建哪列；异常则 `False`（只告警一次）。升级后首轮 sync 即建好索引 |
| 读路径：MCP / REST / CLI `search` | 只调 `_probe_fts_index()` 只读探测，**绝不创建索引**；索引不齐或探测异常则本次及后续降级 dense |
| `sync` 增量写入后 | **不重建**：lancedb 0.38 的 FTS 会补扫未索引片段（实测 add / delete+add 后均能命中新内容） |
| `rebuild` | 无需特殊处理，索引随表持续有效 |
| 手工强制重建 | `ensure_fts_index(force=True)`：先删两个索引再重建（仅供测试/排障，不暴露 CLI） |
| health `fts_index` | **进程内**状态：写者路径构建后为 `ready`；只读探测到两列齐全为 `ready`、缺失为 `missing`；进程尚未触发任何探测/构建为 `unknown` |

索引存在性判定：`table.list_indices()` 中出现 `index_type == "FTS"` 且 `name in {"content_idx", "title_idx"}`；**两者齐全**才算 `fts_ready=True`。写者路径只补建缺失的那个，不整表重建；读路径仅用同一判定做只读探测。读路径的 `_probe_fts_index()` 只读取 `fts_ready`，不改变磁盘状态。

## 6. 接口变更（精确签名）

```python
# src/ragdb/store/vector_store.py
class VectorStore:
    # LanceDB 原生 FTS 只支持单列：每列一个索引，查询时不指定 fts_columns 即合并命中
    FTS_INDEXES = {"content": "content_idx", "title": "title_idx"}
    FTS_TOKENIZER = {
        "base_tokenizer": "ngram", "ngram_min_length": 2, "ngram_max_length": 3,
        "lower_case": True, "stem": False, "remove_stop_words": False,
    }

    def __init__(self, db_dir: Path, dim: int = 1024, *,
                 recall_mode: Literal["hybrid", "dense"] = "hybrid",
                 rrf_k: int = 60) -> None: ...

    @property
    def fts_ready(self) -> bool | None: ...      # None=未检查, True=可用, False=不可用

    def ensure_fts_index(self, *, force: bool = False) -> bool: ...

    def search(self, vector: np.ndarray, k: int, *, query: str | None = None,
               source_type: str | None = None,
               folder: str | None = None) -> list[Hit]: ...
```

- `ensure_fts_index()` **仅写者路径**（sync / serve 同步）调用；读路径只用 `_probe_fts_index()` 只读探测，绝不写索引。
- `query is None` 或 `recall_mode == "dense"` 或 `fts_ready is False` → 走稠密分支（与现有行为一致）。
- 混合分支结果的 `_relevance_score` 写入 `Hit.score_dense`；稠密分支仍为 `1/(1+distance)`。

```python
# src/ragdb/retrieve/retriever.py
def search(self, query: str, *, top_k: int | None = None,
           folder: str | None = None) -> list[SearchResult]: ...
```

```python
# src/ragdb/api/app.py
class SearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")   # 传 tags 等未知字段 → 422
    query: str
    top_k: int | None = Field(default=None, ge=1, le=50)
    folder: str | None = None
```

```python
# src/ragdb/mcp_server.py
def search(query: str, top_k: int = 5, folder: str | None = None) -> str: ...
```

`SearchResult` / `Hit` / `list_notes` 结构不变。

> 注：REST 默认 `pydantic` 行为是忽略多余字段，会让旧调用方传 `tags` 时**静默**返回更宽的结果。此处显式改为 `extra="forbid"`，让错误可见（422）。这是本设计中唯一一处对外严格化，需在审阅时确认。MCP 侧不随此严格化：FastMCP 用 pydantic `arg_model.model_validate()` 校验参数，pydantic 默认 `extra="ignore"`，旧客户端传 `tags` 会被静默丢弃（见 §8）。

## 7. 配置

`ragdb.toml`：

```toml
# 召回方式：hybrid = 稠密 + BM25 双路 RRF 融合；dense = 仅稠密（回滚开关）
recall_mode = "hybrid"
# RRF 融合常数 K（仅 hybrid 生效）：越大越平滑，官方默认 60
rrf_k = 60
```

`Settings` 新增：

```python
recall_mode: Literal["hybrid", "dense"] = "hybrid"
rrf_k: int = 60
```

环境变量覆盖：`RAGDB_RECALL_MODE`、`RAGDB_RRF_K`。分词器与索引列**写死**为常量，不暴露配置（YAGNI）。

## 8. 错误处理与降级

| 场景 | 行为 |
|---|---|
| FTS 索引不存在（读路径） | `_probe_fts_index()` 只读探测；缺失则本次及后续降级 dense，**不创建索引**；索引由写者路径（sync / serve）构建 |
| 写者建索引抛异常 | `ensure_fts_index()` 告警一次（`_fts_warned` 标志），置 `False`；检索不失败 |
| 混合查询执行期异常（索引损坏等） | 告警一次，置 `_fts_ready=False`，**本次回退稠密**，不抛出 |
| 查询无有效词元（纯标点/单字符） | FTS 腿返回空排名，RRF 仅用稠密腿（实测不抛异常） |
| `query=None`（如内部调用只给向量） | 自动走稠密分支 |
| 写者路径并发/重复同步 | `ensure_fts_index()` 加 `threading.Lock`，进程内只建一次；读路径不写索引，不存在读路径并发建索引 |
| REST 传 `tags` | 422 `validation_error`（`extra="forbid"`） |
| MCP 传 `tags` | 工具 `inputSchema` 不含 `tags`；FastMCP 用 pydantic `arg_model.model_validate()` 校验参数，pydantic 默认 `extra="ignore"`，旧客户端传入的 `tags` 被**静默丢弃**、不报错（mcp 1.30.0 实测）。与 REST 的严格化构成**已知且接受的差异**，本设计不额外加严 |

**降级时结果仍正确**：稠密分支与 v1.3.2 行为完全一致。

## 9. 可观测性

`GET /api/v1/health` 新增两个字段（只读、不触发建索引）：

```json
{"recall_mode": "hybrid", "fts_index": "ready | missing | unknown"}
```

`fts_index` 是**进程内**状态：`ready` 索引可用（本进程写者路径已构建，或只读探测到两列齐全）；`missing` 本进程探测到索引缺失或构建失败（检索降级稠密）；`unknown` 本进程尚未完成判定——store 未构建，或已构建但 `fts_ready` 仍为 `None`（尚未发生 sync 或混合检索探测）。health 不主动探测以免产生副作用。`ragdb status` 直接透传 health 输出；serve 未运行时其本地分支不显示该字段。

## 10. 测试计划

### 10.1 单元/快速测试（零模型、零网络）

| 测试 | 位置 | 断言 |
|---|---|---|
| 混合召回命中关键词 | `tests/test_vector_store.py` | 真实临时 lancedb 表 + FTS 索引；中文查询「混合检索」的 target 块排第一 |
| dense 模式不建/不用 FTS | 同上 | `recall_mode="dense"` 后 `fts_ready` 保持 `None`，`list_indices()` 无 FTS |
| 索引缺失时读路径只探测 | 同上 | 无 FTS 索引时 `search(query=...)` 后 `list_indices()` 无 FTS，结果来自稠密 |
| 写者路径建索引 | 同上 | `SyncEngine.run()`（含零变更轮）后 `fts_ready is True`，`list_indices()` 同时含 `content_idx` 与 `title_idx` |
| 只缺一列时补建 | 同上 | 先只建 `content_idx`，`ensure_fts_index()` 后补出 `title_idx`，且不重复建已有的 |
| 仅标题命中也召回 | 同上 | 构造正文无该词、标题含该词的块，hybrid 能召回它 |
| 建索引失败降级 | 同上 | monkeypatch `create_index` 抛异常 → 不抛错、结果来自稠密、`fts_ready is False` |
| 混合查询执行期异常降级 | 同上 | hybrid 查询抛异常 → 告警一次、本次回退稠密、`fts_ready is False` |
| folder 前置过滤在混合模式下生效 | 同上 | 带 folder 时域外块不被召回（两条腿都受限） |
| `rrf_k` 透传 | 同上 | 构造 `VectorStore(rrf_k=1)` 检索不报错且返回结果 |
| query 透传 | `tests/test_retriever.py` | FakeStore 记录 `query`，断言与入参一致 |
| REST 拒绝 tags | `tests/test_api.py` | `POST /api/v1/search` 带 `tags` → 422 |
| MCP 签名收缩 | `tests/test_mcp_tools.py` | `_tool_search` 不接受 `tags`；`list_notes(tag=)` 仍可用 |

删除的旧断言：`test_vector_store.py` 的 tags 过滤用例、`test_retriever.py` 的 tags 透传断言、`test_api.py` / `test_mcp_tools.py` 中 `tags` 相关入参。

### 10.2 慢速真实测试（`RAGDB_SLOW=1`）

`tests/test_models_real.py` 增加一条：真实 bge-m3 + reranker，中文关键词查询断言目标笔记 top1；同时跑一次 `recall_mode="dense"` 对照，仅记录不设硬断言（避免模型版本漂移导致红灯）。

### 10.3 手工验收

对真实库跑三条：① `LangChain Agent 记忆机制`（关键词+语义）② `BGEM3FlagModel`（标识符）③ `独立开发 接单`（中文术语），对比 `recall_mode=dense` 与 `hybrid` 的 top3。

## 11. 迁移与回滚

- **无需 `ragdb rebuild`**：不新增列、不改 schema、不重嵌入；仅新增 FTS 索引（1234 行实测创建可忽略）。
- 回滚：`recall_mode = "dense"` 即刻恢复 v1.3.2 行为；FTS 索引留在磁盘上无副作用。
- `tags` 移除属**不可渐进**的接口收缩：外部 agent 需去掉该参数（REST 侧传 `tags` → 422；MCP 侧因 SDK 忽略未知参数而静默丢弃、不报错——已知且接受的差异，见 §8）。

## 12. 风险

| 风险 | 影响 | 缓解 |
|---|---|---|
| ngram 索引体积随语料增长（两列各一个索引） | 磁盘/建索引时间上升 | 2-3 gram 在万级 chunk 内可接受；`ngram_max_length=3` 已是上限约束 |
| ngram 对英文按 2-3 字符切分，短词误配 | 轻微噪声 | 精排会纠正顺序；RRF 只借排名 |
| RRF 分数是域内相对值 | 跨查询不可横向比较 | 对外展示用 `score_rerank`；`score_dense` 语义在规格中注明 |
| FTS 与新增行的索引一致性 | 可能漏召回 | 实测 0.38 会补扫未索引片段；若未来版本行为变化，`sync` 后调用 `optimize()` 兜底 |
| 删除 tags 后失去「精确排除」能力 | 无法保证「只在这些笔记里搜」 | `folder` 提供目录级精确圈定；若将来需要标签域检索，重加路径见 §4 决策 5（`array_has` 已验证可用，约 15 行） |

## 13. 验收标准

1. `uv run pytest` 全绿（含 §10.1 的混合召回/索引生命周期断言）。
2. `RAGDB_SLOW=1 uv run pytest -m slow` 的真实模型用例通过。
3. 手工三条查询：`hybrid` 的 top3 不差于 `dense`，且至少一条出现「dense 漏、hybrid 中」的改善。
4. 新装/升级路径：serve 运行并完成至少一轮 sync 后，`/api/v1/health` 的 `fts_index == "ready"`（写者进程内）；serve 未运行时 `ragdb status` 走本地分支不显示该字段，CLI 检索在无索引时退化为稠密。
5. `POST /api/v1/search` 传 `tags` 返回 422；MCP `search` 工具签名不含 `tags`。
