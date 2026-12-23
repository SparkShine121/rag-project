# 飞书数据源（Docs + 多维表格）Implementation Plan

> **For agentic workers:** 用 dev-workflow 阶段四（TDD 实现）逐任务执行本计划。步骤用 checkbox（`- [ ]`）语法跟踪。

**Goal:** 通过官方 `lark-cli` 把配置指定的飞书云文档与多维表格记录接入 ragdb 现有同步、切块和检索链路。

**Architecture:** `LarkCliRunner` 封装只读 CLI 子进程协议；`FeishuConnector` 复用 `SourceConnector`，把文档 Markdown 与「每条记录一篇」的 Markdown 文档转换为 `RawDocument`，失败时保留对应资源已知戳，配置工厂按 `type = "feishu"` 装配。

**Tech Stack:** Python 3.12、pydantic v2、pytest、subprocess（stdlib）、现有 `SourceConnector`/`build_change_set`/`IngestPipeline`。

## Global Constraints

- 全链路只读：仅允许 `docs +fetch`、`base +table-list`、`base +record-list` 三个读命令；不写飞书。
- 子进程必须用参数列表调用，禁止 `shell=True`。
- 单资源失败不得导致既有索引被误删：保留对应前缀的 known 戳，并记录 `ChangeSet.failed`。
- 配置校验在 `SourceConfig` 完成；CLI 可执行文件存在性在工厂装配时校验。
- 测试零网络、零真实 `lark-cli` 依赖；通过临时假可执行脚本覆盖真实子进程边界。
- 测试命令统一：`PYTHONPATH="$PWD/src" /Users/xuxu/Documents/Claude项目/RAG项目/.venv/bin/python -m pytest -q`（worktree 无 `.venv`，只读复用主仓 venv）；lint：同解释器 `-m ruff check .`。
- 每个任务完成前运行对应测试并提交实现文件与测试的同一笔 commit。

---

### Task 1: 配置字段与 `LarkCliRunner`

**Files:**
- Modify: `src/ragdb/config.py`
- Create: `src/ragdb/ingest/lark_cli.py`
- Create: `tests/fake_lark_cli.py`
- Create: `tests/test_lark_cli.py`
- Modify: `tests/test_config.py`

**Interfaces:**
- Consumes: 既有 `SourceConfig`、`Settings.load`。
- Produces:
  - `SourceConfig` 新字段：`docs: list[str] | None = None`、`bitables: list[str] | None = None`、`cli_bin: str = "lark-cli"`、`identity: Literal["user", "bot"] = "user"`、`timeout_secs: int = 60`；`type` 新增 `"feishu"`。
  - `class LarkCliError(RuntimeError)`。
  - `@dataclass class RecordPage: records: list[dict]; has_more: bool; next_offset: int | None`。
  - `class LarkCliRunner(binary: str = "lark-cli", identity: str = "user", timeout_secs: int = 60)`，方法 `run_json(args: list[str]) -> dict`、`record_page(base_token: str, table_id: str, view_id: str | None = None, offset: int = 0, limit: int = 2000) -> RecordPage`。
  - `tests/fake_lark_cli.py` 假 CLI：读取 `FAKE_LARK_SCENARIO`（JSON 路径）、追加调用日志到 `FAKE_LARK_LOG`，支持 docs fetch、table-list、record-list（NDJSON 输出与分页）。

**Steps:**
- [ ] **Step 1: 写配置与 runner 失败测试**（见下方测试代码）
- [ ] **Step 2: 跑测试确认失败**（`test_feishu_config_validation` 等因字段/校验缺失失败；runner 测试因模块不存在失败）
- [ ] **Step 3: 实现 `config.py` 字段与校验、`lark_cli.py`、`tests/fake_lark_cli.py`**
- [ ] **Step 4: 跑 `tests/test_config.py tests/test_lark_cli.py` 确认通过**
- [ ] **Step 5: 提交**：`config.py`、`lark_cli.py`、`fake_lark_cli.py`、`test_lark_cli.py`、`test_config.py`

测试要点（实际测试文件由实现者按此编写）：

```python
def test_feishu_config_requires_refs():
    with pytest.raises(ValueError, match="docs|bitables"):
        SourceConfig(name="feishu", type="feishu")

def test_feishu_config_accepts_docs_and_identity():
    cfg = SourceConfig(name="feishu", type="feishu", docs=["docxToken"], identity="bot")
    assert cfg.bitables is None and cfg.identity == "bot"
```

```python
def test_runner_parses_docs_success(monkeypatch, tmp_path):
    # fake scenario: docs{"https://x/docx/abc": {"document_id": "abc", "content": "# T\n正文"}}
    data = runner.run_json(["docs", "+fetch", "--doc", "https://x/docx/abc", "--doc-format", "markdown"])
    assert data["document"]["content"] == "# T\n正文"
    # 日志断言 --as user 与 --format json 被传递

def test_runner_error_envelope_includes_hint(monkeypatch, tmp_path):
    with pytest.raises(LarkCliError, match="permission|auth login"):
        runner.run_json([...失败场景...])

def test_runner_timeout(tmp_path):
    # 可执行脚本仅 sleep 2；timeout_secs=0.1
    with pytest.raises(LarkCliError, match="超时"):
        LarkCliRunner(binary=str(sleep_script), timeout_secs=0.1).run_json(["docs", "+fetch"])

def test_record_page_reads_ndjson_and_next_offset(monkeypatch, tmp_path):
    page = runner.record_page("base", "tbl", offset=0, limit=2)
    assert page.records == [{"record_id": "rec1", "标题": "A"}, {"record_id": "rec2", "标题": "B"}]
    assert page.has_more is True and page.next_offset == 2
```

---

### Task 2: `FeishuConnector`（Docs + 多维表格）

**Files:**
- Create: `src/ragdb/ingest/feishu.py`
- Create: `tests/test_feishu_connector.py`

**Interfaces:**
- Consumes: `LarkCliRunner` / `RecordPage` / `LarkCliError`（Task 1）、`SourceConfig`、`IngestConfig`、`SourceConnector`、`build_change_set`、`extract_title`。
- Produces:
  - `parse_doc_ref(ref: str) -> DocRef(token, source_ref, url)`
  - `parse_bitable_ref(ref: str) -> BitableRef(base_token, table_id, view_id, url)`
  - `render_record(record: dict, table_name: str, base_token: str, table_id: str, external_url: str | None = None) -> tuple[str, str]`（返回 title, content）
  - `class FeishuConnector(SourceConnector)`：`__init__(source: SourceConfig, ingest_cfg: IngestConfig | None = None, runner: LarkCliRunner | None = None)`；实现 `fetch_all()` 与 `fetch_changes(known)`。
  - source_id 约定：`docs/<token>.md`、`bitables/<base_token>/<table_id>/<record_id>.md`。

**Steps:**
- [ ] **Step 1: 写失败测试（见下）**
- [ ] **Step 2: 跑测试确认因模块缺失失败**
- [ ] **Step 3: 实现 `feishu.py`**
- [ ] **Step 4: 跑 `tests/test_feishu_connector.py` 确认通过**
- [ ] **Step 5: 提交**：`feishu.py` + `tests/test_feishu_connector.py`

测试清单：

```python
def test_docs_fetch_all_markdown_and_metadata(...):
    docs = conn.fetch_all()
    assert docs[0].source_id == "docs/abc.md"
    assert docs[0].title == "文档标题"
    assert docs[0].content == "# 文档标题\n正文"
    assert docs[0].metadata["external_url"] == "https://x.feishu.cn/docx/abc"
    assert docs[0].metadata["document_id"] == "abc"

def test_docs_fetch_changes_add_modify_unchanged_delete(...):
    # known 为空 → added；known 同内容 → unchanged；配置中移除文档 → deleted
    # 修改正文后 → modified，hash 变化

def test_docs_failure_preserves_known_and_reports_failed(...):
    # known 含 docs/abc.md，fake CLI 返回错误 → cs.deleted == []，cs.unchanged == 1，cs.failed 非空

def test_bitable_enumerates_tables_and_one_doc_per_record(...):
    # table-list → 2 表（id/name 兼容）；record-list 分页 limit=2：
    # 记录渲染标题、字段、source_id、metadata（base_token/table_id/record_id/table_name）
    # 分页两次调用 offset=0/2 均出现在调用日志

def test_bitable_table_query_limits_and_view_id_forwarded(...):
    # URL ?table=tblB&view=vew1 → 只抓 tblB，调用日志含 --view-id vew1，无 tblA 的 record-list

def test_bitable_failure_preserves_table_known(...):
    # record-list 失败 → 该表 known 不出现在 deleted，其他表/文档照常同步，failed 含原因

def test_max_files_cap_marks_failed_and_preserves_known(...):
    # max_files_per_source=2（docs 1 + 记录 1）→ 超限资源 failed，对应 known 不删

def test_render_record_nested_values():
    # 人员 [{"name":"张三"}] → 张三；多选 ["A","B"] → A、B；空字段省略；bool → 是/否

def test_connector_parses_invalid_refs():
    # /wiki/ 与裸 token 文档可解析；/base/ URL 解析 table/view；非 /base/ URL 抛 ValueError

def test_record_missing_record_id_fails_table(...):
    # 保留 known、failed 非空，不产生 source_id 含 None
```

渲染约定：

```markdown
# 表名 · 首个非空字段值

- 数据表：表名
- 记录 ID：rec1

## 字段

- **字段A**：值A
- **字段B**：值B
```

---

### Task 3: 工厂装配、切块链路验证与文档同步

**Files:**
- Modify: `src/ragdb/ingest/factory.py`
- Modify: `tests/test_factory.py`
- Modify: `README.md`
- Modify: `CLAUDE.md`（仅当定位/文档清单需要同步时）
- Modify: `项目配置清单.md`（补充飞书 CLI 环境事实）
- Create: `tests/test_feishu_pipeline.py`

**Interfaces:**
- Consumes: `FeishuConnector`、`Settings.effective_ingest`、`IngestPipeline`、`Chunker`、`parse_note`。
- Produces: `build_connectors` 支持 `cfg.type == "feishu"`；缺失 CLI 时 `ValueError` 含 `lark-cli` 与安装提示。

**Steps:**
- [ ] **Step 1: 写失败测试**：工厂构建 `FeishuConnector`、缺失 CLI 报 `ValueError`、`include_exts`/`max_files_per_source` 覆盖传递给 connector；用 `IngestPipeline.chunk` 验证文档 Markdown 与记录 Markdown 按标题切块且 `external_url` 传递。
- [ ] **Step 2: 跑测试确认失败**
- [ ] **Step 3: 实现工厂分支并同步 README / 环境文档**
- [ ] **Step 4: 跑 Task 3 测试及全量 pytest + ruff，GREEN 后提交**
- [ ] **Step 5: 提交**：`factory.py`、测试、README、环境文档

```python
def test_factory_builds_feishu_connector_with_ingest_cfg(monkeypatch, tmp_path):
    fake = tmp_path / "lark-cli"
    fake.write_text("#!/bin/sh\n"); fake.chmod(0o755)
    cfg = SourceConfig(name="fs", type="feishu", cli_bin=str(fake),
                       docs=["docxToken"], max_files_per_source=7)
    items = build_connectors(Settings(sources=[cfg]))
    from ragdb.ingest.feishu import FeishuConnector
    assert isinstance(items[0][1], FeishuConnector)
    assert items[0][1]._ingest.max_files_per_source == 7

def test_factory_rejects_missing_feishu_cli():
    cfg = SourceConfig(name="fs", type="feishu", cli_bin="definitely-missing-lark-cli", docs=["docxToken"])
    with pytest.raises(ValueError, match="lark-cli|安装"):
        build_connectors(Settings(sources=[cfg]))
```

---

## Self-Review

- 规格覆盖：配置字段/校验 → Task 1；CLI 封装 → Task 1；文档与 Bitable 映射、失败保留 → Task 2；工厂与链路段 → Task 3；文档同步 → Task 3。
- 类型一致性：`run_json` 返回 `data` dict；`record_page` 返回 `RecordPage`；`FeishuConnector` 接受注入 runner 便于测试。
- 无占位符：所有行为、状态与失败语义已明确。
- 真实 CLI 未安装：Task 3 文档需注明「真实联调待安装登录后验证」，不得声称已线上验证。
