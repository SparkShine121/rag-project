# 飞书数据源（Docs + 多维表格）设计规格

> 日期：2026-12-23
> 状态：已获用户批准
> 关联计划：`docs/superpowers/plans/2026-12-23-feishu-source.md`

## 1. 目标

为 ragdb 新增 `feishu` 数据源类型：通过飞书官方 CLI `lark-cli`（`larksuite/cli`）只读拉取指定飞书云文档与多维表格记录，纳入现有增量同步、切块、混合检索与三通道返回体系。

## 2. 非目标

- 不索引文档内嵌图片、附件、白板、评论；仅索引文档 Markdown 正文与多维表格单元格文本。
- 不自动发现云盘全部文档；范围由 `ragdb.toml` 显式指定。
- 不直接调用飞书 OpenAPI，不在 ragdb 保存 App ID / App Secret。
- 不对飞书执行任何写操作。
- 不支持电子表格（Sheet）；文档与多维表格（Base）之外的类型不纳入。
- 不在 ragdb 进程内实现 OAuth 登录；认证复用 `lark-cli` 本地登录态。

## 3. 配置

`SourceConfig` 新增类型与字段：

```toml
[[sources]]
name = "feishu"
type = "feishu"
cli_bin = "lark-cli"   # 可选，默认 lark-cli
identity = "user"      # user（默认）| bot
timeout_secs = 60      # 单次 CLI 调用超时（秒）
docs = [
  "https://xxx.feishu.cn/docx/xxxxxxxx",   # 支持 /docx/、/wiki/ URL 或裸 token
]
bitables = [
  "https://xxx.feishu.cn/base/bascnxxxxxxxx?table=tblxxxxxxxx&view=vewxxxxxxxx",
]
```

规则：

- `name` 沿用既有限制（非空、不含 `/`、无首尾空白）。
- `type == "feishu"` 时，`docs` 与 `bitables` 至少提供一个非空列表；列表项不得为空字符串或纯空白。
- `identity` 仅允许 `user` / `bot`，默认 `user`。
- `timeout_secs` 必须为正整数，默认 60。
- `bitables` 项支持 `/base/<base_token>` URL 或裸 base token；URL 查询参数 `table` 限定单表、`view` 限定视图；未指定 `table` 时枚举该 Base 全部数据表。
- 装配期由工厂检查 `cli_bin` 是否可执行；缺失时抛出 `ValueError`，提示安装命令与登录步骤。
- 测试通过 `RAGDB_NO_CWD_CONFIG=1` 隔离真实配置（既有机制不变）。

## 4. 组件

### 4.1 `LarkCliRunner`（`src/ragdb/ingest/lark_cli.py`）

职责：封装 `lark-cli` 子进程调用与输出解析，不包含任何数据源映射逻辑。

- `LarkCliError(RuntimeError)`：CLI 缺失、超时、非零退出、错误信封、非法 JSON 响应统一抛出。
- `LarkCliRunner(binary="lark-cli", identity="user", timeout_secs=60)`：
  - `run_json(args: list[str]) -> dict`：追加 `--as <identity>` 与 `--format json`，解析 stdout 成功信封并返回 `data`。退出码非 0、stdout 非 JSON、或信封 `ok != true` 时抛 `LarkCliError`，消息包含 CLI 返回的 `error.message` / `error.hint` 或 stderr（截断）。
  - `record_page(base_token, table_id, view_id=None, offset=0, limit=2000) -> RecordPage`：在临时目录中执行 `base +record-list --format ndjson --output records.ndjson --limit ... --offset ...`，读取 NDJSON 并返回 `RecordPage(records, has_more, next_offset)`。stdout 兼容直接 manifest 对象或 `{ok:true,data:manifest}` 信封。页码超限由调用方处理。
- 子进程一律以参数列表调用（`shell=False`），不拼接 shell 字符串。
- `RecordPage` dataclass 字段：`records: list[dict]`、`has_more: bool`、`next_offset: int | None`。

### 4.2 `FeishuConnector`（`src/ragdb/ingest/feishu.py`）

实现既有 `SourceConnector` 接口：

- `fetch_all() -> list[RawDocument]`：拉取全部配置资源；任一资源失败即抛出异常（同步链路只使用 `fetch_changes`）。
- `fetch_changes(known: dict[str, FileStamp]) -> ChangeSet`：逐资源拉取 → 构造当前戳 → 调用共享 `build_change_set`。

配置引用解析：

- 文档引用：URL 提取 `/docx/`、`/wiki/`、`/docs/` 后 token；裸 token 直接使用；无法提取合法 token 时在构造期抛出 `ValueError`。
- Base 引用：URL 提取 `/base/<base_token>` 与查询参数 `table` / `view`；裸 token 作为 `base_token`；非 `/base/` URL 在构造期抛出 `ValueError`。

#### 文档映射

- CLI：`docs +fetch --doc <原始引用> --doc-format markdown`（经 `run_json`）。
- 读取 `data.document.content`（Markdown）、`document_id`、`revision_id`。
- `RawDocument`：
  - `source_type = "feishu"`
  - `source_id = "docs/<配置 token>.md"`
  - `title`：优先文档对象 `title` 字段；否则用 `extract_title(content, token)`
  - `content`：Markdown 正文
  - `metadata`：`document_id`、`revision_id`；原始配置为完整 URL 时附 `external_url`
- content hash 为正文 SHA-256（不使用 revision_id 作为 hash）。

#### 多维表格映射

- Base 表枚举：`base +table-list --base-token <base_token>`；兼容表项键 `id`/`table_id` 与 `name`/`table_name`。若响应 `has_more` 为真或 `total > 已返回表数`，按 fail-closed 抛出 `LarkCliError`（保留该 Base 既有索引，不自动翻页——单页上限外的表不处理，避免把截断表误判为删除）。
- 若配置了 `table`，仅处理该表；找不到指定表记入失败并保留该表既有状态。
- 读取记录：`base +record-list --base-token ... --table-id ... [--view-id ...]`，按 `offset` 从 0 开始，以 `has_more` / `next_offset` 翻页，直到完整；`next_offset` 缺失或未递增视为错误（防止无限循环）。
- **每条记录一篇文档**：
  - `source_id = "bitables/<base_token>/<table_id>/<record_id>.md"`
  - `title = "<表名> · <首个非空字段值>"`，无值回退 `<表名> · <record_id>`；换行折叠为空格，长度上限 120 字符
  - `content`：
    ```markdown
    # <title>

    - 数据表：<表名>
    - 记录 ID：<record_id>

    ## 字段

    - **<字段名>**：<可读值>
    ```
    空值字段省略；列表用 `、` 连接；对象优先取 `full_address` / `name` / `text`，否则 JSON；布尔渲染为 `是` / `否`；`record_id` 不重复渲染为字段。
  - `metadata`：`base_token`、`table_id`、`record_id`、`table_name`；配置为 URL 时附 `external_url`
- 缺少 `record_id` 的记录视为该表拉取失败。

#### 上限与失败语义

- `max_files_per_source` 统计文档数 + 记录数。已达上限时，不再拉取剩余资源：向 `ChangeSet.failed` 追加一条上限说明，并保留对应资源前缀的已知状态。
- 单个文档拉取失败：记录 `(source_id, 原因)` 到 `failed`；若 `known` 中有该 `source_id`，把旧戳原样放入 `current`，避免被判定删除。
- 单个 Base 表枚举失败：保留该 Base 前缀下全部 `known` 条目。
- 单张表拉取失败（含分页错误、超上限、缺 `record_id`）：保留该表前缀 `bitables/<base_token>/<table_id>/` 下全部 `known` 条目。
- 成功拉取资源中消失的文档/记录、配置中移除的资源：交给 `build_change_set` 正常删除并清理索引。
- 单个资源失败不阻断同一来源下其他资源的同步；由既有 `MultiSourceConnector` 前缀化后最终 source_id 形如 `feishu/docs/<token>.md`。

### 4.3 工厂（`src/ragdb/ingest/factory.py`）

- `cfg.type == "feishu"`：检查 `shutil.which(cfg.cli_bin)`；缺失抛出 `ValueError`（含安装与登录提示）；存在则构造 `FeishuConnector(cfg, ingest_cfg=settings.effective_ingest(cfg))`。

### 4.4 现有链路复用

- `source_id` 以 `.md` 结尾的文档走 `IngestPipeline` → `parse_note` → `Chunker`；标题链、`external_url`、`content_hash` 沿用既有行为。
- 不修改 `store`、`retrieve`、`api`、`mcp_server`、`cli`。

## 5. 测试策略

- `tests/test_lark_cli.py`：通过真实子进程 + 假 `lark-cli` 可执行脚本验证成功信封、失败信封解析、非零退出、超时、`--as` 身份、`record_page` NDJSON 写入与分页字段。
- `tests/test_feishu_connector.py`：使用假 CLI 覆盖文档拉取与更新/删除、失败保留旧状态、Bitable 表枚举/URL 参数/分页/记录渲染/删除、`max_files` 上限、缺少 `record_id`、引用解析错误、Markdown 切块与 `external_url` 传递。
- `tests/test_config.py` / `tests/test_factory.py`：配置校验、工厂装配、CLI 缺失报错、`ingest_cfg` 传递。
- 全量快速测试与 `ruff check .` 作为完成门槛；真实 `lark-cli` 联调待用户安装并登录后另行冒烟。

## 6. 已确认的取舍

- 用户已确认：官方 `lark-cli`；显式配置 `docs` / `bitables`；多维表格按记录入库；本轮不安装、不登录。
- v1 不做轮询缓存或 revision 轻量探测：每次同步按配置拉取，频率由全局 `interval_secs` 控制。
- 不修改用户当前未提交的 `ragdb.toml`；配置示例放 README 与规格文档。
