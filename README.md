# ragdb — 个人 RAG 数据库

把知识库变成可语义检索的个人 RAG 服务：本地 BAAI 模型（bge-m3 嵌入 + bge-reranker-v2-m3 重排，Apple GPU/MPS），经 **stdio MCP / Streamable HTTP MCP / localhost REST** 三通道供 Claude、OpenClaw、Hermes 等多 agent 只读调用。

![ragdb 架构图](docs/diagrams/ragdb-architecture.visual-check.2048x1320.light.png)

## 功能特性

- **多知识源**：`ragdb.toml` 的 `[[sources]]` 同时接入 Obsidian vault、GitHub 仓库（公开/私有）、本地任意文件夹与飞书云文档/多维表格（经官方 `lark-cli`，只读，多维表格每记录一篇，单资源失败保留旧索引），来源前缀化互不冲突，增删来源自动清理孤儿索引
- **多类型内容**：Markdown 按标题切块；代码文件启发式切块（符号名进标题链）；PDF 按页切块；扫描版 PDF 自动回退 **Apple Vision OCR**（本机推理）
- **检索质量**：稠密向量 + BM25（ngram 分词，正文/标题双列）双路召回 top-20 → RRF 融合 → 精排候选按 `group_by` 选择（`note`=按笔记去重、每篇保留最高分块；`chunk`=每篇最多 `max_chunks_per_note` 块（0=不限），返回层按 ±1 窗口去重）→ 交叉编码精排前 5 篇（精排分低于 0.01 丢弃） → small-to-big 聚合（块检索单位、返回单位由 `group_by` 决定：`note`=笔记，`chunk`=块；token 预算裁剪）；`group_by = "chunk"` 时同一 `source_id` 可重复出现（不同页/段），默认 `note` 保持一笔记一条；`recall_mode = "dense"` 可一键回滚纯向量
- **增量同步**：mtime → hash 两级对比，移动零重嵌入；GitHub 走 Git Blobs API，未变更文件零下载
- **三通道接入**：stdio MCP（Claude/Hermes/OpenClaw）· Streamable HTTP MCP（`/mcp`）· REST API，全部只读
- **隐私优先**：全链路本机运行（模型 MPS fp16、OCR 走系统 Vision 框架），vault 只读、单写者锁、无公网暴露

## 检索性能（M4 实测）

热查询 **0.7-1.2s**（含重排），模型冷加载 ~15s/进程；全项目磁盘占用 < 5GB。

## 快速开始

```bash
uv sync --extra dev                 # 安装依赖（uv 自动准备 Python 3.12）
uv run ragdb sync                   # 建索引（模型首次下载约 4.5GB，走 hf-mirror）
uv run ragdb search "你的查询"       # 命令行检索
uv run ragdb serve                  # 常驻服务（REST :8770 + /mcp + 30s 后台同步）
```

## 配置飞书数据源（可选）

飞书文档与多维表格经官方 `lark-cli` 只读拉取，需先安装 CLI 并完成登录：

```bash
npx @larksuite/cli@latest install   # 安装 lark-cli
lark-cli config init                # 初始化配置
lark-cli auth login                 # 登录飞书账号
```

在 `ragdb.toml` 中追加来源（`docs` 与 `bitables` 至少配置一项）：

```toml
[[sources]]
name = "feishu"
type = "feishu"
cli_bin = "lark-cli"          # 可选：lark-cli 可执行文件路径，默认 lark-cli
identity = "user"             # 可选：user（默认）| bot，传给 CLI 的 --as
timeout_secs = 60             # 可选：单次 CLI 调用超时（秒），默认 60
docs = [                      # 飞书云文档：支持 /docx/、/wiki/、/docs/ URL 或裸 token
  "https://xxx.feishu.cn/docx/xxxxxxxx",
]
bitables = [                  # 多维表格：支持 /base/<token> URL（可带 table/view 参数）或裸 base token
  "https://xxx.feishu.cn/base/bascnxxxxxxxx?table=tblxxxxxxxx&view=vewxxxxxxxx",
]
```

多维表格每条记录渲染为一篇 Markdown 入库；同步时单文档/单表失败保留旧索引。

## 接入 Claude Code / Desktop（`mcpServers`）

```json
{ "ragdb": { "command": "uv", "args": ["run", "ragdb-mcp"], "cwd": "<本项目路径>" } }
```

## 接入 Hermes

推荐用仓库自带的 **`ragdb-mcp-launcher.sh`** 启动器（自动固定 cwd、启用模型离线模式、直连 venv 入口，不依赖 uv/PATH）：

```yaml
# ~/.hermes/config.yaml
mcp_servers:
  ragdb:
    command: "<本项目路径>/ragdb-mcp-launcher.sh"
```

也可用标准方式（`command: "uv", args: ["run", "ragdb-mcp"], cwd: <项目路径>`）或指向 `http://127.0.0.1:8770/mcp`。其它 agent（含无 MCP 能力的）见接入指南。

## 文档

| 文档 | 内容 |
|---|---|
| [智能体接入与操作指南](docs/智能体接入指南.md) | 给接入 agent 的完整操作手册（三通道配置、端点参考、排障） |
| [设计规格](docs/superpowers/specs/2026-09-08-rag-database-design.md) | 接口/常量/约束的唯一权威 |
| [ragdb.toml](ragdb.toml) | 全参数带语义备注的配置文件 |
| [架构图](docs/diagrams/ragdb-architecture.html) | 可交互 HTML（暗/亮主题、缩放、关系追踪） |
| [项目配置清单](项目配置清单.md) | 环境事实与已知坑 |

## 版本演进

| 版本 | 内容 |
|---|---|
| v0.1.0 | 单源 RAG（Obsidian）+ 三通道接入 |
| v0.1.1 | 多渠道 `[[sources]]`（Obsidian + GitHub 仓库）+ blob-sha 增量 |
| v0.1.2 | 多类型内容：代码启发式切块、PDF 按页 + Apple Vision OCR、folder 来源、`[ingest]` 过滤 |
| v0.1.3 | 模型空闲卸载（TTL）：空闲自动释放权重（footprint 实测省 62%），下次检索自动重载；health 暴露 TTL/空闲观测字段 |
| v0.1.3.1 | stdio MCP（ragdb-mcp）接入同一 TTL 空闲卸载：进程保持存活仅释放权重，agent 会话连接不断开 |
| v0.1.3.2 | serve 空闲自杀（supervised exit）：launchd 监督下空闲超 TTL 整进程退出并秒级重启（空闲内存 ~250MB），agent 下次调用透明重连 |
| v0.1.4 | 混合检索：dense + BM25（ngram，正文/标题双列）+ RRF 融合；`recall_mode`/`rrf_k` 可配；移除检索侧 tags 过滤（浏览仍可用 `list_notes(tag=)`） |
| v0.1.5（开发中） | 飞书数据源：经官方 `lark-cli` 只读接入飞书文档与多维表格（每记录一篇，失败保留旧索引） |

## 开发

```bash
uv run pytest                       # 全量快速测试（约 18s，零模型零网络）
RAGDB_SLOW=1 uv run pytest -m slow  # 真实模型慢速测试
uv run ruff check .                 # Lint
```

测试策略与架构详见[设计规格](docs/superpowers/specs/2026-09-08-rag-database-design.md)。

## 硬约束

vault 全链路**只读**；单写者（serve 持 `ragdb.lock`）；MCP/HTTP 只读无写工具；不暴露公网。

## License

[MIT](LICENSE)
