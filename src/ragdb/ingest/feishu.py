"""飞书数据源连接器：文档（Docs）与多维表格（Base）只读拉取为 RawDocument。"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from urllib.parse import parse_qs, urlsplit

from ragdb.config import IngestConfig, SourceConfig
from ragdb.ingest.changeset import build_change_set
from ragdb.ingest.connector import SourceConnector, extract_title
from ragdb.ingest.lark_cli import LarkCliError, LarkCliRunner
from ragdb.ingest.schema import ChangeSet, FileStamp, RawDocument

_TOKEN_RE = re.compile(r"[A-Za-z0-9_-]+")
_SAFE_RE = re.compile(r"[^A-Za-z0-9_-]")
_DOC_SEGMENTS = ("docx", "wiki", "docs")
_PAGE_SIZE = 2000
_TITLE_LIMIT = 120


@dataclass(frozen=True)
class DocRef:
    token: str
    source_ref: str
    url: str | None


@dataclass(frozen=True)
class BitableRef:
    base_token: str
    table_id: str | None
    view_id: str | None
    url: str | None


def _valid_token(value: str) -> bool:
    return bool(_TOKEN_RE.fullmatch(value))


def parse_doc_ref(ref: str) -> DocRef:
    """解析飞书文档 URL（/docx/、/wiki/、/docs/）或裸 token。"""
    text = ref.strip()
    if not text:
        raise ValueError(f"飞书文档引用不能为空: {ref!r}")
    if "://" not in text:
        if not _valid_token(text):
            raise ValueError(f"飞书文档 token 不合法: {ref!r}")
        return DocRef(token=text, source_ref=text, url=None)
    parts = urlsplit(text)
    segments = [seg for seg in parts.path.split("/") if seg]
    token: str | None = None
    for idx, seg in enumerate(segments):
        if seg in _DOC_SEGMENTS:
            if idx + 1 >= len(segments):
                raise ValueError(f"无法从飞书文档链接提取合法 token: {ref!r}")
            token = segments[idx + 1]
            break
    if token is None:
        token = segments[-1] if segments else ""
    if not _valid_token(token):
        raise ValueError(f"无法从飞书文档链接提取合法 token: {ref!r}")
    return DocRef(token=token, source_ref=text, url=text)


def parse_bitable_ref(ref: str) -> BitableRef:
    """解析飞书多维表格 /base/<token> URL（含 table/view 参数）或裸 base token。"""
    text = ref.strip()
    if not text:
        raise ValueError(
            f"飞书多维表格引用不能为空（支持 /base/ 链接或裸 token）: {ref!r}")
    if "://" not in text:
        if not _valid_token(text):
            raise ValueError(
                f"飞书多维表格引用不合法（支持 /base/ 链接或裸 token）: {ref!r}")
        return BitableRef(base_token=text, table_id=None, view_id=None, url=None)
    parts = urlsplit(text)
    segments = [seg for seg in parts.path.split("/") if seg]
    if len(segments) < 2 or segments[0] != "base":
        raise ValueError(
            f"飞书多维表格链接须为 /base/<token>（支持 /base/ 链接或裸 token）: {ref!r}")
    base_token = segments[1]
    if not _valid_token(base_token):
        raise ValueError(
            f"飞书多维表格 base token 不合法（支持 /base/ 链接或裸 token）: {ref!r}")
    query = parse_qs(parts.query)
    table_id = _query_token(query, "table", ref)
    view_id = _query_token(query, "view", ref)
    return BitableRef(base_token=base_token, table_id=table_id,
                      view_id=view_id, url=text)


def _query_token(query: dict[str, list[str]], key: str, ref: str) -> str | None:
    values = query.get(key)
    if not values:
        return None
    value = values[0]
    if not _valid_token(value):
        raise ValueError(f"飞书多维表格参数 {key} 不合法: {ref!r}")
    return value


def _display_value(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "是" if value else "否"
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, list):
        parts = [_display_value(item) for item in value]
        return "、".join(p for p in parts if p)
    if isinstance(value, dict):
        if not value:
            return ""
        for key in ("full_address", "name", "text"):
            inner = value.get(key)
            if isinstance(inner, str) and inner.strip():
                return inner.strip()
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    return str(value)


def _collapse_title(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip()


def _collapse_value(value: str) -> str:
    return re.sub(r"\s*\r?\n\s*", " ", value)


def render_record(record: dict, table_name: str) -> tuple[str, str]:
    """把一条多维表格记录渲染为 (title, markdown content)。"""
    record_id = record.get("record_id")
    if not isinstance(record_id, str) or not record_id.strip():
        raise ValueError("多维表格记录缺少 record_id")
    record_id = record_id.strip()

    fields: list[tuple[str, str]] = []
    for key, value in record.items():
        if key == "record_id":
            continue
        rendered = _display_value(value)
        if rendered:
            fields.append((str(key), rendered))

    if fields:
        first = _collapse_title(fields[0][1])
        title = f"{table_name} · {first}"
    else:
        title = f"{table_name} · {record_id}"
    title = title[:_TITLE_LIMIT]

    lines = [
        f"# {title}",
        "",
        f"- 数据表：{table_name}",
        f"- 记录 ID：{record_id}",
        "",
        "## 字段",
    ]
    for key, value in fields:
        lines.append(f"- **{key}**：{_collapse_value(value)}")
    return title, "\n".join(lines)


def _safe_segment(value: str) -> str:
    return _SAFE_RE.sub("_", value)


class FeishuConnector(SourceConnector):
    source_type = "feishu"

    def __init__(self, source: SourceConfig, ingest_cfg: IngestConfig | None = None,
                 runner: LarkCliRunner | None = None):
        self._docs = [parse_doc_ref(ref) for ref in (source.docs or [])]
        self._bitables = [parse_bitable_ref(ref) for ref in (source.bitables or [])]
        self._ingest = ingest_cfg or IngestConfig()
        self._runner = runner if runner is not None else LarkCliRunner(
            source.cli_bin, source.identity, source.timeout_secs)

    # ---------- 文档 ----------

    def _doc_id(self, ref: DocRef) -> str:
        return f"docs/{ref.token}.md"

    def _fetch_doc(self, ref: DocRef) -> RawDocument:
        data = self._runner.run_json([
            "docs", "+fetch", "--doc", ref.source_ref,
            "--doc-format", "markdown",
        ])
        document = data.get("document")
        if not isinstance(document, dict):
            raise LarkCliError("lark-cli 返回的 document 不是对象")
        content = document.get("content")
        if not isinstance(content, str):
            raise LarkCliError("lark-cli 返回的 document.content 不是字符串")
        raw_title = document.get("title")
        if isinstance(raw_title, str) and raw_title.strip():
            title = raw_title.strip()
        else:
            title = extract_title(content, ref.token)
        metadata: dict = {
            "document_id": document.get("document_id") or "",
            "revision_id": document.get("revision_id") or "",
        }
        if ref.url is not None:
            metadata["external_url"] = ref.url
        return RawDocument(
            source_type=self.source_type,
            source_id=self._doc_id(ref),
            title=title,
            content=content,
            metadata=metadata,
        )

    # ---------- 多维表格 ----------

    def _list_tables(self, ref: BitableRef) -> list[tuple[str, str]]:
        data = self._runner.run_json([
            "base", "+table-list", "--base-token", ref.base_token,
        ])
        tables = data.get("tables")
        if not isinstance(tables, list):
            raise LarkCliError("lark-cli 返回的 tables 不是列表")
        if data.get("has_more"):
            raise LarkCliError(
                f"lark-cli 返回的数据表列表未完整获取（has_more={data.get('has_more')!r}，"
                "存在分页/截断）——拒绝处理以避免误删")
        total = data.get("total")
        if (isinstance(total, int) and not isinstance(total, bool)
                and total > len(tables)):
            raise LarkCliError(
                f"lark-cli 返回的数据表列表未完整获取（已获取 {len(tables)}，"
                f"total={total}，可能分页/截断）——拒绝处理以避免误删")
        out: list[tuple[str, str]] = []
        for item in tables:
            if not isinstance(item, dict):
                raise LarkCliError("lark-cli 返回的 tables 项不是对象")
            table_id = item.get("id") or item.get("table_id")
            if not isinstance(table_id, str) or not table_id.strip():
                raise LarkCliError("lark-cli 返回的数据表缺少 id")
            table_id = table_id.strip()
            name = item.get("name") or item.get("table_name")
            table_name = name if isinstance(name, str) and name.strip() else table_id
            out.append((table_id, table_name))
        return out

    def _list_records(self, ref: BitableRef, table_id: str,
                      remaining: int) -> list[dict]:
        offset = 0
        records: list[dict] = []
        while True:
            page = self._runner.record_page(
                ref.base_token, table_id, view_id=ref.view_id,
                offset=offset, limit=_PAGE_SIZE)
            records.extend(page.records)
            if len(records) > remaining:
                limit = self._ingest.max_files_per_source
                raise ValueError(f"达到文件数上限（{limit}）——该表未索引")
            if not page.has_more:
                break
            next_offset = page.next_offset
            if (not isinstance(next_offset, int) or isinstance(next_offset, bool)
                    or next_offset <= offset):
                raise LarkCliError(
                    f"分页信息无效（has_more 为真但 next_offset 缺失或未递增）: "
                    f"offset={offset}, next_offset={next_offset!r}")
            offset = next_offset
        return records

    def _record_doc(self, ref: BitableRef, table_id: str, table_name: str,
                    record: dict) -> RawDocument:
        title, content = render_record(record, table_name)
        record_id = record["record_id"].strip()
        source_id = (
            f"bitables/{_safe_segment(ref.base_token)}/"
            f"{_safe_segment(table_id)}/{_safe_segment(record_id)}.md"
        )
        metadata: dict = {
            "base_token": ref.base_token,
            "table_id": table_id,
            "record_id": record_id,
            "table_name": table_name,
        }
        if ref.url is not None:
            metadata["external_url"] = ref.url
        return RawDocument(
            source_type=self.source_type,
            source_id=source_id,
            title=title,
            content=content,
            metadata=metadata,
        )

    # ---------- SourceConnector ----------

    def fetch_all(self) -> list[RawDocument]:
        docs: list[RawDocument] = [self._fetch_doc(ref) for ref in self._docs]
        used = len(docs)
        limit = self._ingest.max_files_per_source
        for ref in self._bitables:
            tables = self._list_tables(ref)
            if ref.table_id is not None:
                matching = [t for t in tables if t[0] == ref.table_id]
                if not matching:
                    raise ValueError(f"未找到数据表：{ref.table_id}")
                tables = matching
            for table_id, table_name in tables:
                remaining = max(limit - used, 0)
                records = self._list_records(ref, table_id, remaining)
                for record in records:
                    if (not isinstance(record, dict)
                            or not isinstance(record.get("record_id"), str)
                            or not record["record_id"].strip()):
                        raise ValueError(
                            f"多维表格记录缺少 record_id（数据表 {table_id}）")
                    docs.append(self._record_doc(ref, table_id, table_name, record))
                    used += 1
        return docs

    def fetch_changes(self, known: dict[str, FileStamp]) -> ChangeSet:
        current: dict[str, FileStamp] = {}
        fetched: dict[str, RawDocument] = {}
        failures: list[tuple[str, str]] = []
        used = 0
        limit = self._ingest.max_files_per_source

        def preserve(prefix: str) -> None:
            for key, value in known.items():
                if key.startswith(prefix):
                    current[key] = value

        for ref in self._docs:
            sid = self._doc_id(ref)
            if used >= limit:
                failures.append(
                    (sid, f"达到文件数上限（{limit}）——其余文档未索引"))
                preserve(sid)
                continue
            try:
                doc = self._fetch_doc(ref)
            except Exception as exc:  # noqa: BLE001 —— 单文档失败不得阻断其余资源
                failures.append((sid, str(exc)))
                preserve(sid)
                continue
            used += 1
            fetched[sid] = doc
            current[sid] = (0.0, len(doc.content.encode("utf-8")),
                            doc.content_hash)

        for ref in self._bitables:
            base_prefix = f"bitables/{_safe_segment(ref.base_token)}/"
            if used >= limit:
                failures.append((
                    base_prefix,
                    f"达到文件数上限（{limit}）——其余多维表格未索引"))
                preserve(base_prefix)
                continue
            try:
                tables = self._list_tables(ref)
            except Exception as exc:  # noqa: BLE001 —— 单 Base 枚举失败隔离
                failures.append((base_prefix, str(exc)))
                preserve(base_prefix)
                continue
            if ref.table_id is not None:
                matching = [t for t in tables if t[0] == ref.table_id]
                if not matching:
                    table_prefix = f"{base_prefix}{_safe_segment(ref.table_id)}/"
                    failures.append((table_prefix, f"未找到数据表：{ref.table_id}"))
                    preserve(table_prefix)
                    continue
                tables = matching
            for table_id, table_name in tables:
                table_prefix = f"{base_prefix}{_safe_segment(table_id)}/"
                if used >= limit:
                    failures.append((
                        table_prefix,
                        f"达到文件数上限（{limit}）——其余多维表格未索引"))
                    preserve(table_prefix)
                    continue
                try:
                    records = self._list_records(ref, table_id, limit - used)
                    table_docs = []
                    for record in records:
                        if (not isinstance(record, dict)
                                or not isinstance(record.get("record_id"), str)
                                or not record["record_id"].strip()):
                            raise ValueError(
                                f"多维表格记录缺少 record_id（数据表 {table_id}）")
                        table_docs.append(
                            self._record_doc(ref, table_id, table_name, record))
                except Exception as exc:  # noqa: BLE001 —— 单表拉取失败隔离
                    failures.append((table_prefix, str(exc)))
                    preserve(table_prefix)
                    continue
                for doc in table_docs:
                    used += 1
                    fetched[doc.source_id] = doc
                    current[doc.source_id] = (
                        0.0, len(doc.content.encode("utf-8")), doc.content_hash)

        cs = build_change_set(known, current, lambda sid: fetched[sid])
        cs.failed = failures + cs.failed
        return cs
