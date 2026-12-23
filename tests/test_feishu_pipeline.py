"""飞书文档/记录 Markdown → IngestPipeline 切块链路测试（零模型、零网络）。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from ragdb.config import SourceConfig
from ragdb.ingest.chunker import Chunker
from ragdb.ingest.feishu import FeishuConnector, render_record
from ragdb.ingest.parser import parse_note
from ragdb.ingest.pipeline import IngestPipeline
from ragdb.ingest.schema import RawDocument

FAKE_CLI = Path(__file__).parent / "fake_lark_cli.py"


def _pipeline() -> IngestPipeline:
    return IngestPipeline(
        chunker=Chunker(token_counter=len),
        code_chunker=None,
        pdf_parser=None,
        token_counter=len,
    )


def _write_wrapper(tmp_path: Path) -> Path:
    wrapper = tmp_path / "lark-cli"
    wrapper.write_text(
        f'#!/bin/sh\nexec "{sys.executable}" "{FAKE_CLI}" "$@"\n',
        encoding="utf-8",
    )
    wrapper.chmod(0o755)
    return wrapper


def test_doc_markdown_chunks_keep_heading_chain_and_external_url():
    url = "https://x.feishu.cn/docx/docA"
    body1 = "章节一正文。" * 20
    body2 = "章节二正文。" * 20
    content = (
        "# 飞书文档\n\n"
        f"## 章节一\n{body1}\n\n"
        f"## 章节二\n{body2}\n"
    )
    doc = RawDocument(
        source_type="feishu",
        source_id="docs/docA.md",
        title="飞书文档",
        content=content,
        metadata={"external_url": url},
    )
    note = parse_note(doc)
    assert [s.heading_path for s in note.sections] == [
        "飞书文档 > 飞书文档 > 章节一",
        "飞书文档 > 飞书文档 > 章节二",
    ]

    chunks = _pipeline().chunk(doc)
    assert len(chunks) == 2
    assert chunks[0].source_id == "docs/docA.md"
    assert "飞书文档" in chunks[0].heading_path
    assert "章节一" in chunks[0].heading_path
    assert "章节二" in chunks[1].heading_path
    assert body1 in chunks[0].content
    assert body2 in chunks[1].content
    assert all(c.external_url == url for c in chunks)
    assert chunks[0].content_hash == doc.content_hash


def test_record_markdown_chunks_keep_fields_and_external_url():
    url = "https://x.feishu.cn/base/base1?table=tblA"
    record = {
        "record_id": "rec1",
        "标题": "任务一",
        "负责人": "张三",
        "状态": "进行中",
    }
    title, rendered = render_record(record, "任务表")
    assert title == "任务表 · 任务一"
    doc = RawDocument(
        source_type="feishu",
        source_id="bitables/base1/tblA/rec1.md",
        title=title,
        content=rendered,
        metadata={"record_id": "rec1", "external_url": url},
    )
    chunks = _pipeline().chunk(doc)
    assert len(chunks) == 1
    chunk = chunks[0]
    assert chunk.source_id == "bitables/base1/tblA/rec1.md"
    assert "- **标题**：任务一" in chunk.content
    assert "- **负责人**：张三" in chunk.content
    assert "- 数据表：任务表" in chunk.content
    assert chunk.external_url == url
    assert chunk.title == title


def test_record_markdown_long_field_splits_into_multiple_chunks():
    url = "https://x.feishu.cn/base/base1"
    long_text = "长" * 600
    title, rendered = render_record(
        {"record_id": "rec2", "标题": "长记录", "说明": long_text}, "知识表")
    doc = RawDocument(
        source_type="feishu",
        source_id="bitables/base1/tblA/rec2.md",
        title=title,
        content=rendered,
        metadata={"record_id": "rec2", "external_url": url},
    )
    chunks = _pipeline().chunk(doc)
    assert len(chunks) >= 2
    assert all(c.source_id == "bitables/base1/tblA/rec2.md" for c in chunks)
    assert all(c.external_url == url for c in chunks)
    joined = "".join(c.content for c in chunks)
    assert long_text in joined


def test_feishu_connector_to_chunks_end_to_end(tmp_path, monkeypatch):
    doc_url = "https://x.feishu.cn/docx/docA"
    base_url = "https://x.feishu.cn/base/base1?table=tblA&view=vew1"
    doc_body = "第一段正文。" * 20
    scenario = {
        "docs": {
            doc_url: {
                "document_id": "docA_id",
                "revision_id": "rev1",
                "title": "飞书文档",
                "content": f"# 飞书文档\n\n## 章节一\n{doc_body}\n",
            },
        },
        "tables": {
            "base1": [{"id": "tblA", "name": "任务表"}],
        },
        "records": {
            "base1/tblA": {"records": [
                {"record_id": "rec1", "标题": "任务一", "负责人": "张三"},
            ]},
        },
    }
    scenario_path = tmp_path / "scenario.json"
    scenario_path.write_text(json.dumps(scenario, ensure_ascii=False),
                             encoding="utf-8")
    monkeypatch.setenv("FAKE_LARK_SCENARIO", str(scenario_path))
    wrapper = _write_wrapper(tmp_path)

    cfg = SourceConfig(
        name="feishu",
        type="feishu",
        docs=[doc_url],
        bitables=[base_url],
        cli_bin=str(wrapper),
    )
    connector = FeishuConnector(cfg)
    change_set = connector.fetch_changes({})
    assert change_set.failed == []
    docs = change_set.added

    pipeline = _pipeline()
    chunks = [chunk for doc in docs for chunk in pipeline.chunk(doc)]
    by_id: dict[str, list] = {}
    for chunk in chunks:
        by_id.setdefault(chunk.source_id, []).append(chunk)

    assert "docs/docA.md" in by_id
    doc_chunks = by_id["docs/docA.md"]
    assert len(doc_chunks) == 1
    assert "章节一" in doc_chunks[0].heading_path
    assert doc_body in doc_chunks[0].content
    assert doc_chunks[0].external_url == doc_url

    assert "bitables/base1/tblA/rec1.md" in by_id
    rec_chunks = by_id["bitables/base1/tblA/rec1.md"]
    assert len(rec_chunks) == 1
    assert "- **负责人**：张三" in rec_chunks[0].content
    assert rec_chunks[0].external_url == base_url
    assert rec_chunks[0].title == "任务表 · 任务一"
