"""FeishuConnector 测试：引用解析、记录渲染、文档/多维表格同步与失败保留语义。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from ragdb.config import IngestConfig, SourceConfig
from ragdb.ingest import feishu
from ragdb.ingest.feishu import (
    FeishuConnector,
    parse_bitable_ref,
    parse_doc_ref,
    render_record,
)
from ragdb.ingest.lark_cli import LarkCliRunner, RecordPage
from ragdb.ingest.schema import content_hash

FAKE_CLI = Path(__file__).parent / "fake_lark_cli.py"


def _write_wrapper(tmp_path: Path, name: str = "lark-cli") -> Path:
    wrapper = tmp_path / name
    wrapper.write_text(
        f'#!/bin/sh\nexec "{sys.executable}" "{FAKE_CLI}" "$@"\n',
        encoding="utf-8",
    )
    wrapper.chmod(0o755)
    return wrapper


def _write_scenario(path: Path, scenario: dict) -> None:
    path.write_text(json.dumps(scenario, ensure_ascii=False), encoding="utf-8")


def _setup_fake(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                scenario: dict) -> tuple[Path, Path, Path]:
    wrapper = _write_wrapper(tmp_path)
    scenario_path = tmp_path / "scenario.json"
    _write_scenario(scenario_path, scenario)
    log_path = tmp_path / "calls.jsonl"
    monkeypatch.setenv("FAKE_LARK_SCENARIO", str(scenario_path))
    monkeypatch.setenv("FAKE_LARK_LOG", str(log_path))
    return wrapper, log_path, scenario_path


def _calls(log_path: Path) -> list[list[str]]:
    if not log_path.exists():
        return []
    return [json.loads(line) for line in
            log_path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _connector(wrapper: Path, docs: list[str] | None = None,
               bitables: list[str] | None = None,
               ingest_cfg: IngestConfig | None = None,
               runner: LarkCliRunner | None = None) -> FeishuConnector:
    cfg = SourceConfig(name="fs", type="feishu", docs=docs, bitables=bitables,
                       cli_bin=str(wrapper))
    return FeishuConnector(cfg, ingest_cfg=ingest_cfg, runner=runner)


def _stamp(doc) -> tuple[float, int, str]:
    return (0.0, len(doc.content.encode("utf-8")), doc.content_hash)


# ---------- 引用解析 ----------

def test_parse_doc_ref_variants():
    url = "https://x.feishu.cn/docx/abc_D-1"
    ref = parse_doc_ref(url)
    assert ref.token == "abc_D-1"
    assert ref.source_ref == url
    assert ref.url == url

    wiki = "https://x.feishu.cn/wiki/wikTok123"
    ref2 = parse_doc_ref(wiki)
    assert ref2.token == "wikTok123"
    assert ref2.source_ref == wiki and ref2.url == wiki

    docs_url = "https://x.feishu.cn/docs/docTok456"
    assert parse_doc_ref(docs_url).token == "docTok456"

    fallback = "https://x.feishu.cn/other/fallbackTok"
    ref3 = parse_doc_ref(fallback)
    assert ref3.token == "fallbackTok"
    assert ref3.url == fallback

    bare = parse_doc_ref("  tok123  ")
    assert bare.token == "tok123"
    assert bare.source_ref == "tok123"
    assert bare.url is None

    for bad in ("", "   ", "bad token!", "https://x.feishu.cn/docx/",
                "https://x.feishu.cn/docx/bad%20token"):
        with pytest.raises(ValueError):
            parse_doc_ref(bad)


def test_parse_bitable_ref_variants():
    url = "https://x.feishu.cn/base/bascn1?table=tbl1&view=vew1"
    ref = parse_bitable_ref(url)
    assert ref.base_token == "bascn1"
    assert ref.table_id == "tbl1"
    assert ref.view_id == "vew1"
    assert ref.url == url

    bare = parse_bitable_ref("bascn2")
    assert bare.base_token == "bascn2"
    assert bare.table_id is None and bare.view_id is None
    assert bare.url is None

    plain = parse_bitable_ref("https://x.feishu.cn/base/bascn3")
    assert plain.base_token == "bascn3"
    assert plain.table_id is None and plain.view_id is None
    assert plain.url == "https://x.feishu.cn/base/bascn3"

    for bad in ("", "   ", "https://x.feishu.cn/docx/abc",
                "https://x.feishu.cn/base/",
                "https://x.feishu.cn/base/bascn1?table=bad%20id",
                "https://x.feishu.cn/base/bascn1?view=bad/id"):
        with pytest.raises(ValueError):
            parse_bitable_ref(bad)


# ---------- 记录渲染 ----------

def test_render_record_nested_values():
    record = {
        "record_id": "rec1",
        "标题": "第一条\n记录",
        "人员": [{"name": "张三"}, {"name": "李四"}],
        "多选": ["A", "B"],
        "完成": True,
        "未完成": False,
        "空值": None,
        "空串": "",
        "空列表": [],
        "空对象": {},
        "位置": {"full_address": "上海市浦东新区", "name": "上海"},
        "数字": 42,
    }
    title, content = render_record(record, "任务表")
    assert title == "任务表 · 第一条 记录"
    assert content.startswith("# 任务表 · 第一条 记录\n")
    assert "- 数据表：任务表" in content
    assert "- 记录 ID：rec1" in content
    assert "## 字段" in content
    assert "- **人员**：张三、李四" in content
    assert "- **多选**：A、B" in content
    assert "- **完成**：是" in content
    assert "- **未完成**：否" in content
    assert "- **位置**：上海市浦东新区" in content
    assert "- **数字**：42" in content
    for empty_key in ("空值", "空串", "空列表", "空对象", "record_id"):
        assert f"**{empty_key}**" not in content

    title2, content2 = render_record({"record_id": "rec9", "备注": None}, "空表")
    assert title2 == "空表 · rec9"
    assert "- **备注**" not in content2

    long_title, _ = render_record(
        {"record_id": "r", "字段": "字" * 300}, "表")
    assert len(long_title) == 120

    for bad in ({}, {"字段": "x"}, {"record_id": "   "}):
        with pytest.raises(ValueError):
            render_record(bad, "表")


# ---------- 文档拉取 ----------

def test_docs_fetch_all_metadata(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    url = "https://x.feishu.cn/docx/docA"
    wrapper, log_path, _ = _setup_fake(tmp_path, monkeypatch, {
        "docs": {
            url: {
                "document_id": "docA_id",
                "revision_id": "rev1",
                "content": "# 飞书标题\n正文内容",
            },
            "tokB": {
                "document_id": "docB_id",
                "revision_id": "rev2",
                "title": "自带标题",
                "content": "# 另一个H1\n内容B",
            },
        },
    })
    conn = _connector(wrapper, docs=[url, "tokB"])
    docs = conn.fetch_all()
    assert [d.source_id for d in docs] == ["docs/docA.md", "docs/tokB.md"]

    first, second = docs
    assert first.title == "飞书标题"
    assert first.content == "# 飞书标题\n正文内容"
    assert first.source_type == "feishu"
    assert first.metadata == {
        "document_id": "docA_id",
        "revision_id": "rev1",
        "external_url": url,
    }
    assert first.content_hash == content_hash("# 飞书标题\n正文内容")

    assert second.title == "自带标题"
    assert second.metadata == {
        "document_id": "docB_id",
        "revision_id": "rev2",
    }
    assert "external_url" not in second.metadata

    calls = _calls(log_path)
    assert any("--doc-format" in c and "markdown" in c for c in calls)


def test_docs_fetch_changes_add_modify_unchanged_delete(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    wrapper, _, scenario_path = _setup_fake(tmp_path, monkeypatch, {
        "docs": {"tokA": {
            "document_id": "tokA", "revision_id": "r1",
            "content": "# A\n第一版",
        }},
    })
    conn = _connector(wrapper, docs=["tokA"])

    cs = conn.fetch_changes({})
    assert len(cs.added) == 1
    doc = cs.added[0]
    assert doc.source_id == "docs/tokA.md"
    assert cs.modified == [] and cs.deleted == []

    known = {doc.source_id: _stamp(doc)}
    cs_unchanged = conn.fetch_changes(known)
    assert cs_unchanged.unchanged == 1
    assert cs_unchanged.added == [] and cs_unchanged.modified == []

    _write_scenario(scenario_path, {
        "docs": {"tokA": {
            "document_id": "tokA", "revision_id": "r2",
            "content": "# A\n第二版",
        }},
    })
    cs_modified = conn.fetch_changes(known)
    assert len(cs_modified.modified) == 1
    mod = cs_modified.modified[0]
    assert mod.source_id == "docs/tokA.md"
    assert mod.content == "# A\n第二版"
    assert mod.content_hash != doc.content_hash
    assert cs_modified.unchanged == 0

    _write_scenario(scenario_path, {
        "docs": {"tokNew": {
            "document_id": "tokNew", "revision_id": "r1",
            "content": "# 新文档\n内容",
        }},
    })
    conn2 = _connector(wrapper, docs=["tokNew"])
    cs_delete = conn2.fetch_changes(known)
    assert cs_delete.deleted == ["docs/tokA.md"]
    assert [d.source_id for d in cs_delete.added] == ["docs/tokNew.md"]


def test_docs_failure_preserves_known(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    wrapper, _, _ = _setup_fake(tmp_path, monkeypatch, {
        "docs": {"tokA": {"error": {"message": "permission denied"}}},
    })
    conn = _connector(wrapper, docs=["tokA"])
    known = {"docs/tokA.md": (0.0, 10, "h_old")}
    cs = conn.fetch_changes(known)
    assert cs.failed
    assert any(sid == "docs/tokA.md" and "permission denied" in reason
               for sid, reason in cs.failed)
    assert cs.unchanged == 1
    assert cs.deleted == []
    assert cs.added == [] and cs.modified == []


# ---------- 多维表格 ----------

def test_bitable_fetch_all_and_pagination(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    wrapper, log_path, _ = _setup_fake(tmp_path, monkeypatch, {
        "tables": {
            "base1": [
                {"id": "tblA", "name": "表A"},
                {"table_id": "tblB", "table_name": "表B"},
            ],
        },
        "records": {
            "base1/tblA": {"records": [
                {"record_id": "r1", "标题": "一"},
                {"record_id": "r2", "标题": "二"},
                {"record_id": "r3", "标题": "三"},
            ]},
            "base1/tblB": {"records": [
                {"record_id": "r4", "名称": "四"},
            ]},
        },
    })
    monkeypatch.setattr(feishu, "_PAGE_SIZE", 2)
    conn = _connector(wrapper, bitables=["base1"])
    docs = conn.fetch_all()
    assert len(docs) == 4
    assert [d.source_id for d in docs] == [
        "bitables/base1/tblA/r1.md",
        "bitables/base1/tblA/r2.md",
        "bitables/base1/tblA/r3.md",
        "bitables/base1/tblB/r4.md",
    ]
    assert [d.title for d in docs[:3]] == ["表A · 一", "表A · 二", "表A · 三"]
    assert docs[0].metadata == {
        "base_token": "base1",
        "table_id": "tblA",
        "record_id": "r1",
        "table_name": "表A",
    }
    assert "- **标题**：一" in docs[0].content
    assert "- 数据表：表A" in docs[0].content
    assert "- 记录 ID：r1" in docs[0].content
    assert docs[3].title == "表B · 四"
    assert docs[3].metadata["table_name"] == "表B"

    record_calls = [c for c in _calls(log_path) if "+record-list" in c]
    tbl_a_calls = [c for c in record_calls if "tblA" in c]
    assert len(tbl_a_calls) == 2
    offsets = [c[c.index("--offset") + 1] for c in tbl_a_calls]
    assert offsets == ["0", "2"]
    limits = [c[c.index("--limit") + 1] for c in tbl_a_calls]
    assert limits == ["2", "2"]


def test_bitable_table_query_and_view_forwarded(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    url = "https://x.feishu.cn/base/base1?table=tblB&view=vew1"
    wrapper, log_path, _ = _setup_fake(tmp_path, monkeypatch, {
        "tables": {
            "base1": [
                {"id": "tblA", "name": "表A"},
                {"id": "tblB", "name": "表B"},
            ],
        },
        "records": {
            "base1/tblB": {"records": [{"record_id": "b1", "标题": "B"}]},
        },
    })
    conn = _connector(wrapper, bitables=[url])
    docs = conn.fetch_all()
    assert [d.source_id for d in docs] == ["bitables/base1/tblB/b1.md"]
    assert docs[0].metadata["external_url"] == url

    calls = _calls(log_path)
    record_calls = [c for c in calls if "+record-list" in c]
    assert len(record_calls) == 1
    assert "tblB" in record_calls[0]
    assert "--view-id" in record_calls[0]
    assert record_calls[0][record_calls[0].index("--view-id") + 1] == "vew1"
    assert not any("tblA" in c for c in calls)

    missing_url = "https://x.feishu.cn/base/base1?table=tblMissing"
    conn_missing = _connector(wrapper, bitables=[missing_url])
    known = {"bitables/base1/tblMissing/r1.md": (0.0, 5, "h")}
    cs = conn_missing.fetch_changes(known)
    assert any(sid == "bitables/base1/tblMissing/"
               and "未找到数据表" in reason for sid, reason in cs.failed)
    assert cs.unchanged == 1
    assert cs.deleted == []
    assert cs.added == [] and cs.modified == []


def test_bitable_table_failure_preserves_known_and_other_resources_sync(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    wrapper, _, scenario_path = _setup_fake(tmp_path, monkeypatch, {
        "docs": {"tokDoc": {
            "document_id": "tokDoc", "revision_id": "r1",
            "content": "# 文档\n旧内容",
        }},
        "tables": {"base1": [
            {"id": "tblA", "name": "表A"},
            {"id": "tblB", "name": "表B"},
        ]},
        "records": {
            "base1/tblA": {"records": [{"record_id": "a1", "标题": "A旧"}]},
            "base1/tblB": {"error": {"message": "table permission denied"}},
        },
    })
    conn = _connector(wrapper, docs=["tokDoc"], bitables=["base1"])
    initial = conn.fetch_changes({})
    by_id = {d.source_id: d for d in initial.added}
    old_doc = by_id["docs/tokDoc.md"]
    a1_doc = by_id["bitables/base1/tblA/a1.md"]

    _write_scenario(scenario_path, {
        "docs": {"tokDoc": {
            "document_id": "tokDoc", "revision_id": "r2",
            "content": "# 文档\n新内容",
        }},
        "tables": {"base1": [
            {"id": "tblA", "name": "表A"},
            {"id": "tblB", "name": "表B"},
        ]},
        "records": {
            "base1/tblA": {"records": [{"record_id": "a1", "标题": "A旧"}]},
            "base1/tblB": {"error": {"message": "table permission denied"}},
        },
    })
    known = {
        old_doc.source_id: _stamp(old_doc),
        a1_doc.source_id: _stamp(a1_doc),
        "bitables/base1/tblB/b1.md": (0.0, 1, "h_b"),
    }
    cs = conn.fetch_changes(known)
    assert [d.source_id for d in cs.modified] == ["docs/tokDoc.md"]
    assert cs.modified[0].content == "# 文档\n新内容"
    assert cs.unchanged == 2
    assert cs.deleted == []
    assert cs.added == []
    assert any(sid == "bitables/base1/tblB/"
               and "table permission denied" in reason
               for sid, reason in cs.failed)


def test_base_table_list_failure_preserves_base_known(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    wrapper, _, _ = _setup_fake(tmp_path, monkeypatch, {
        "tables": {"base1": {"error": "base forbidden"}},
    })
    conn = _connector(wrapper, bitables=["base1"])
    known = {"bitables/base1/tblA/r1.md": (0.0, 3, "h")}
    cs = conn.fetch_changes(known)
    assert cs.unchanged == 1
    assert cs.deleted == []
    assert cs.added == [] and cs.modified == []
    assert any(sid == "bitables/base1/" and "base forbidden" in reason
               for sid, reason in cs.failed)


def test_max_files_cap_preserves_known(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    wrapper, _, _ = _setup_fake(tmp_path, monkeypatch, {
        "docs": {"tokDoc": {
            "document_id": "tokDoc", "revision_id": "r1",
            "content": "# 文档\n内容",
        }},
        "tables": {"base1": [{"id": "tblA", "name": "表A"}]},
        "records": {
            "base1/tblA": {"records": [
                {"record_id": "r1", "标题": "一"},
                {"record_id": "r2", "标题": "二"},
            ]},
        },
    })
    conn = _connector(wrapper, docs=["tokDoc"], bitables=["base1"],
                      ingest_cfg=IngestConfig(max_files_per_source=2))
    known = {"bitables/base1/tblA/old.md": (0.0, 4, "h_old")}
    cs = conn.fetch_changes(known)
    assert [d.source_id for d in cs.added] == ["docs/tokDoc.md"]
    assert cs.deleted == []
    assert cs.unchanged == 1
    assert any(sid == "bitables/base1/tblA/" and "文件数上限" in reason
               for sid, reason in cs.failed)


@pytest.mark.parametrize("extra", [
    {"total": 2},
    {"has_more": True},
])
def test_table_list_truncated_fails_closed_fetches_changes(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, extra: dict):
    tables_entry = {"tables": [{"id": "tblA", "name": "表A"}], **extra}
    wrapper, _, _ = _setup_fake(tmp_path, monkeypatch, {
        "tables": {"base1": tables_entry},
        "records": {
            "base1/tblA": {"records": [{"record_id": "r1", "标题": "一"}]},
        },
    })
    conn = _connector(wrapper, bitables=["base1"])
    known = {"bitables/base1/tblA/r1.md": (0.0, 3, "h")}
    cs = conn.fetch_changes(known)
    assert cs.unchanged == 1
    assert cs.deleted == []
    assert cs.added == [] and cs.modified == []
    assert any(sid == "bitables/base1/" and "未完整获取" in reason
               for sid, reason in cs.failed)


def test_table_list_total_zero_or_missing_is_allowed(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    wrapper, _, _ = _setup_fake(tmp_path, monkeypatch, {
        "tables": {"base1": {"tables": [{"id": "tblA", "name": "表A"}],
                             "total": 0}},
        "records": {
            "base1/tblA": {"records": [{"record_id": "r1", "标题": "一"}]},
        },
    })
    conn = _connector(wrapper, bitables=["base1"])
    docs = conn.fetch_all()
    assert [d.source_id for d in docs] == ["bitables/base1/tblA/r1.md"]

    class _NoTotalRunner:
        def run_json(self, args: list[str]) -> dict:
            return {"tables": [{"id": "tblA", "name": "表A"}]}

        def record_page(self, base_token: str, table_id: str,
                        view_id: str | None = None, offset: int = 0,
                        limit: int = 2000) -> RecordPage:
            return RecordPage(records=[{"record_id": "r1"}],
                              has_more=False, next_offset=None)

    conn2 = _connector(Path("/nonexistent/lark-cli"), bitables=["base1"],
                       runner=_NoTotalRunner())
    assert [d.source_id for d in conn2.fetch_all()] == [
        "bitables/base1/tblA/r1.md"]


def test_record_missing_record_id_fails_table(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    wrapper, _, _ = _setup_fake(tmp_path, monkeypatch, {
        "tables": {"base1": [{"id": "tblA", "name": "表A"}]},
        "records": {
            "base1/tblA": {"records": [{"标题": "无ID"}]},
        },
    })
    conn = _connector(wrapper, bitables=["base1"])
    known = {"bitables/base1/tblA/r0.md": (0.0, 3, "h")}
    cs = conn.fetch_changes(known)
    assert any(sid == "bitables/base1/tblA/" for sid, _ in cs.failed)
    assert cs.unchanged == 1
    assert cs.deleted == []
    assert cs.added == [] and cs.modified == []

    with pytest.raises(ValueError):
        conn.fetch_all()


class _BadPaginationRunner:
    def run_json(self, args: list[str]) -> dict:
        return {"tables": [{"id": "tblA", "name": "表A"}]}

    def record_page(self, base_token: str, table_id: str,
                    view_id: str | None = None, offset: int = 0,
                    limit: int = 2000) -> RecordPage:
        return RecordPage(records=[], has_more=True, next_offset=None)


def test_invalid_pagination_next_offset_fails_table():
    conn = _connector(Path("/nonexistent/lark-cli"), bitables=["base1"],
                      runner=_BadPaginationRunner())
    known = {"bitables/base1/tblA/r1.md": (0.0, 1, "h")}
    cs = conn.fetch_changes(known)
    assert any(sid == "bitables/base1/tblA/" and "分页" in reason
               for sid, reason in cs.failed)
    assert cs.unchanged == 1
    assert cs.deleted == []
    assert cs.added == []


def test_fetch_all_docs_plus_bitables_order_and_source_type(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    wrapper, _, _ = _setup_fake(tmp_path, monkeypatch, {
        "docs": {"tokDoc": {
            "document_id": "tokDoc", "revision_id": "r1",
            "content": "# 文档\n正文",
        }},
        "tables": {"base1": [{"id": "tblA", "name": "表A"}]},
        "records": {
            "base1/tblA": {"records": [
                {"record_id": "r1", "标题": "一", "空值": None},
            ]},
        },
    })
    conn = _connector(wrapper, docs=["tokDoc"], bitables=["base1"])
    docs = conn.fetch_all()
    assert [d.source_id for d in docs] == [
        "docs/tokDoc.md",
        "bitables/base1/tblA/r1.md",
    ]
    assert all(d.source_type == "feishu" for d in docs)
    assert "- **空值**" not in docs[1].content


def test_moved_detection_with_one_doc_replacement(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    content = "# 同内容\nbody"
    wrapper, _, _ = _setup_fake(tmp_path, monkeypatch, {
        "docs": {"newTok": {
            "document_id": "newTok", "revision_id": "r1",
            "content": content,
        }},
    })
    conn = _connector(wrapper, docs=["newTok"])
    known = {"docs/oldTok.md": (0.0, len(content.encode("utf-8")),
                                content_hash(content))}
    cs = conn.fetch_changes(known)
    assert len(cs.moved) == 1
    old_sid, doc = cs.moved[0]
    assert old_sid == "docs/oldTok.md"
    assert doc.source_id == "docs/newTok.md"
    assert cs.deleted == []
    assert cs.added == []
