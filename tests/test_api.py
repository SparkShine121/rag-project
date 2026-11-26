"""API 层测试：TestClient + 假组件注入（零模型）。"""

from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from ragdb.api.app import create_app
from ragdb.config import Settings
from ragdb.core import Core
from ragdb.retrieve.schema import SearchResult
from ragdb.sync.engine import SyncReport


class FakeRetriever:
    def __init__(self):
        self.calls = []

    def search(self, query, *, top_k=None, folder=None):
        self.calls.append({"query": query, "top_k": top_k, "folder": folder})
        return [SearchResult(
            source_id="a.md", title="a", heading_path="a > H",
            snippets=["片段"], whole_note=True, score_rerank=0.9,
            score_dense=0.5, tags=["RAG"],
        )]


class FakeEngine:
    def __init__(self):
        self.calls = []

    def run(self, full: bool = False) -> SyncReport:
        self.calls.append(full)
        return SyncReport(added=1 if not full else 6)


@pytest.fixture()
def client(tmp_path: Path):
    (tmp_path / "vault").mkdir(exist_ok=True)
    settings = Settings.load(path=None).model_copy(
        update={"data_dir": tmp_path / "data", "vault_path": tmp_path / "vault",
                "interval_secs": 0}  # 测试不起后台同步循环
    )
    core = Core.from_settings(settings)
    retriever = FakeRetriever()
    engine = FakeEngine()
    core.__dict__["retriever"] = retriever  # 预置 cached_property
    core.__dict__["engine"] = engine
    app = create_app(core)
    return TestClient(app), core, retriever, engine


def test_search_endpoint(client):
    tc, _, retriever, _ = client
    resp = tc.post("/api/v1/search",
                   json={"query": "测试查询", "top_k": 3, "folder": "目录/"})
    assert resp.status_code == 200
    body = resp.json()
    assert body[0]["source_id"] == "a.md" and body[0]["whole_note"] is True
    assert retriever.calls[0] == {"query": "测试查询", "top_k": 3,
                                  "folder": "目录/"}


def test_search_rejects_removed_tags_field(client):
    tc, *_ = client
    resp = tc.post("/api/v1/search", json={"query": "测试", "tags": ["RAG"]})
    assert resp.status_code == 422
    assert resp.json()["error"]["code"] == "validation_error"
    assert "tags" in resp.text  # 错误需定位到被移除的 tags 字段


def test_core_search_signatures_have_no_tags():
    """签名契约：检索侧 tags 已移除，Retriever/VectorStore 两层都不得再声明。"""
    import inspect

    from ragdb.retrieve.retriever import Retriever
    from ragdb.store.vector_store import VectorStore

    for fn in (Retriever.search, VectorStore.search):
        assert "tags" not in inspect.signature(fn).parameters


def test_search_invalid_body(client):
    tc, *_ = client
    resp = tc.post("/api/v1/search", json={"folder": "x"})  # 缺 query
    assert resp.status_code == 422
    assert "error" in resp.json()


def test_notes_list_and_detail(client):
    tc, core, *_ = client
    import numpy as np

    from ragdb.ingest.schema import Chunk
    chunks = [Chunk("n1.md", "n1", 0, "n1 > H", "全文内容", 4, ["T1"])]
    core.store.upsert(chunks, np.zeros((1, 1024), dtype="float32"))
    listing = tc.get("/api/v1/notes").json()
    assert listing == [{"source_id": "n1.md", "title": "n1", "tags": ["T1"]}]
    detail = tc.get("/api/v1/notes/n1.md")
    assert detail.status_code == 200
    assert detail.json()["content"] == "全文内容"
    missing = tc.get("/api/v1/notes/nope.md")
    assert missing.status_code == 404
    assert missing.json()["error"]["code"] == "not_found"


def test_sync_endpoint(client):
    tc, _, _, engine = client
    resp = tc.post("/api/v1/sync", json={"full": False})
    assert resp.status_code == 200
    assert resp.json()["added"] == 1
    assert engine.calls == [False]
    resp = tc.post("/api/v1/sync", json={"full": True})
    assert resp.json()["added"] == 6 and engine.calls == [False, True]


def test_health_endpoint(client):
    tc, *_ = client
    resp = tc.get("/api/v1/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok" and body["db_ok"] is True
    assert body["note_count"] == 0 and body["models_loaded"] is False


def test_health_reports_recall_mode_from_settings(client):
    tc, core, *_ = client
    body = tc.get("/api/v1/health").json()
    assert body["recall_mode"] == core.settings.recall_mode


def test_health_is_read_only_and_reports_unknown_fts(client):
    """health 不得构建 Core.store（否则建空表/加载 embedder 包装器产生副作用）。"""
    tc, core, *_ = client
    assert "store" not in core.__dict__  # 前置：fixture 未预置 store
    resp = tc.get("/api/v1/health")
    assert resp.status_code == 200
    body = resp.json()
    assert "store" not in core.__dict__  # health 调用后仍未构建
    assert body["fts_index"] == "unknown"
    assert body["models_loaded"] is False


@pytest.mark.parametrize(("ready", "expected"), [
    (True, "ready"), (False, "missing"), (None, "unknown"),
])
def test_health_fts_index_reflects_built_store(client, ready, expected):
    tc, core, *_ = client
    core.__dict__["store"] = SimpleNamespace(fts_ready=ready)
    body = tc.get("/api/v1/health").json()
    assert body["fts_index"] == expected


def test_health_fts_index_survives_store_access_error(client):
    tc, core, *_ = client

    class BrokenStore:
        @property
        def fts_ready(self):
            raise RuntimeError("store 探测失败")

    core.__dict__["store"] = BrokenStore()
    resp = tc.get("/api/v1/health")
    assert resp.status_code == 200
    assert resp.json()["fts_index"] == "unknown"


def test_mcp_route_mounted(client):
    tc, *_ = client
    app = tc.app
    # "/" 兜底挂载承载 MCP（/api 路由优先命中）；真实握手见 test_final_fixes
    mounts = [r for r in app.routes if type(r).__name__ == "Mount"]
    assert any(m.path in ("", "/") for m in mounts)  # Starlette 把 "/" 规范化为 ""


def test_sync_loop_triggers_model_unload_check(tmp_path: Path):
    """v1.3：同步循环每轮调用 hub.maybe_unload（TTL 空闲卸载检查）。"""
    import time

    (tmp_path / "vault").mkdir(exist_ok=True)
    settings = Settings.load(path=None).model_copy(
        update={"data_dir": tmp_path / "data", "vault_path": tmp_path / "vault",
                "interval_secs": 1}
    )
    core = Core.from_settings(settings)

    class SpyHub:
        def __init__(self):
            self.calls = 0

        def idle_secs(self):
            return None  # v1.3.2 判定前置查询；None → 不退出，走 maybe_unload

        def maybe_unload(self):
            self.calls += 1

    spy = SpyHub()
    core.__dict__["hub"] = spy
    core.__dict__["engine"] = FakeEngine()

    with TestClient(create_app(core)):
        time.sleep(1.4)  # interval_secs=1 → 至少一轮
    assert spy.calls >= 1
