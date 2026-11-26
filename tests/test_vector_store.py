from pathlib import Path

import numpy as np
import pytest

from ragdb.ingest.schema import Chunk
from ragdb.store.vector_store import VectorStore

DIM = 8


def _chunk(source_id: str, idx: int, content: str = "内容", tags=None) -> Chunk:
    return Chunk(
        source_id=source_id, title=source_id.removesuffix(".md"), chunk_index=idx,
        heading_path=f"{source_id} > H", content=content, token_count=len(content),
        tags=tags or [],
    )


def _unit(dim: int, hot: int) -> np.ndarray:
    v = np.zeros(dim, dtype="float32")
    v[hot] = 1.0
    return v


@pytest.fixture()
def store(tmp_path: Path) -> VectorStore:
    return VectorStore(tmp_path / "lancedb", dim=DIM)


def test_upsert_count_and_overwrite(store: VectorStore):
    a0, a1 = _chunk("a.md", 0), _chunk("a.md", 1)
    b0 = _chunk("b.md", 0)
    store.upsert([a0, a1], np.stack([_unit(DIM, 0), _unit(DIM, 1)]))
    store.upsert([b0], _unit(DIM, 2)[None, :])
    assert store.count() == 3
    # 覆盖 upsert：a.md 旧行全删再写
    store.upsert([a0], _unit(DIM, 3)[None, :])
    assert store.count() == 2
    hits = store.fetch_by_source("a.md")
    assert len(hits) == 1 and hits[0].vector[3] == pytest.approx(1.0)


def test_delete_by_source(store: VectorStore):
    store.upsert([_chunk("a.md", 0)], _unit(DIM, 0)[None, :])
    store.upsert([_chunk("b.md", 0)], _unit(DIM, 1)[None, :])
    store.delete_by_source("a.md")
    assert store.count() == 1
    store.delete_by_source("a.md")  # 幂等
    assert store.count() == 1


def test_fetch_by_source_sorted(store: VectorStore):
    chunks = [_chunk("a.md", 2), _chunk("a.md", 0), _chunk("a.md", 1)]
    vecs = np.stack([_unit(DIM, i) for i in (2, 0, 1)])
    store.upsert(chunks, vecs)
    hits = store.fetch_by_source("a.md")
    assert [h.chunk_index for h in hits] == [0, 1, 2]
    assert all(h.vector is not None for h in hits)


def test_search_nearest_with_score(store: VectorStore):
    store.upsert([_chunk("a.md", 0, "甲"), _chunk("b.md", 0, "乙")],
                 np.stack([_unit(DIM, 0), _unit(DIM, 1)]))
    hits = store.search(_unit(DIM, 1), k=1)
    assert len(hits) == 1
    assert hits[0].source_id == "b.md"
    assert 0 < hits[0].score_dense <= 1.0


def test_search_filters(store: VectorStore):
    store.upsert(
        [_chunk("目录/甲.md", 0, tags=["RAG"]), _chunk("目录/乙.md", 0, tags=["其它"]),
         _chunk("根.md", 0)],
        np.stack([_unit(DIM, 0)] * 3),
    )
    by_type = store.search(_unit(DIM, 0), k=10, source_type="obsidian")
    assert len(by_type) == 3
    by_folder = store.search(_unit(DIM, 0), k=10, folder="目录/")
    assert {h.source_id for h in by_folder} == {"目录/甲.md", "目录/乙.md"}
    none_type = store.search(_unit(DIM, 0), k=10, source_type="chat")
    assert none_type == []


def test_search_empty_store(store: VectorStore):
    assert store.search(_unit(DIM, 0), k=5) == []
    assert store.count() == 0


def test_list_notes_dedup_and_filters(store: VectorStore):
    store.upsert([_chunk("目录/甲.md", 0, tags=["RAG"]),
                  _chunk("目录/甲.md", 1, tags=["RAG"]),
                  _chunk("根.md", 0, tags=["其它"])],
                 np.stack([_unit(DIM, 0)] * 3))
    all_notes = store.list_notes()
    assert {n["source_id"] for n in all_notes} == {"目录/甲.md", "根.md"}
    assert [n["source_id"] for n in all_notes] == sorted(
        {"目录/甲.md", "根.md"}
    )  # 升序稳定（注意 Unicode 序：根 < 目）
    assert store.list_notes(folder="目录/")[0]["source_id"] == "目录/甲.md"
    assert store.list_notes(tag="其它")[0]["source_id"] == "根.md"
    assert store.list_notes(tag="不存在") == []


def test_ensure_fts_index_creates_both(tmp_path: Path):
    store = VectorStore(tmp_path / "db", dim=DIM)
    store.upsert([_chunk("a.md", 0, "混合检索实现")], _unit(DIM, 0)[None, :])
    assert store.fts_ready is None
    assert store.ensure_fts_index() is True
    by_name = {i.name: i for i in store._table.list_indices() if i.index_type == "FTS"}
    assert set(by_name) == {"content_idx", "title_idx"}
    assert store.fts_ready is True
    # 索引必须落在各自单列，分词参数与 FTS_TOKENIZER 一致
    assert by_name["content_idx"].columns == ["content"]
    assert by_name["title_idx"].columns == ["title"]
    for index in by_name.values():
        details = index.index_details
        assert details["base_tokenizer"] == "ngram"
        assert details["min_ngram_length"] == 2
        assert details["max_ngram_length"] == 3
        assert details["lower_case"] is True
        assert details["stem"] is False
        assert details["remove_stop_words"] is False


def test_ensure_fts_index_fills_only_missing(tmp_path: Path, monkeypatch):
    from lancedb.index import FTS

    store = VectorStore(tmp_path / "db", dim=DIM)
    store.upsert([_chunk("a.md", 0, "混合检索")], _unit(DIM, 0)[None, :])
    store._table.create_index(
        "content", config=FTS(**VectorStore.FTS_TOKENIZER), name="content_idx"
    )
    dropped: list[str] = []
    orig_drop = store._table.drop_index

    def spy_drop(name):
        dropped.append(name)
        return orig_drop(name)

    monkeypatch.setattr(store._table, "drop_index", spy_drop)
    created: list[str] = []
    orig_create = store._table.create_index

    def spy_create(*args, **kwargs):
        created.append(args[0])
        return orig_create(*args, **kwargs)

    monkeypatch.setattr(store._table, "create_index", spy_create)
    assert store.ensure_fts_index() is True
    assert dropped == []  # force=False 不删除已有索引（不整体重建）
    assert created == ["title"]  # 只补缺失的那一列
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


def test_ensure_fts_index_force_rebuilds(tmp_path: Path, monkeypatch):
    store = VectorStore(tmp_path / "db", dim=DIM)
    store.upsert([_chunk("a.md", 0, "混合检索")], _unit(DIM, 0)[None, :])
    assert store.ensure_fts_index() is True
    before = {i.name for i in store._table.list_indices() if i.index_type == "FTS"}
    assert before == {"content_idx", "title_idx"}
    dropped: list[str] = []
    orig_drop = store._table.drop_index

    def spy_drop(name):
        dropped.append(name)
        return orig_drop(name)

    monkeypatch.setattr(store._table, "drop_index", spy_drop)
    assert store.ensure_fts_index(force=False) is True
    assert dropped == []  # force=False 不删除任何索引
    assert store.ensure_fts_index(force=True) is True
    assert set(dropped) == {"content_idx", "title_idx"}
    assert len(dropped) == 2  # 只删两个受管索引，不含其它索引
    after = {i.name for i in store._table.list_indices() if i.index_type == "FTS"}
    assert before == after == {"content_idx", "title_idx"}


def _store_hybrid(tmp_path: Path) -> VectorStore:
    return VectorStore(tmp_path / "db", dim=DIM, recall_mode="hybrid")


def test_hybrid_lifts_keyword_match(tmp_path: Path):
    store = _store_hybrid(tmp_path)
    kw = Chunk("kw.md", "关键词", 0, "h", "混合检索的融合实现", 9, [])
    other = Chunk("other.md", "其他", 0, "h", "完全无关内容", 6, [])
    store.upsert([kw], _unit(DIM, 0)[None, :])
    store.upsert([other], _unit(DIM, 1)[None, :])
    assert store.ensure_fts_index() is True  # 写者路径预建索引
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
    assert store.ensure_fts_index() is True  # 写者路径预建索引
    hits = store.search(_unit(DIM, 1), k=2, query="混合检索")
    assert hits[0].source_id == "t.md"


def test_hybrid_respects_folder_prefilter(tmp_path: Path):
    store = _store_hybrid(tmp_path)
    inside = Chunk("目录/内.md", "内", 0, "h", "混合检索", 4, [])
    outside = Chunk("其它/外.md", "外", 0, "h", "混合检索", 4, [])
    store.upsert([inside], _unit(DIM, 0)[None, :])
    store.upsert([outside], _unit(DIM, 1)[None, :])
    assert store.ensure_fts_index() is True  # 写者路径预建索引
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


def test_hybrid_search_without_index_degrades_read_only(tmp_path: Path):
    """读路径只探测不建索引：索引不存在时不得产生任何 FTS 索引。"""
    store = _store_hybrid(tmp_path)
    store.upsert([_chunk("a.md", 0, "混合检索")], _unit(DIM, 0)[None, :])
    hits = store.search(_unit(DIM, 0), k=1, query="混合检索")
    assert store._fts_index_names() == set()  # 绝不创建索引
    assert store.fts_ready is False  # 只读探测结果：缺失
    assert [h.source_id for h in hits] == ["a.md"]  # 稠密结果仍返回


def test_hybrid_falls_back_when_index_fails(tmp_path: Path, monkeypatch):
    store = _store_hybrid(tmp_path)
    store.upsert([_chunk("a.md", 0, "混合检索")], _unit(DIM, 0)[None, :])

    def boom(*args, **kwargs):
        raise RuntimeError("index boom")

    monkeypatch.setattr(store._table, "create_index", boom)
    assert store.ensure_fts_index() is False  # 写者建索引失败
    hits = store.search(_unit(DIM, 0), k=1, query="混合检索")
    assert [h.source_id for h in hits] == ["a.md"]  # 稠密结果仍返回
    assert store.fts_ready is False


def test_hybrid_query_failure_degrades_and_warns_once(
    tmp_path: Path, monkeypatch, caplog
):
    """执行期异常（索引损坏等）只告警一次并本次回退稠密，不抛异常。"""
    import logging

    caplog.set_level(logging.WARNING, logger="ragdb.store")
    store = _store_hybrid(tmp_path)
    store.upsert([_chunk("a.md", 0, "混合检索")], _unit(DIM, 0)[None, :])
    assert store.ensure_fts_index() is True

    orig_search = store._table.search

    def flaky(*args, **kwargs):
        if kwargs.get("query_type") == "hybrid":
            raise RuntimeError("index corrupt")
        return orig_search(*args, **kwargs)

    monkeypatch.setattr(store._table, "search", flaky)
    hits = store.search(_unit(DIM, 0), k=1, query="混合检索")
    assert [h.source_id for h in hits] == ["a.md"]  # 本次回退稠密
    assert store.fts_ready is False
    hits2 = store.search(_unit(DIM, 0), k=1, query="混合检索")
    assert [h.source_id for h in hits2] == ["a.md"]  # 后续持续稠密
    warnings = [r for r in caplog.records if "FTS 索引不可用" in r.message]
    assert len(warnings) == 1  # 只告警一次


def test_hybrid_reprobes_after_writer_builds_index(tmp_path: Path):
    """长驻读进程不粘滞：探测为 False 后，写者建好索引，下次检索自动切混合。"""
    store = _store_hybrid(tmp_path)
    kw = Chunk("kw.md", "关键词", 0, "h", "混合检索的融合实现", 9, [])
    other = Chunk("other.md", "其他", 0, "h", "完全无关内容", 6, [])
    store.upsert([kw], _unit(DIM, 0)[None, :])
    store.upsert([other], _unit(DIM, 1)[None, :])

    dense = store.search(_unit(DIM, 1), k=2, query="混合检索")
    assert store.fts_ready is False
    assert dense[0].source_id == "other.md"  # 无索引时纯稠密

    assert store.ensure_fts_index() is True  # 写者路径建好索引
    store._fts_ready = False  # 模拟长驻读进程尚未观察到写者的构建结果

    hybrid = store.search(_unit(DIM, 1), k=2, query="混合检索")
    assert store.fts_ready is True  # 重新探测，不粘滞
    assert hybrid[0].source_id == "kw.md"  # 关键词目标经混合召回排第一
