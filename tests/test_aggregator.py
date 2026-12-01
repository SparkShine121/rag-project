from ragdb.retrieve.aggregator import aggregate
from ragdb.store.vector_store import Hit


def _hit(sid: str, idx: int, content: str, tags=None, dense=0.5) -> Hit:
    return Hit(
        source_id=sid, title=sid.removesuffix(".md"), chunk_index=idx,
        heading_path=f"{sid} > H", content=content, tags=tags or [],
        score_dense=dense,
    )


class FakeStore:
    def __init__(self, notes: dict[str, list[str]]):
        self.notes = notes

    def fetch_by_source(self, sid: str) -> list[Hit]:
        return [_hit(sid, i, c) for i, c in enumerate(self.notes.get(sid, []))]


class CountingStore(FakeStore):
    def __init__(self, notes: dict[str, list[str]]):
        super().__init__(notes)
        self.fetch_calls = 0

    def fetch_by_source(self, sid: str) -> list[Hit]:
        self.fetch_calls += 1
        return super().fetch_by_source(sid)


def _len(t: str) -> int:
    return len(t)


def test_dedupe_and_order():
    ranked = [(_hit("a.md", 0, "甲"), 0.9), (_hit("a.md", 1, "乙"), 0.8),
              (_hit("b.md", 0, "丙"), 0.7)]
    results = aggregate(ranked, store=FakeStore({"a.md": ["甲", "乙"], "b.md": ["丙"]}),
                        token_counter=_len)
    assert [r.source_id for r in results] == ["a.md", "b.md"]
    assert results[0].score_rerank == 0.9 and results[0].whole_note is True


def test_short_note_returns_whole():
    ranked = [(_hit("a.md", 0, "甲"), 0.9)]
    results = aggregate(ranked, store=FakeStore({"a.md": ["第一段", "第二段"]}),
                        token_counter=_len, short_note_tokens=600)
    assert results[0].whole_note is True
    assert results[0].snippets == ["第一段\n\n第二段"]


def test_neighbor_expansion_for_long_note():
    chunks = ["字" * 700, "核心命中内容", "字" * 700]  # 全笔记 >600 → 不整篇
    ranked = [(_hit("a.md", 1, chunks[1]), 0.9)]
    results = aggregate(ranked, store=FakeStore({"a.md": chunks}),
                        token_counter=_len)
    assert results[0].whole_note is False
    assert "核心命中内容" in results[0].snippets[0]
    assert results[0].snippets[0].count("字" * 700) == 2  # 相邻两块被扩展进来


def test_budget_trims_low_score_groups():
    ranked = [(_hit("a.md", 0, "甲" * 20), 0.9), (_hit("b.md", 0, "乙" * 20), 0.8)]
    results = aggregate(ranked, store=FakeStore({"a.md": ["甲" * 20], "b.md": ["乙" * 20]}),
                        token_counter=_len, budget=15)
    assert len(results) == 1  # b 组剩余预算为 0 被裁掉
    assert len(results[0].snippets[0]) <= 15  # a 组自身被截断


def test_chunk_mode_drops_tiny_truncated_snippet():
    """预算截断后的残句（<200 字符）不占返回位。"""
    ranked = [(_hit("a.md", 0, "甲" * 500), 0.9)]
    results = aggregate(ranked, store=FakeStore({"a.md": ["甲" * 500]}),
                        token_counter=_len, group_by="chunk", budget=100)
    assert results == []


def test_chunk_mode_keeps_natural_short_snippet():
    """未被预算截断的自然短块保留，不套用残句门槛。"""
    ranked = [(_hit("a.md", 0, "短" * 50), 0.9)]
    results = aggregate(ranked, store=FakeStore({"a.md": ["短" * 50]}),
                        token_counter=_len, group_by="chunk", budget=1000)
    assert len(results) == 1
    assert results[0].snippets == ["短" * 50]


def test_empty_ranked():
    assert aggregate([], store=FakeStore({}), token_counter=_len) == []


def test_chunk_mode_one_result_per_chunk():
    ranked = [(_hit("a.md", 0, "甲"), 0.9), (_hit("a.md", 1, "乙"), 0.8)]
    results = aggregate(ranked, store=FakeStore({"a.md": ["甲", "乙"]}),
                        token_counter=_len, group_by="chunk")
    assert [r.source_id for r in results] == ["a.md", "a.md"]
    assert all(r.whole_note is False for r in results)
    assert results[0].snippets == ["甲\n\n乙"]  # ±1 窗口


def test_chunk_mode_dedupes_identical_chunk():
    ranked = [(_hit("a.md", 0, "甲"), 0.9), (_hit("a.md", 0, "甲"), 0.8)]
    results = aggregate(ranked, store=FakeStore({"a.md": ["甲"]}),
                        token_counter=_len, group_by="chunk")
    assert len(results) == 1


def test_chunk_mode_applies_snippet_cap():
    ranked = [(_hit("a.md", 0, "甲" * 20), 0.9)]
    results = aggregate(ranked, store=FakeStore({"a.md": ["甲" * 20]}),
                        token_counter=_len, group_by="chunk",
                        snippet_token_cap=10)
    assert results[0].snippets == ["甲" * 10]


def test_chunk_mode_fetches_each_source_once():
    """同一篇的多条 chunk 结果只拉取一次全篇块（避免重复取数）。"""
    ranked = [(_hit("a.md", 0, "甲"), 0.9), (_hit("a.md", 3, "乙"), 0.8)]
    store = CountingStore({"a.md": ["甲", "乙", "丙", "丁"]})
    results = aggregate(ranked, store=store, token_counter=_len, group_by="chunk")
    assert len(results) == 2
    assert store.fetch_calls == 1
