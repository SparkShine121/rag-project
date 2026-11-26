"""真实模型慢速测试：需 RAGDB_SLOW=1 且网络可达 hf-mirror。快速测试套件自动跳过。"""

import os

import pytest

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(
        os.environ.get("RAGDB_SLOW") != "1", reason="需要 RAGDB_SLOW=1"
    ),
]


def test_real_embedder_dim_and_semantics():
    from ragdb.models.hub import BGEM3Embedder

    emb = BGEM3Embedder()
    out = emb.embed(["机器学习是人工智能的一个分支", "深度学习属于机器学习", "今天中午吃了红烧肉"])
    assert out.shape == (3, 1024)
    sims = out @ out.T
    assert sims[0, 1] > sims[0, 2]  # 相关句相似度 > 无关句


def test_real_reranker_prefers_relevant():
    from ragdb.models.hub import BGEM3Reranker

    rr = BGEM3Reranker()
    scores = rr.rerank(
        "什么是检索增强生成",
        ["RAG 通过检索外部知识库增强大模型回答", "苹果是一种水果", "检索增强生成的原理与实现"],
    )
    assert scores[0] > scores[1] and scores[2] > scores[1]


def test_real_hybrid_recall_identifier(tmp_path):
    """hybrid 端到端链路：写者路径显式建索引，query 原文透传。

    只验证链路可跑通与目标块排第一，不声称 BM25 相对稠密的提升
    （本 fixture 稠密亦可命中；真实库对照见手工验收）。
    """
    from ragdb.ingest.schema import Chunk
    from ragdb.models.hub import BGEM3Embedder
    from ragdb.store.vector_store import VectorStore

    emb = BGEM3Embedder()
    store = VectorStore(tmp_path / "db", dim=1024)
    docs = [
        Chunk("a.md", "BGEM3FlagModel 用法", 0, "h",
              "BGEM3FlagModel 需要显式传 devices 参数，否则回落到 CPU", 24, []),
        Chunk("b.md", "水果", 0, "h", "苹果是一种水果，适合饭后食用", 15, []),
    ]
    store.upsert(docs, emb.embed([d.content for d in docs]))
    assert store.ensure_fts_index() is True  # 写者路径显式建索引
    hits = store.search(emb.embed_query("BGEM3FlagModel"), k=2,
                        query="BGEM3FlagModel")
    assert store.fts_ready is True
    assert hits and hits[0].source_id == "a.md"
