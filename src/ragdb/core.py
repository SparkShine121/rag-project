"""Core：全组件装配点（惰性构建、实例级缓存）。api/mcp/cli 的唯一入口。"""

from __future__ import annotations

import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import cached_property

from ragdb.config import Settings

_HUB_BUILD_LOCK = threading.Lock()


class InflightTracker:
    """在飞检索计数（线程安全）：REST 与 MCP 两通道共用的 supervised exit 安全阀（终审 S2）。"""

    def __init__(self) -> None:
        self._count = 0
        self._lock = threading.Lock()

    @contextmanager
    def track(self) -> Iterator[int]:
        with self._lock:
            self._count += 1
        try:
            yield self._count
        finally:
            with self._lock:
                self._count -= 1

    @property
    def count(self) -> int:
        with self._lock:
            return self._count


@dataclass
class Core:
    settings: Settings
    _connectors: list = field(default=None, repr=False)
    _extra: dict = field(default_factory=dict, repr=False)

    @classmethod
    def from_settings(cls, settings: Settings) -> Core:
        # 装配即校验：来源路径、GitHub 凭证等问题在此暴露，
        # serve/CLI/MCP 不得带病启动（终审 I3）；vault 校验移入工厂（终审 I5，
        # github-only 配置合法）。构建结果复用，避免重复建 httpx.Client（重审 N2）
        from ragdb.ingest.factory import build_connectors
        from ragdb.models.hub import ModelHub

        core = cls(settings=settings, _connectors=build_connectors(settings))
        # 单线程装配阶段预构建 hub：Python 3.12 的 cached_property 无锁，
        # 并发首访会造出两个 hub（两把锁、两套模型），使模型互斥静默失效
        core.__dict__["hub"] = ModelHub(
            settings, ttl_secs=settings.unload_idle_secs
        )
        return core

    @cached_property
    def store(self):
        from ragdb.store.vector_store import VectorStore

        # dim 由嵌入模型声明推导，杜绝换模型后魔法数字静默建错表
        return VectorStore(
            self.settings.data_dir / "lancedb",
            dim=self.embedder.dim,
            recall_mode=self.settings.recall_mode,
            rrf_k=self.settings.rrf_k,
        )

    @cached_property
    def state(self):
        from ragdb.store.state import SyncState

        return SyncState(self.settings.data_dir / "state.db")

    @cached_property
    def connector(self):
        from ragdb.ingest.factory import build_connectors
        from ragdb.ingest.multi import MultiSourceConnector

        items = (self._connectors if self._connectors is not None
                 else build_connectors(self.settings))
        return MultiSourceConnector(items)

    @cached_property
    def chunker(self):
        from ragdb.ingest.chunker import Chunker

        return Chunker(
            min_chars=self.settings.chunk.min_chars,
            max_tokens=self.settings.chunk.max_tokens,
        )

    @cached_property
    def hub(self):
        from ragdb.models.hub import ModelHub

        # 兜底：直接构造 Core（绕过 from_settings）时也要防并发双建
        hub = self.__dict__.get("hub")
        if hub is not None:
            return hub
        with _HUB_BUILD_LOCK:
            hub = self.__dict__.get("hub")
            if hub is None:
                hub = ModelHub(self.settings, ttl_secs=self.settings.unload_idle_secs)
                self.__dict__["hub"] = hub
            return hub

    @cached_property
    def search_inflight(self) -> InflightTracker:
        return InflightTracker()

    @cached_property
    def embedder(self):
        return self.hub.embedder

    @cached_property
    def reranker(self):
        return self.hub.reranker

    @cached_property
    def ingest_pipeline(self):
        from ragdb.ingest.code import CodeChunker
        from ragdb.ingest.ocr import available as ocr_available
        from ragdb.ingest.ocr import recognize_png
        from ragdb.ingest.pdf import PdfParser
        from ragdb.ingest.pipeline import IngestPipeline

        return IngestPipeline(
            chunker=self.chunker,
            code_chunker=CodeChunker(token_counter=self.chunker.count,
                                     max_tokens=self.settings.chunk.max_tokens),
            pdf_parser=PdfParser(
                ocr_fn=recognize_png if ocr_available() else None,
                token_counter=self.chunker.count,
            ),
        )

    @cached_property
    def engine(self):
        from ragdb.sync.engine import SyncEngine

        return SyncEngine(
            self.connector, self.embedder, self.store, self.state, self.chunker,
            pipeline=self.ingest_pipeline,
        )

    @cached_property
    def retriever(self):
        from ragdb.retrieve.retriever import Retriever

        return Retriever(
            self.embedder, self.reranker, self.store,
            self.chunker.count,
            recall_k=self.settings.recall_k, top_k=self.settings.top_k,
            rerank_top_k=self.settings.rerank_top_k,
            min_rerank_score=self.settings.min_rerank_score,
            token_budget=self.settings.token_budget,
            short_note_tokens=self.settings.chunk.short_note_tokens,
            group_by=self.settings.group_by,
            max_chunks_per_note=self.settings.max_chunks_per_note,
            snippet_token_cap=self.settings.snippet_token_cap,
        )
