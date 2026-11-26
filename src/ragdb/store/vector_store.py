"""LanceDB 向量库：向量 + 血缘元数据同表。单写者由外部保证，读侧并发安全。"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import ClassVar

import lancedb
import numpy as np
import pyarrow as pa
from lancedb.index import FTS
from lancedb.rerankers import RRFReranker

from ragdb.ingest.schema import Chunk

logger = logging.getLogger("ragdb.store")


def _esc(s: str) -> str:
    return s.replace("'", "''")


def _esc_like(s: str) -> str:
    """LIKE 模式转义：% _ \\ 需按字面匹配（终审 I6）。"""
    return s.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


@dataclass
class Hit:
    source_id: str
    title: str
    chunk_index: int
    heading_path: str
    content: str
    tags: list[str]
    vector: np.ndarray | None = None
    score_dense: float = 0.0


class VectorStore:
    TABLE = "chunks"
    # LanceDB 原生 FTS 只支持单列：每列一个索引，查询不带 fts_columns 时合并命中
    FTS_INDEXES: ClassVar[dict[str, str]] = {"content": "content_idx", "title": "title_idx"}
    FTS_TOKENIZER: ClassVar[dict] = {
        "base_tokenizer": "ngram",
        "ngram_min_length": 2,
        "ngram_max_length": 3,
        "lower_case": True,
        "stem": False,
        "remove_stop_words": False,
    }

    def __init__(
        self, db_dir: Path, dim: int = 1024, *,
        recall_mode: str = "hybrid", rrf_k: int = 60,
    ):
        self.dim = dim
        self._mode = recall_mode
        self._rrf_k = rrf_k
        self._fts_ready: bool | None = None
        self._fts_warned = False
        self._fts_lock = threading.Lock()
        self._db = lancedb.connect(db_dir)
        if self.TABLE in self._db.table_names():
            self._table = self._db.open_table(self.TABLE)
        else:
            self._table = self._db.create_table(
                self.TABLE,
                schema=pa.schema(
                    [
                        ("vector", pa.list_(pa.float32(), dim)),
                        ("source_type", pa.string()),
                        ("source_id", pa.string()),
                        ("title", pa.string()),
                        ("chunk_index", pa.int32()),
                        ("heading_path", pa.string()),
                        ("content", pa.string()),
                        ("tags", pa.list_(pa.string())),
                        ("external_url", pa.string()),
                        ("content_hash", pa.string()),
                        ("updated_at", pa.timestamp("us")),
                    ]
                ),
            )

    @property
    def fts_ready(self) -> bool | None:
        return self._fts_ready

    def _fts_index_names(self) -> set[str]:
        return {i.name for i in self._table.list_indices() if i.index_type == "FTS"}

    def _probe_fts_index(self) -> bool:
        """只读探测两列 FTS 索引是否齐全；绝不创建索引（读路径唯一入口）。

        结果写入 ``self._fts_ready``；探测异常同样降级，不让检索失败。
        """
        try:
            existing = self._fts_index_names()
        except Exception as exc:  # noqa: BLE001 —— 探测失败不致命，降级稠密
            existing = set()
            if not self._fts_warned:
                logger.warning("FTS 索引不可用，降级为稠密召回: %s", exc)
                self._fts_warned = True
        self._fts_ready = set(self.FTS_INDEXES.values()) <= existing
        return self._fts_ready

    def ensure_fts_index(self, *, force: bool = False) -> bool:
        """仅在写者路径（sync / serve 同步）调用，确保两个 FTS 索引存在。

        读路径（MCP / REST / CLI search）只用 ``_probe_fts_index`` 只读探测，
        不得调用本方法。失败只告警一次并降级，不抛异常。
        """
        with self._fts_lock:
            try:
                existing = self._fts_index_names()
                if force:
                    for name in set(self.FTS_INDEXES.values()) & existing:
                        self._table.drop_index(name)
                    existing = self._fts_index_names()
                for column, name in self.FTS_INDEXES.items():
                    if name not in existing:
                        self._table.create_index(
                            column, config=FTS(**self.FTS_TOKENIZER), name=name
                        )
                self._fts_ready = True
            except Exception as exc:  # noqa: BLE001 —— 索引失败不致命，降级稠密
                if not self._fts_warned:
                    logger.warning("FTS 索引不可用，降级为稠密召回: %s", exc)
                    self._fts_warned = True
                self._fts_ready = False
            return self._fts_ready is True

    def upsert(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        if not chunks:
            return
        vecs = np.asarray(vectors, dtype="float32")
        if vecs.shape[0] != len(chunks):
            raise ValueError("vectors 与 chunks 数量不一致")
        for sid in {c.source_id for c in chunks}:
            self.delete_by_source(sid)
        now = datetime.now(UTC)
        rows = [
            {
                "vector": vecs[i].tolist(),
                "source_type": "obsidian",
                "source_id": c.source_id,
                "title": c.title,
                "chunk_index": c.chunk_index,
                "heading_path": c.heading_path,
                "content": c.content,
                "tags": list(c.tags),
                "external_url": c.external_url,
                "content_hash": c.content_hash,
                "updated_at": now,
            }
            for i, c in enumerate(chunks)
        ]
        self._table.add(rows)

    def delete_by_source(self, source_id: str) -> None:
        self._table.delete(f"source_id = '{_esc(source_id)}'")

    def fetch_by_source(self, source_id: str) -> list[Hit]:
        """个人规模直接全表扫描后过滤；>5k 篇时再下推 SQL（见 handoff）。"""
        rows = [r for r in self._table.to_arrow().to_pylist()
                if r["source_id"] == source_id]
        rows.sort(key=lambda r: r["chunk_index"])
        return [
            Hit(
                source_id=r["source_id"], title=r["title"],
                chunk_index=r["chunk_index"], heading_path=r["heading_path"],
                content=r["content"], tags=list(r["tags"]),
                vector=np.asarray(r["vector"], dtype="float32"),
            )
            for r in rows
        ]

    def _filter_conditions(
        self, *, source_type: str | None, folder: str | None,
    ) -> list[str]:
        conds: list[str] = []
        if source_type is not None:
            conds.append(f"source_type = '{_esc(source_type)}'")
        if folder is not None:
            # 目录边界语义：my_notes → 其子路径 + 同名 .md；my_notes/ → 仅子路径；
            # 均不命中兄弟目录（my_notes2/）
            base = folder.rstrip("/")
            esc_base = _esc(_esc_like(base))
            sub = f"source_id LIKE '{esc_base}/%' ESCAPE '\\'"
            if folder.endswith("/"):
                conds.append(sub)
            else:
                conds.append(f"({sub} OR source_id = '{_esc(base)}.md')")
        return conds

    @staticmethod
    def _hit_of(row: dict, score: float) -> Hit:
        return Hit(
            source_id=row["source_id"], title=row["title"],
            chunk_index=row["chunk_index"], heading_path=row["heading_path"],
            content=row["content"], tags=list(row["tags"]),
            score_dense=score,
        )

    def search(
        self, vector: np.ndarray, k: int, *, query: str | None = None,
        source_type: str | None = None, folder: str | None = None,
    ) -> list[Hit]:
        q = np.asarray(vector, dtype="float32")
        conds = self._filter_conditions(source_type=source_type, folder=folder)
        if self._mode == "hybrid" and query:
            if self._fts_ready is not True:
                self._probe_fts_index()
            if self._fts_ready:
                try:
                    builder = (
                        self._table.search(query_type="hybrid")
                        .vector(q).text(query)
                    )
                    if conds:
                        builder = builder.where(" AND ".join(conds), prefilter=True)
                    rows = (
                        builder.rerank(RRFReranker(K=self._rrf_k), normalize="rank")
                        .limit(k).to_list()
                    )
                    return [
                        self._hit_of(r, float(r.get("_relevance_score", 0.0)))
                        for r in rows
                    ]
                except Exception as exc:  # noqa: BLE001 —— 执行期异常本次降级稠密
                    if not self._fts_warned:
                        logger.warning("FTS 索引不可用，降级为稠密召回: %s", exc)
                        self._fts_warned = True
                    self._fts_ready = False
        builder = self._table.search(q).limit(k)
        if conds:
            builder = builder.where(" AND ".join(conds), prefilter=True)
        return [
            self._hit_of(r, 1.0 / (1.0 + r["_distance"]))
            for r in builder.to_list()
        ]

    def count(self) -> int:
        return self._table.count_rows()

    def list_notes(
        self, *, folder: str | None = None, tag: str | None = None,
    ) -> list[dict]:
        """按笔记去重的清单（首块携带 title/tags），source_id 升序。"""
        rows = self._table.to_arrow().to_pylist()
        notes: dict[str, dict] = {}
        for r in rows:
            sid = r["source_id"]
            if folder is not None and not sid.startswith(folder):
                continue
            if tag is not None and tag not in r["tags"]:
                continue
            if sid not in notes:
                notes[sid] = {"source_id": sid, "title": r["title"],
                              "tags": list(r["tags"])}
        return [notes[k] for k in sorted(notes)]
