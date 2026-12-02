"""检索编排：嵌入 → 向量召回 → 重排 → 聚合。"""

from __future__ import annotations

from collections.abc import Callable

from ragdb.retrieve.aggregator import aggregate
from ragdb.retrieve.schema import SearchResult
from ragdb.store.vector_store import Hit

TokenCounter = Callable[[str], int]


class Retriever:
    def __init__(
        self, embedder, reranker, store, token_counter: TokenCounter, *,
        recall_k: int = 20, top_k: int = 5, rerank_top_k: int = 10,
        token_budget: int = 3000, short_note_tokens: int = 600,
        min_rerank_score: float = 0.0,
        group_by: str = "note", max_chunks_per_note: int = 2,
        snippet_token_cap: int = 1200,
    ):
        self._embedder = embedder
        self._reranker = reranker
        self._store = store
        self._counter = token_counter
        self._recall_k = recall_k
        self._top_k = top_k
        self._rerank_top_k = rerank_top_k
        self._budget = token_budget
        self._short = short_note_tokens
        self._min_score = min_rerank_score
        self._group_by = group_by
        self._max_chunks_per_note = max_chunks_per_note
        self._snippet_token_cap = snippet_token_cap

    def search(
        self, query: str, *, top_k: int | None = None,
        folder: str | None = None,
    ) -> list[SearchResult]:
        k = top_k if top_k is not None else self._top_k
        vector = self._embedder.embed_query(query)
        hits: list[Hit] = self._store.search(
            vector, self._recall_k, query=query, folder=folder
        )
        if not hits:
            return []
        # 交叉编码昂贵（M4 实测约 100ms/对）：只对召回分前 rerank_top_k 个
        # 候选精排（混合模式下该分数为 RRF 融合分）。note 模式候选按笔记去重——
        # 返回单位是笔记，同一长文的多个块若占满槽位，去重后结果会远少于 top_k
        # （2026-11-26 实测两次查询都只返回 2 条）；chunk 模式按块选择，每篇限
        # max_chunks_per_note 块（0 = 不限），重复窗口由聚合层去重。hits 已按分数降序。
        if self._group_by == "chunk":
            candidates = self._chunk_candidates(hits)
        else:
            candidates = self._note_candidates(hits)
        scores = self._reranker.rerank(query, [h.content for h in candidates])
        # 精排分低于下限视为不相关：实测噪声落在 0.0005-0.0008，而相关结果 ≥ 0.05，
        # 不过滤会把近零分笔记塞给调用方（去重后候选变多时尤甚）
        ranked = [
            (hit, score)
            for hit, score in sorted(
                zip(candidates, scores, strict=True),
                key=lambda p: p[1], reverse=True,
            )
            if score >= self._min_score
        ]
        if self._group_by == "chunk":
            # 返回层窗口去重后再计 top_k，故不预切：去重合并会减少条数，
            # 需要继续向后扫描候选补足
            return aggregate(
                ranked, store=self._store, token_counter=self._counter,
                budget=self._budget, short_note_tokens=self._short,
                group_by=self._group_by,
                snippet_token_cap=self._snippet_token_cap, limit=k,
            )
        return aggregate(
            ranked[:k], store=self._store, token_counter=self._counter,
            budget=self._budget, short_note_tokens=self._short,
            group_by=self._group_by, snippet_token_cap=self._snippet_token_cap,
        )

    def _note_candidates(self, hits: list[Hit]) -> list[Hit]:
        out: list[Hit] = []
        seen: set[str] = set()
        for hit in hits:
            if hit.source_id in seen:
                continue
            seen.add(hit.source_id)
            out.append(hit)
            if len(out) >= self._rerank_top_k:
                break
        return out

    def _chunk_candidates(self, hits: list[Hit]) -> list[Hit]:
        out: list[Hit] = []
        per_note: dict[str, int] = {}
        for hit in hits:
            sid = hit.source_id
            if (self._max_chunks_per_note
                    and per_note.get(sid, 0) >= self._max_chunks_per_note):
                continue
            out.append(hit)
            per_note[sid] = per_note.get(sid, 0) + 1
            if len(out) >= self._rerank_top_k:
                break
        return out
