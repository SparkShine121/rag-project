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
        # 候选精排（混合模式下该分数为 RRF 融合分）。候选按笔记去重——返回
        # 单位是笔记，同一长文的多个块若占满槽位，去重后结果会远少于 top_k
        # （2026-11-26 实测两次查询都只返回 2 条）。hits 已按分数降序，每篇
        # 保留最前（召回分最高）的块。
        candidates: list[Hit] = []
        seen: set[str] = set()
        for hit in hits:
            if hit.source_id in seen:
                continue
            seen.add(hit.source_id)
            candidates.append(hit)
            if len(candidates) >= self._rerank_top_k:
                break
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
        ][:k]
        return aggregate(
            ranked, store=self._store, token_counter=self._counter,
            budget=self._budget, short_note_tokens=self._short,
        )
