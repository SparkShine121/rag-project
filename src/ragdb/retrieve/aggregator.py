"""small-to-big 聚合：块是检索单位；返回单位由 group_by 决定（note=笔记，chunk=块）。"""

from __future__ import annotations

from collections.abc import Callable

from ragdb.retrieve.schema import SearchResult
from ragdb.store.vector_store import Hit

TokenCounter = Callable[[str], int]

# chunk 模式下预算截断后不足此长度的残句直接丢弃（自然短内容不适用）
_MIN_TRUNCATED_SNIPPET_CHARS = 200


def aggregate(
    ranked: list[tuple[Hit, float]], *, store,
    token_counter: TokenCounter, budget: int = 3000,
    short_note_tokens: int = 600,
    group_by: str = "note", snippet_token_cap: int = 1200,
) -> list[SearchResult]:
    """ranked：重排后降序的 (Hit, 分数)。

    note 模式：按笔记去重、一篇一条；chunk 模式：按 (source_id, chunk_index)
    去重、一块一条，且不做整篇返回。chunk 模式下单片段先按 snippet_token_cap
    （字符近似上限，中文≈token）截断，再计入总预算；0 = 不限制。
    """
    results: list[SearchResult] = []
    used = 0
    seen: set = set()
    chunks_by_source: dict[str, list[Hit]] = {}

    for hit, score in ranked:
        key = (
            (hit.source_id, hit.chunk_index)
            if group_by == "chunk" else hit.source_id
        )
        if key in seen:
            continue
        seen.add(key)

        # 同一篇的多条 chunk 结果只拉取一次全篇块
        if hit.source_id not in chunks_by_source:
            chunks_by_source[hit.source_id] = store.fetch_by_source(hit.source_id)
        chunks = chunks_by_source[hit.source_id]
        whole = (
            group_by == "note"
            and sum(token_counter(c.content) for c in chunks) < short_note_tokens
        )
        if whole:
            content = "\n\n".join(c.content for c in chunks)
            snippets = [content]
        else:
            by_idx = {c.chunk_index: c.content for c in chunks}
            idxs = sorted(
                i for i in (hit.chunk_index - 1, hit.chunk_index, hit.chunk_index + 1)
                if i in by_idx
            )
            content = "\n\n".join(by_idx[i] for i in idxs)
            snippets = [content]

        tok = token_counter(content)
        if group_by == "chunk" and snippet_token_cap and tok > snippet_token_cap:
            content = content[:snippet_token_cap]
            tok = token_counter(content)
            snippets = [content]

        remaining = budget - used
        if remaining <= 0:
            break
        if tok > remaining:
            content = content[:remaining]  # 字符近似截断（budget 按 token 计的工程近似）
            if (group_by == "chunk"
                    and len(content) < _MIN_TRUNCATED_SNIPPET_CHARS):
                continue  # 残句不占返回位，也不消耗预算
            tok = token_counter(content)
            if not content:
                break
            snippets = [content]

        used += tok
        results.append(
            SearchResult(
                source_id=hit.source_id, title=hit.title,
                heading_path=hit.heading_path, snippets=snippets,
                whole_note=whole, score_rerank=score,
                score_dense=hit.score_dense, tags=list(hit.tags),
            )
        )
    return results
