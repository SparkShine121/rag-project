"""small-to-big 聚合：块是检索单位，笔记是返回单位。"""

from __future__ import annotations

from collections.abc import Callable

from ragdb.retrieve.schema import SearchResult
from ragdb.store.vector_store import Hit

TokenCounter = Callable[[str], int]


def aggregate(
    ranked: list[tuple[Hit, float]], *, store,
    token_counter: TokenCounter, budget: int = 3000,
    short_note_tokens: int = 600,
    group_by: str = "note", snippet_token_cap: int = 0,
) -> list[SearchResult]:
    """ranked：重排后降序的 (Hit, 分数)。

    note 模式：按笔记去重、一篇一条；chunk 模式：按 (source_id, chunk_index)
    去重、一块一条，且不做整篇返回。
    """
    results: list[SearchResult] = []
    used = 0
    seen: set = set()

    for hit, score in ranked:
        key = (
            (hit.source_id, hit.chunk_index)
            if group_by == "chunk" else hit.source_id
        )
        if key in seen:
            continue
        seen.add(key)

        chunks = store.fetch_by_source(hit.source_id)
        full_tokens = sum(token_counter(c.content) for c in chunks)
        if group_by == "note" and full_tokens < short_note_tokens:
            content = "\n\n".join(c.content for c in chunks)
            snippets, whole = [content], True
        else:
            by_idx = {c.chunk_index: c.content for c in chunks}
            idxs = sorted(
                i for i in (hit.chunk_index - 1, hit.chunk_index, hit.chunk_index + 1)
                if i in by_idx
            )
            content = "\n\n".join(by_idx[i] for i in idxs)
            snippets, whole = [content], False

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
