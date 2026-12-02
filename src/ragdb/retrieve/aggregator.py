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
    short_note_tokens: int = 600, group_by: str = "note",
    snippet_token_cap: int = 1200, limit: int | None = None,
) -> list[SearchResult]:
    """ranked：重排后降序的 (Hit, 分数)。

    note 模式：按笔记去重、一篇一条。
    chunk 模式：按 (source_id, chunk_index) 去重；返回层按「命中块 ±1」窗口
    再做一次去重——完全被覆盖的窗口跳过，部分重叠且并集不超过片段上限的
    合并，装不下则保留两条。`limit` 在去重之后再计数（None = 不截断）。
    """
    if group_by == "chunk":
        return _aggregate_chunks(
            ranked, store=store, token_counter=token_counter, budget=budget,
            snippet_token_cap=snippet_token_cap, limit=limit,
        )
    return _aggregate_notes(
        ranked, store=store, token_counter=token_counter, budget=budget,
        short_note_tokens=short_note_tokens,
    )


def _window_of(chunk_index: int, by_idx: dict[int, str]) -> set[int]:
    """命中块 ±1 的窗口，取实际存在的块。"""
    return {i for i in (chunk_index - 1, chunk_index, chunk_index + 1)
            if i in by_idx}


def _join(by_idx: dict[int, str], indices: set[int]) -> str:
    return "\n\n".join(by_idx[i] for i in sorted(indices))


def _aggregate_chunks(
    ranked: list[tuple[Hit, float]], *, store,
    token_counter: TokenCounter, budget: int, snippet_token_cap: int,
    limit: int | None,
) -> list[SearchResult]:
    chunks_by_source: dict[str, list[Hit]] = {}
    by_idx_by_source: dict[str, dict[int, str]] = {}

    def by_idx_of(source_id: str) -> dict[int, str]:
        if source_id not in by_idx_by_source:
            if source_id not in chunks_by_source:
                chunks_by_source[source_id] = store.fetch_by_source(source_id)
            by_idx_by_source[source_id] = {
                c.chunk_index: c.content for c in chunks_by_source[source_id]
            }
        return by_idx_by_source[source_id]

    accepted: list[dict] = []
    accepted_by_source: dict[str, list[dict]] = {}
    seen: set[tuple[str, int]] = set()

    # 阶段 A：窗口去重 / 合并
    for hit, score in ranked:
        key = (hit.source_id, hit.chunk_index)
        if key in seen:
            continue
        seen.add(key)
        by_idx = by_idx_of(hit.source_id)
        window = _window_of(hit.chunk_index, by_idx)
        covered = False
        for acc in accepted_by_source.get(hit.source_id, []):
            if window <= acc["window"]:
                covered = True
                break
            if window & acc["window"]:
                union = window | acc["window"]
                merged = _join(by_idx, union)
                if token_counter(merged) <= snippet_token_cap:
                    acc["window"] = union
                    acc["content"] = merged
                    covered = True
                    break
        if covered:
            continue
        entry = {"hit": hit, "score": score, "window": window,
                 "content": _join(by_idx, window)}
        accepted.append(entry)
        accepted_by_source.setdefault(hit.source_id, []).append(entry)
        if limit is not None and len(accepted) >= limit:
            break

    # 阶段 B：片段上限、预算、残句过滤（顺序仍按精排分降序）
    results: list[SearchResult] = []
    used = 0
    for entry in accepted:
        hit, score = entry["hit"], entry["score"]
        content = entry["content"]
        tok = token_counter(content)
        if snippet_token_cap and tok > snippet_token_cap:
            content = content[:snippet_token_cap]
            tok = token_counter(content)
        remaining = budget - used
        if remaining <= 0:
            break
        if tok > remaining:
            content = content[:remaining]
            if len(content) < _MIN_TRUNCATED_SNIPPET_CHARS:
                continue  # 残句不占返回位，也不消耗预算
            tok = token_counter(content)
            if not content:
                break
        used += tok
        results.append(SearchResult(
            source_id=hit.source_id, title=hit.title,
            heading_path=hit.heading_path, snippets=[content],
            whole_note=False, score_rerank=score,
            score_dense=hit.score_dense, tags=list(hit.tags),
        ))
    return results


def _aggregate_notes(
    ranked: list[tuple[Hit, float]], *, store,
    token_counter: TokenCounter, budget: int, short_note_tokens: int,
) -> list[SearchResult]:
    results: list[SearchResult] = []
    used = 0
    seen: set[str] = set()
    chunks_by_source: dict[str, list[Hit]] = {}

    for hit, score in ranked:
        if hit.source_id in seen:
            continue
        seen.add(hit.source_id)

        # 同一篇的多条 chunk 结果只拉取一次全篇块
        if hit.source_id not in chunks_by_source:
            chunks_by_source[hit.source_id] = store.fetch_by_source(hit.source_id)
        chunks = chunks_by_source[hit.source_id]
        whole = sum(token_counter(c.content) for c in chunks) < short_note_tokens
        if whole:
            content = "\n\n".join(c.content for c in chunks)
        else:
            by_idx = {c.chunk_index: c.content for c in chunks}
            idxs = sorted(
                i for i in (hit.chunk_index - 1, hit.chunk_index, hit.chunk_index + 1)
                if i in by_idx
            )
            content = "\n\n".join(by_idx[i] for i in idxs)
        snippets = [content]

        tok = token_counter(content)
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
        results.append(SearchResult(
            source_id=hit.source_id, title=hit.title,
            heading_path=hit.heading_path, snippets=snippets,
            whole_note=whole, score_rerank=score,
            score_dense=hit.score_dense, tags=list(hit.tags),
        ))
    return results
