"""
默认记忆检索：词重叠 + 重要度 + 新近度。

为什么不用纯向量
----------------
记忆量通常很小（几十到几百条），BM25 足够，且可解释；加入重要度和
新近度，避免“很久没用但很重要”的记忆被埋没。
"""

from __future__ import annotations

from datetime import datetime, timezone

from app.agent.memory.schemas import MemoryItem, MemoryQuery
from app.agent.memory.scope import is_temporary_history, requests_history
from app.agent.memory.store import MemoryStore
from app.rag.index.tokenize import tokenize


def _recency_score(item: MemoryItem) -> float:
    try:
        updated = datetime.fromisoformat(item.updated_at)
        days = max(0.0, (datetime.now(timezone.utc) - updated).total_seconds() / 86400)
    except Exception:
        days = 365.0
    return 1.0 / (1.0 + days / 30.0)


class MemoryRetriever:
    def __init__(self, store: MemoryStore):
        self.store = store

    def eligible_items(self, query: MemoryQuery) -> list[MemoryItem]:
        include_temporary = requests_history(query.query)
        items = [
            item
            for item in self.store.list(query.user_id)
            if not item.is_expired() and item.confidence >= query.min_confidence
            and (include_temporary or not is_temporary_history(item))
        ]
        if query.types:
            allowed = set(query.types)
            items = [item for item in items if item.type in allowed]
        return items

    def retrieve(self, query: MemoryQuery) -> list[tuple[MemoryItem, float]]:
        items = self.eligible_items(query)
        if not items:
            return []

        if query.query.strip():
            # 记忆量通常很小，BM25 在“单文档/词出现在所有文档”时 IDF 会退化，
            # 因此这里用“词重叠”做相关性门槛，再用 importance/recency 排序。
            # 这样无关 query 不会被 importance 硬塞进上下文。
            query_tokens = set(tokenize(query.query))
            ranked: list[tuple[MemoryItem, float]] = []
            for item in items:
                overlap = len(query_tokens & set(tokenize(item.content)))
                if overlap == 0:
                    continue
                score = (
                    float(overlap)
                    + 0.2 * item.importance
                    + 0.1 * _recency_score(item)
                )
                ranked.append((item, score))
        else:
            # 没有 query（例如任务开始时的通用注入）才按重要度/新近度排序
            ranked = [
                (item, 0.7 * item.importance + 0.3 * _recency_score(item))
                for item in items
            ]

        ranked.sort(key=lambda pair: pair[1], reverse=True)
        return ranked[: query.top_k]

    @staticmethod
    def format_block(hits: list[tuple[MemoryItem, float]], max_chars: int = 1200, *, included: list[str] | None = None) -> str:
        """把记忆格式化成可注入 prompt 的块。"""
        if not hits:
            return ""
        lines = ["<memory>"]
        used = 0
        for index, (item, _score) in enumerate(hits, start=1):
            scope = "[仅历史]" if is_temporary_history(item) else ""
            line = f"[M{index}][{item.type.value}][{item.updated_at[:10]}]{scope} {item.content}"
            if used + len(line) > max_chars:
                break
            if included is not None:
                included.append(item.id)
            lines.append(line)
            used += len(line)
        lines.append("</memory>")
        return "\n".join(lines)
