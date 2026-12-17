"""Scoped preferences and historical recall with a local lexical fallback."""

from __future__ import annotations

import logging
import re
from hashlib import sha256

from app.agent.memory.manager import redact_pii, task_supports_long_term_preference
from app.agent.memory.multi_view import MultiViewMemoryRetriever, _REFERENCE_ID
from app.agent.memory.store import SQLiteMemoryStore
from app.config import get_settings
from app.retrieval.rerank import rerank
from app.retrieval.service import Collection, identity
from app.retrieval.sync import digest
from app.agent.memory.retriever import MemoryRetriever
from app.agent.memory.schemas import MemoryItem, MemoryQuery, MemoryType
from app.agent.memory.scope import is_temporary_instruction, requests_history
from app.agent.memory.strategies.v3_long_term import LongTermMemoryStrategy

logger = logging.getLogger(__name__)
DIMENSIONS = {
    "language": re.compile("中文|英文|英语|汉语|日语"),
    "format": re.compile("表格|要点|列表|纯文本|分点|段落"),
}
REVOKE = re.compile("撤回|取消|忘掉|忘记|清除")


def dimensions(text):
    return {key for key, pattern in DIMENSIONS.items() if pattern.search(text)}


class ScopedRetriever(MultiViewMemoryRetriever):
    def eligible_items(self, query):
        return self.filter_scope(super().eligible_items(query), query)

    def filter_scope(self, items, query):
        overrides = dimensions(query.query)
        active_keys = {
            item.metadata.get("key")
            for item in items
            if item.metadata.get("scope") == "preference"
        }
        history = requests_history(query.query)
        return [
            item
            for item in items
            if (history or item.type != MemoryType.EPISODIC)
            and not (
                item.type in (MemoryType.PROFILE, MemoryType.PROCEDURAL)
                and item.metadata.get("scope") != "preference"
                and active_keys.intersection(dimensions(item.content))
            )
            and not (
                item.type in (MemoryType.PROFILE, MemoryType.PROCEDURAL)
                and overrides.intersection(dimensions(item.content))
            )
        ]

    def defaults(self, request):
        if isinstance(self.store, SQLiteMemoryStore):
            items = self.store.preferences(request.user_id)
            return self.filter_scope(
                [
                    i
                    for i in items
                    if not i.is_expired() and i.confidence >= request.min_confidence
                ],
                request,
            )
        return [
            i
            for i in self.eligible_items(request)
            if i.metadata.get("scope") == "preference"
        ]

    def retrieve(self, query):
        if get_settings().vector_backend != "qdrant" or _REFERENCE_ID.search(
            query.query.lower()
        ):
            return super().retrieve(query)
        if self.embedder is not None:
            try:
                collection = Collection(
                    "user_memories", identity(self.embedder), self.embedder.dim
                )
                filters = {} if requests_history(query.query) else {"history": False}
                hits = collection.search(
                    query.user_id,
                    self.embedder,
                    query.query,
                    max(20, query.top_k),
                    **filters,
                )
                candidates = []
                for payload, score in hits:
                    if score < self.min_cosine:
                        continue
                    item = self.store.get(payload["key"])
                    if (
                        item
                        and item.user_id == query.user_id
                        and not item.superseded_by
                        and not item.is_expired()
                        and digest(item) == payload["digest"]
                        and item.confidence >= query.min_confidence
                        and (not query.types or item.type in query.types)
                    ):
                        candidates.append((item, score))
                eligible = self.filter_scope(
                    [i for i, _ in candidates] + self.defaults(query), query
                )
                valid = {i.id for i in eligible}
                selected = [hit for hit in candidates if hit[0].id in valid]
                if selected:
                    return rerank(query.query, selected, lambda hit: hit[0].content)[
                        : query.top_k
                    ]
                if hits:
                    return []
            except Exception:
                logger.warning(
                    "Memory index unavailable, using scoped lexical search",
                    exc_info=True,
                )
        return MemoryRetriever.retrieve(self, query)

    def _dense_scores(self, items, query):
        if self.embedder is not None:
            try:
                return super()._dense_scores(items, query)
            except (OSError, RuntimeError, ValueError):
                logger.warning("记忆向量检索失败，使用词面匹配", exc_info=True)
        return [(item, 1.0) for item, _ in self._bm25(items, query)]


class ScopedMemoryStrategy(LongTermMemoryStrategy):
    name = "v5_scoped"

    def __init__(self, manager, embedder=None):
        super().__init__(manager)
        manager.retriever = ScopedRetriever(manager.store, embedder, view="routed")

    def read_for_task(self, user_id, thread_id, query, *, max_chars=1200):
        request = MemoryQuery(user_id=user_id, query=query)
        retriever = self.manager.retriever
        # Stable defaults do not require a semantic match with the business topic.
        defaults = [(item, 1.0) for item in retriever.defaults(request)]
        hits = {
            item.id: (item, score)
            for item, score in defaults + retriever.retrieve(request)
        }
        if not hits:
            return ""
        self.manager.store.mark_used(list(hits))
        return MemoryRetriever.format_block(list(hits.values()), max_chars=max_chars)

    def write_from_task(
        self,
        user_id,
        thread_id,
        *,
        task_query,
        final_answer,
        artifacts=None,
        transcript="",
    ):
        stored = []
        for clause in re.split(r"[，,。；;！!？?\n]", task_query):
            if is_temporary_instruction(clause) or requests_history(clause):
                continue
            keys = dimensions(clause)
            if len(keys) != 1:
                continue
            key = keys.pop()
            # One stable slot per user and dimension; retries replace the same row.
            memory_id = "v5-" + sha256(f"{user_id}\0{key}".encode()).hexdigest()
            if REVOKE.search(clause) and ("偏好" in clause or "默认" in clause):
                current = self.manager.store.get(memory_id)
                if current and set(DIMENSIONS[key].findall(clause)).intersection(
                    DIMENSIONS[key].findall(current.content)
                ):
                    self.manager.store.delete(memory_id)
                continue
            if not task_supports_long_term_preference(clause) or REVOKE.search(clause):
                continue
            value = redact_pii(clause.strip())[:500]
            item = MemoryItem(
                id=memory_id,
                user_id=user_id,
                thread_id=thread_id,
                type=MemoryType.PROFILE,
                content=value,
                normalized="preference:" + key,
                source="explicit_user",
                confidence=1,
                metadata={"scope": "preference", "key": key},
            )
            self.manager.store.add(item)
            stored.append(item)
        # Keep task output for explicit history requests only. Never promote
        # generated conclusions or retrieved passages to user preferences.
        stored.append(
            self.manager._write_temporary_history(
                user_id, thread_id, task_query, final_answer, artifacts or []
            )
        )
        return stored
