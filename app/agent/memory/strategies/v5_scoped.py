"""Scoped preferences and historical recall with a local lexical fallback."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from threading import RLock
from app.agent.memory.history import (
    set_feedback,
    review,
    remember,
    prune,
    retention,
    metrics,
    matches_metrics,
)
from hashlib import sha256

from app.agent.memory.preferences import PreferenceParser, dimensions, literal
from app.agent.memory.multi_view import MultiViewMemoryRetriever, _REFERENCE_ID
from app.agent.memory.store import SQLiteMemoryStore
from app.config import get_settings
from app.retrieval.rerank import rerank
from app.retrieval.service import Collection, identity
from app.retrieval.sync import digest
from app.agent.memory.retriever import MemoryRetriever
from app.agent.memory.schemas import MemoryItem, MemoryQuery, MemoryType
from app.agent.memory.scope import requests_history
from app.agent.memory.strategies.v3_long_term import LongTermMemoryStrategy

logger = logging.getLogger(__name__)


class ScopedRetriever(MultiViewMemoryRetriever):
    def __init__(self, store, embedder, **kwargs):
        super().__init__(store, embedder, **kwargs)
        self.parser = PreferenceParser(embedder)

    def eligible_items(self, query):
        return self.filter_scope(super().eligible_items(query), query)

    def filter_scope(self, items, query):
        overrides, _ = self.parser.parse(query.query)
        active_keys = {
            item.metadata.get("key")
            for item in items
            if item.metadata.get("scope") == "preference"
        }
        history = requests_history(query.query)
        requested = (
            metrics(query.query)
            if history and not _REFERENCE_ID.search(query.query.lower())
            else set()
        )
        return [
            item
            for item in items
            if (history or item.type != MemoryType.EPISODIC)
            and matches_metrics(item, requested)
            and not (
                item.type in (MemoryType.PROFILE, MemoryType.PROCEDURAL)
                and item.metadata.get("scope") != "preference"
                and active_keys.intersection(dimensions(item.content))
            )
            and not (
                item.type in (MemoryType.PROFILE, MemoryType.PROCEDURAL)
                and (
                    item.metadata.get("key") in overrides
                    or overrides.intersection(dimensions(item.content))
                )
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
        if not requests_history(query.query) or _REFERENCE_ID.search(
            query.query.lower()
        ):
            return self._retrieve(query)
        pool = self._retrieve(query.model_copy(update={"top_k": max(20, query.top_k)}))
        now = datetime.now(timezone.utc)
        # Preserve cross-encoder order as the relevance prior.
        ranked = sorted(
            enumerate(pool),
            key=lambda pair: (0.4 + 0.6 * retention(pair[1][0], now)) / (5 + pair[0]),
            reverse=True,
        )
        return [hit for _, hit in ranked[: query.top_k]]

    def _retrieve(self, query):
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
        self._writer = RLock()
        manager.retriever = ScopedRetriever(manager.store, embedder, view="routed")

    def read_for_task(self, user_id, thread_id, query, *, max_chars=1200):
        with self._writer:
            review(self.manager.store, user_id)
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
        included = []
        block = MemoryRetriever.format_block(
            list(hits.values()), max_chars=max_chars, included=included
        )
        if not included:
            return ""
        self.manager.store.mark_used(included)
        return block

    def list_memories(self, user_id):
        with self._writer:
            review(self.manager.store, user_id)
            return super().list_memories(user_id)

    def feedback(self, user_id, memory_id, helpful):
        with self._writer:
            return set_feedback(self.manager.store, user_id, memory_id, helpful)

    def write_from_task(
        self,
        user_id,
        thread_id,
        *,
        task_query,
        final_answer,
        artifacts=None,
        transcript="",
        research=None,
    ):
        with self._writer:
            return self._write(
                user_id, thread_id, task_query, final_answer, artifacts, research
            )

    def _write(self, user_id, thread_id, task_query, final_answer, artifacts, research):
        review(self.manager.store, user_id)
        stored = []
        _, operations = self.manager.retriever.parser.parse(task_query)
        for key, value, revoke in operations:
            memory_id = "v5-" + sha256(f"{user_id}\0{key}".encode()).hexdigest()
            if revoke:
                current = self.manager.store.get(memory_id)
                if current and (
                    value == "*"
                    or value in literal(current.content)[key]
                    or current.metadata.get("value") == value
                ):
                    self.manager.store.delete(memory_id)
                continue
            item = MemoryItem(
                id=memory_id,
                user_id=user_id,
                thread_id=thread_id,
                type=MemoryType.PROFILE,
                content=f"默认使用{value}"
                if key in ("format", "language")
                else f"默认{value}",
                normalized="preference:" + key,
                source="explicit_user",
                confidence=1,
                metadata={"scope": "preference", "key": key, "value": value},
            )
            self.manager.store.add(item)
            stored.append(item)
        # Keep task output for explicit history requests only. Never promote
        # generated conclusions or retrieved passages to user preferences.
        stored.append(
            remember(
                self.manager.store,
                self.manager.retriever.embedder,
                user_id,
                thread_id,
                task_query,
                final_answer,
                artifacts or [],
                research,
            )
        )
        prune(self.manager.store, user_id, stored[-1].id)
        return stored
