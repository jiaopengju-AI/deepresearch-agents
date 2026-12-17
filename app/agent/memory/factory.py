"""记忆策略工厂。"""

from __future__ import annotations

from functools import lru_cache

from app.agent.memory.strategies.v1_session_buffer import SessionBufferStrategy
from app.agent.memory.strategies.v2_episodic_summary import EpisodicSummaryStrategy
from app.agent.memory.strategies.v3_long_term import LongTermMemoryStrategy
from app.config import get_settings


@lru_cache(maxsize=4)
def get_memory_strategy(version: str | None = None):
    settings = get_settings()
    version = (version or settings.memory_strategy).lower()
    if version == "v1":
        return SessionBufferStrategy()
    if version == "v2":
        return EpisodicSummaryStrategy()
    if version == "v3":
        return LongTermMemoryStrategy()
    if version == "v5":
        import logging

        from app.agent.memory.manager import MemoryManager
        from app.agent.memory.strategies.v5_scoped import ScopedMemoryStrategy
        from app.rag.embedders.local_bge import LocalBGEEmbedder

        try:
            embedder = LocalBGEEmbedder(settings.local_embedding_dir)
        except (ImportError, OSError, RuntimeError, ValueError):
            logging.getLogger(__name__).warning("本地向量模型不可用，使用词面记忆检索")
            embedder = None
        return ScopedMemoryStrategy(MemoryManager(), embedder)
    if version == "v4":
        from app.agent.memory.manager import MemoryManager
        from app.agent.memory.strategies.v4_semantic import SemanticMemoryStrategy
        from app.rag.embedders.local_bge import LocalBGEEmbedder

        embedder = LocalBGEEmbedder(settings.local_embedding_dir)
        return SemanticMemoryStrategy(MemoryManager(), embedder)
    raise ValueError(f"未知记忆策略：{version}")
