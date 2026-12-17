"""上下文策略工厂。"""

from __future__ import annotations

from functools import lru_cache

from app.agent.context.middleware import ContextBudgetMiddleware
from app.agent.context.strategies.base import ContextStrategy
from app.agent.context.strategies.v1_truncate import TruncateStrategy
from app.agent.context.strategies.v2_llm_summarize import LLMSummarizeStrategy
from app.agent.context.strategies.v3_hierarchical import HierarchicalStrategy
from app.agent.context.strategies.v4_evidence import EvidenceContextStrategy
from app.config import get_settings


@lru_cache(maxsize=4)
def get_context_strategy(version: str | None = None) -> ContextStrategy:
    version = (version or get_settings().context_strategy).lower()
    if version == "v1":
        return TruncateStrategy()
    if version == "v2":
        return LLMSummarizeStrategy()
    if version == "v3":
        return HierarchicalStrategy()
    if version in ("v4", "v5"):
        return EvidenceContextStrategy()
    raise ValueError(f"未知上下文策略：{version}")


def build_context_middleware(version: str | None = None) -> ContextBudgetMiddleware:
    settings = get_settings()
    return ContextBudgetMiddleware(
        get_context_strategy(version),
        max_tokens=settings.max_context_tokens,
        max_tool_tokens=settings.max_tool_output_tokens,
    )
