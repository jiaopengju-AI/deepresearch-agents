"""模型调用前的上下文压缩钩子。

DeepAgents 里这件事挂在 `AgentMiddleware.wrap_model_call` 上；
换成 LangGraph 之后没有中间件了，压缩就变成**节点内部的一步**：

    messages -> build_context() -> compress_for_model() -> llm.ainvoke()

这样做的代价是每个模型节点都要显式调用一次；好处是控制流全在图里，可读可测。
"""

from __future__ import annotations

import asyncio
from typing import Any

from langchain_core.messages import AnyMessage, SystemMessage
from langchain_core.messages.utils import count_tokens_approximately

from app.agent.context.manager import get_context_strategy
from app.api.context import get_thread_context
from app.config import get_settings


async def compress_for_model(
    messages: list[AnyMessage],
    *,
    thread_id: str | None = None,
    system_prompt: str | None = None,
    tools: list[Any] | None = None,
    version: str | None = None,
    expert: str | None = None,
) -> tuple[list[AnyMessage], Any]:
    """按当前策略压缩消息，返回 (新消息, CompressionResult)。

    策略本身是同步实现（v2/v3 会调 LLM），这里用 `acompress` 丢到线程池，
    避免阻塞事件循环。
    """
    settings = get_settings()
    version = version or settings.context_strategy
    strategy = get_context_strategy(version)
    prefix = [SystemMessage(content=system_prompt)] if system_prompt is not None else []
    tool_budget = settings.max_tool_output_tokens
    if version == "v5":
        # Preserve page excerpts, trim search noise and long SQL row lists earlier.
        weight = {"网络搜索助手": 0.7, "数据库查询助手": 0.5}.get(expert, 1.0)
        tool_budget = max(1, int(tool_budget * weight))
    budget = settings.max_context_tokens
    if version in ("v4", "v5"):
        budget -= settings.context_output_reserve_tokens
        if tools:
            budget -= count_tokens_approximately([], tools=tools)
        messages = [*prefix, *messages]
        prefix = []
    if version == "v5":
        # Soft limit triggers compaction. A large request or pending tool pair
        # may require the full remaining input window.
        soft_limit = min(settings.context_soft_tokens, budget)
        if soft_limit < budget:
            try:
                result = await strategy.acompress(
                    list(messages),
                    max_tokens=soft_limit,
                    max_tool_tokens=tool_budget,
                    thread_id=thread_id or get_thread_context() or "default",
                )
                return result.messages, result
            except ValueError:
                pass
    result = await strategy.acompress(
        list(messages),
        max_tokens=budget,
        max_tool_tokens=tool_budget,
        thread_id=thread_id or get_thread_context() or "default",
    )
    return [*prefix, *result.messages], result


async def build_context(
    history, *, system_prompt, tools, version, work=None, expert=None
):
    """Project checkpoint state into a disposable model input.

    Both roles: static instructions and tool schemas are charged every call.
    Supervisor: user turn + request-local memory, ledger and remaining budget.
    Expert: assignment and selected references + this dispatch's tool pairs.
    Only the graph merge step writes durable research progress.
    """
    settings = get_settings()
    version = version or settings.context_strategy
    if version == "v5":
        from app.agent.graph import research

        if work is not None:
            history = await asyncio.to_thread(
                research.model_view,
                history,
                work,
                settings.research_max_calls,
                settings.context_soft_tokens,
                semantic=settings.vector_backend == "qdrant",
            )
            system_prompt += research.GUIDANCE
        elif expert:
            system_prompt += research.EXPERT_GUIDANCE
    return await compress_for_model(
        history,
        system_prompt=system_prompt,
        tools=tools,
        version=version,
        expert=expert,
    )
