"""子智能体：一个独立的 LangGraph 子图（带自己的 checkpoint）。

结构还是最经典的 tool-call loop：

    START -> model --有 tool_calls--> tools -> model -> ... -> END

和上一版相比多了两件事：
1. 子图可以挂 checkpointer，thread_id 由父图按 `{会话}:sub:{call_id}` 生成；
   失败重试时用 `ainvoke(None)` 从断点续跑，而不是把整段任务重放一遍。
2. 重试次数、步数上限都走配置，不写死。
"""

from __future__ import annotations

import logging
from typing import Any

from langchain_core.messages import AIMessage, AnyMessage
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from app.agent.context.hooks import compress_for_model
from app.agent.context.strategies.v4_evidence import raw_observations
from app.agent.graph.state import AgentState
from app.agent.model_budget import invoke_model
from app.config import get_settings

logger = logging.getLogger(__name__)


def bind_tools(model: Any, tools: list[Any]) -> Any:
    """给模型绑定工具；测试用的假模型没有 bind_tools 时原样返回。"""
    if not tools:
        return model
    binder = getattr(model, "bind_tools", None)
    if not callable(binder):
        return model
    try:
        return binder(tools)
    except NotImplementedError:
        # 测试用的 FakeChatModel 不实现工具绑定；生产模型不会走到这里
        return model


def collect_text(message: AnyMessage) -> str:
    """从 AIMessage 里取出文本（兼容 content 为 list 的 provider）。"""
    content = getattr(message, "content", "")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and item.get("type") in {"text", "output_text"}:
                parts.append(str(item.get("text", "")))
        return "\n".join(p for p in parts if p).strip()
    return str(content).strip()


def last_ai_text(messages: list[AnyMessage]) -> str:
    for message in reversed(messages):
        if isinstance(message, AIMessage):
            text = collect_text(message)
            if text:
                return text
    return ""


def build_subagent(
    *,
    name: str,
    description: str,
    system_prompt: str,
    tools: list[Any],
    model: Any,
    checkpointer: Any | None = None,
    context_version: str | None = None,
) -> Any:
    """编译一个子智能体子图。

    :param checkpointer: 传入后，子图会按 thread_id 存快照，支持失败续跑
    """
    tool_node = ToolNode(tools, handle_tool_errors=True)
    llm = bind_tools(model, tools)

    async def call_model(state: AgentState):
        messages, _ = await compress_for_model(
            state.get("messages", []), system_prompt=system_prompt,
            tools=tools, version=context_version,
        )
        response = await invoke_model(llm, messages)
        return {"messages": [response]}

    graph = StateGraph(AgentState)
    graph.add_node("model", call_model)
    graph.add_node("tools", tool_node)
    graph.add_edge(START, "model")
    graph.add_conditional_edges("model", tools_condition)
    graph.add_edge("tools", "model")
    return graph.compile(name=name, checkpointer=checkpointer)


async def run_subagent(
    compiled: Any,
    description: str,
    *,
    thread_id: str,
    recursion_limit: int | None = None,
    max_attempts: int | None = None,
    observations: dict[str, str] | None = None,
) -> str:
    """跑一次子智能体，只返回它的最终文本结论。

    失败重试策略：
    - 有 checkpointer：第二次用 `ainvoke(None)` 从断点续跑，已经执行过的工具不会重跑；
    - 没有 checkpointer：退化成整段重试（会把同一条用户消息再追加一次）。
    """
    settings = get_settings()
    limit = recursion_limit or settings.subagent_recursion_limit
    attempts = max(1, max_attempts or settings.subagent_max_attempts)
    config = {
        "configurable": {"thread_id": thread_id},
        "recursion_limit": limit,
    }
    has_checkpointer = bool(getattr(compiled, "checkpointer", None))

    last_exc: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            if attempt == 1 or not has_checkpointer:
                payload: Any = {"messages": [{"role": "user", "content": description}]}
            else:
                payload = None  # 从 checkpoint 续跑
            result = await compiled.ainvoke(payload, config=config)
            messages = result.get("messages", [])
            if observations is not None:
                observations.update(raw_observations(messages))
            text = last_ai_text(messages)
            return text or "（子智能体没有返回文本结论）"
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            logger.warning(
                "子智能体 %s 第 %d/%d 次执行失败：%s", thread_id, attempt, attempts, exc
            )

    raise RuntimeError(f"子智能体 {thread_id} 连续 {attempts} 次失败：{last_exc}")
