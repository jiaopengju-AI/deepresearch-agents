"""主图（Supervisor）：supervisor -> tools -> supervisor。

这一版在三件事上比"能跑"更靠近生产：

1. **HITL**：写文件之类有副作用的工具，执行前用 `interrupt()` 挂起，等人工批准；
2. **子图独立 checkpoint**：每个 task 调用有自己的 thread_id，失败可续跑；
3. **并发分派**：同一轮的多个 task 用 `asyncio.gather` 并发执行。

说明：`task` 工具的 schema 是真的，函数体是占位——真正分派在 `tools` 节点。
"""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any

from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from app.agent.context.hooks import compress_for_model
from app.agent.context.strategies.v4_evidence import ARTIFACT_KEY
from app.agent.graph.state import AgentState
from app.agent.model_budget import invoke_model
from app.agent.graph.subagents import bind_tools, run_subagent
from app.api.context import get_thread_context
from app.config import get_settings

logger = logging.getLogger(__name__)

TASK_TOOL_NAME = "task"
_PREVIEW_CHARS = 400


def build_task_tool(subagent_names: list[str]) -> Any:
    """生成 `task` 工具的 schema（函数体不会被调用）。"""
    catalog = "、".join(subagent_names)

    @tool(TASK_TOOL_NAME)
    def task(subagent_type: str, description: str) -> str:
        """把子任务派给团队里的专家助手。

        :param subagent_type: 专家名称，必须是团队成员之一
        :param description: 交给专家的自包含任务描述（背景 + 要什么 + 输出格式）
        """
        return "TASK_TOOL_PLACEHOLDER"

    task.description = (
        "把子任务派给团队里的专家助手。适合需要外部资料、内部数据库或私有文档的子问题。\n"
        f"subagent_type 必须是以下之一：{catalog}。\n"
        "description 要自包含：写清背景、要查什么、期望的输出格式。"
    )
    return task


def _error_message(call: dict, code: str, message: str) -> ToolMessage:
    payload = {"ok": False, "error_code": code, "message": message}
    return ToolMessage(
        content=json.dumps(payload, ensure_ascii=False),
        tool_call_id=call.get("id", ""),
        name=call.get("name", "tool"),
    )


def _preview(value: Any) -> Any:
    """审批面板不需要看完整报告，只给摘要，避免把几万字塞进事件里。"""
    if isinstance(value, str):
        return value if len(value) <= _PREVIEW_CHARS else value[:_PREVIEW_CHARS] + "…"
    if isinstance(value, dict):
        return {k: _preview(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_preview(v) for v in value]
    return value


def _needs_approval(tool_name: str) -> bool:
    settings = get_settings()
    if not settings.enable_hitl:
        return False
    return tool_name in settings.approval_required_set


def _parse_decisions(value: Any, pending: list[dict]) -> dict[str, dict]:
    """把 resume 传回来的值整理成 {tool_call_id: {approved, reason}}。

    兼容两种写法：
    - {"decisions": {"call_1": {"approved": true, "reason": "..."}}}
    - {"approved": true, "reason": "..."}（只有一个待审批调用时）
    """
    if not isinstance(value, dict):
        return {}
    raw = value.get("decisions")
    if isinstance(raw, dict):
        return {str(k): v for k, v in raw.items() if isinstance(v, dict)}
    if "approved" in value and len(pending) == 1:
        return {
            pending[0]["id"]: {
                "approved": bool(value.get("approved")),
                "reason": str(value.get("reason", "")),
            }
        }
    return {}


def build_supervisor_graph(
    *,
    prompt_set: Any,
    subagents: dict[str, Any],
    tools: list[Any],
    model: Any,
    checkpointer: Any | None = None,
    name: str = "deepsearch-supervisor",
    context_version: str | None = None,
) -> Any:
    """编译主图。

    :param subagents: {显示名: 已编译子图}，key 就是模型填的 `subagent_type`
    :param tools: 主智能体自己的工具（文件读写/转换），不包含 task
    """
    task_tool = build_task_tool(list(subagents))
    model_tools = [*tools, task_tool]
    llm = bind_tools(model, model_tools)
    tools_by_name = {getattr(t, "name", ""): t for t in tools}

    async def supervisor_node(state: AgentState):
        messages, _ = await compress_for_model(
            state.get("messages", []), system_prompt=prompt_set.main_system_prompt,
            tools=model_tools, version=context_version,
        )
        response = await invoke_model(llm, messages)
        return {"messages": [response]}

    async def _run_call(call: dict, decisions: dict[str, dict]) -> ToolMessage:
        name = str(call.get("name", ""))
        args = call.get("args") or {}
        call_id = call.get("id", "")

        # ① HITL：被拒绝的调用不执行，只回一条结构化错误
        if _needs_approval(name):
            decision = decisions.get(call_id, {})
            if not decision.get("approved"):
                reason = str(decision.get("reason", "用户未批准"))
                return _error_message(call, "APPROVAL_REJECTED", f"该操作未获批准：{reason}")

        # ② 子智能体分派
        if name == TASK_TOOL_NAME:
            target = str(args.get("subagent_type", "")).strip()
            description = str(args.get("description", "")).strip()
            if target not in subagents:
                return _error_message(
                    call,
                    "UNKNOWN_SUBAGENT",
                    f"未知专家 {target!r}，可选：{list(subagents)}",
                )
            if not description:
                return _error_message(call, "EMPTY_DESCRIPTION", "description 不能为空")
            parent = get_thread_context() or "default"
            sub_thread = f"{parent}:sub:{call_id}"
            version = context_version or get_settings().context_strategy
            observations = {} if version == "v4" else None
            try:
                text = await run_subagent(
                    subagents[target], description, thread_id=sub_thread,
                    observations=observations,
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("子智能体 %s 执行失败：%s", target, exc)
                return _error_message(call, "SUBAGENT_ERROR", str(exc))
            return ToolMessage(
                content=text, tool_call_id=call_id, name=TASK_TOOL_NAME,
                artifact={ARTIFACT_KEY: observations} if observations else None,
            )

        # ③ 普通工具
        tool_obj = tools_by_name.get(name)
        if tool_obj is None:
            return _error_message(call, "UNKNOWN_TOOL", f"未知工具：{name}")
        try:
            result = await tool_obj.ainvoke(args)
        except Exception as exc:  # noqa: BLE001
            logger.warning("工具 %s 执行失败：%s", name, exc)
            return _error_message(call, "TOOL_ERROR", str(exc))
        if not isinstance(result, str):
            result = json.dumps(result, ensure_ascii=False, default=str)
        return ToolMessage(content=result, tool_call_id=call_id, name=name)

    async def execute_tools(state: AgentState):
        last = state["messages"][-1]
        calls = list(getattr(last, "tool_calls", []) or [])
        if not calls:
            return {"messages": []}

        # 先集中审批，再统一执行：
        # interrupt() 会让整个节点从头重跑，所以"审批"必须发生在任何副作用之前。
        pending = [c for c in calls if _needs_approval(str(c.get("name", "")))]
        decisions: dict[str, dict] = {}
        if pending:
            payload = {
                "type": "approval_request",
                "thread_id": get_thread_context() or "default",
                "reason": "以下工具会产生副作用（写文件），需要人工确认后执行",
                "calls": [
                    {
                        "id": c.get("id", ""),
                        "name": c.get("name", ""),
                        "args_preview": _preview(c.get("args") or {}),
                    }
                    for c in pending
                ],
            }
            decisions = _parse_decisions(interrupt(payload), pending)

        messages = await asyncio.gather(*(_run_call(c, decisions) for c in calls))
        return {"messages": list(messages)}

    def route(state: AgentState) -> str:
        last = state["messages"][-1]
        if isinstance(last, AIMessage) and getattr(last, "tool_calls", None):
            return "tools"
        return END

    graph = StateGraph(AgentState)
    graph.add_node("supervisor", supervisor_node)
    graph.add_node("tools", execute_tools)
    graph.add_edge(START, "supervisor")
    graph.add_conditional_edges("supervisor", route, {"tools": "tools", END: END})
    graph.add_edge("tools", "supervisor")
    return graph.compile(checkpointer=checkpointer, name=name)
