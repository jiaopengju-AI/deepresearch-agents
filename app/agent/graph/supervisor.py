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
from pydantic import ValidationError

from app.agent.context.hooks import compress_for_model
from app.agent.context.strategies.v4_evidence import ARTIFACT_KEY
from app.agent.graph import research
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
    settings = get_settings()
    v5 = (context_version or settings.context_strategy) == "v5"
    if v5:
        task_tool.args_schema = research.Assignment
        model_tools.extend([research.read_evidence,research.search_evidence])
    llm = bind_tools(model, model_tools)
    tools_by_name = {getattr(t, "name", ""): t for t in tools}

    async def supervisor_node(state: AgentState):
        history = state.get("messages", [])
        prompt = prompt_set.main_system_prompt
        finish = False
        if v5:
            work = research.workspace(state)
            finish = work["calls"] >= settings.research_max_calls or work["stalled"] >= 2
            if finish:
                work = {**work, "phase": "partial"}
            history = research.model_view(
                history, work, settings.research_max_calls, settings.context_soft_tokens
            )
            prompt += research.GUIDANCE
            if finish:
                prompt += "当前已停止取证。只给出阶段性结论，逐项说明缺失依据。"
        messages, _ = await compress_for_model(
            history, system_prompt=prompt, tools=[] if finish else model_tools,
            version=context_version,
        )
        response = await invoke_model(model if finish else llm, messages)
        if not v5:
            return {"messages": [response]}
        if finish and response.tool_calls:
            response = AIMessage(content="取证已停止，当前证据不足以完成研究。")
        if not response.tool_calls and not finish:
            unresolved = any(
                item["status"] != "returned" and not any(
                    other["status"] == "returned" and other["objective"] == item["objective"]
                    and other["target"] == item["target"]
                    for other in work["tasks"].values()
                )
                for item in work["tasks"].values()
            )
            work = {**work, "phase": "partial" if unresolved else "answered"}
        return {"messages": [response], "research": work}

    async def _run_call(call: dict, decisions: dict[str, dict], request_id: str = "") -> ToolMessage:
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
            if request_id:
                parent = f"{parent}:{request_id}"
            sub_thread = f"{parent}:sub:{call_id}"
            version = context_version or settings.context_strategy
            observations = {} if version in ("v4", "v5") else None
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

        if v5:
            from copy import deepcopy
            work = deepcopy(state["research"])
            evidence_lock = asyncio.Lock()
            seen = set()
            seen_ids = set(work["tasks"])
            blocked = {}
            for i, call in enumerate(calls):
                signature = research.signature(call)
                if work["calls"] + i >= settings.research_max_calls:
                    blocked[i] = _error_message(call, "LIMIT", "调用预算耗尽")
                elif call["id"] in seen_ids or signature in seen or research.repeated(work, call):
                    blocked[i] = _error_message(call, "REPEATED", "已请求相同操作，请复用结果")
                seen.add(signature)
                seen_ids.add(call["id"])

        # 先集中审批，再统一执行：
        # interrupt() 会让整个节点从头重跑，所以"审批"必须发生在任何副作用之前。
        pending = [
            c for i, c in enumerate(calls)
            if (not v5 or i not in blocked) and _needs_approval(str(c.get("name", "")))
        ]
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

        if not v5:
            messages = await asyncio.gather(*(_run_call(c, decisions) for c in calls))
            return {"messages": list(messages)}

        async def dispatch(i, call):
            if i in blocked:
                return blocked[i]
            if _needs_approval(call["name"]) and not decisions.get(call["id"], {}).get("approved"):
                return _error_message(call, "APPROVAL_REJECTED", "该操作未获批准")
            if call["name"] == "search_evidence":
                from app.retrieval.evidence import search

                query = str(call["args"].get("query", ""))
                async with evidence_lock:
                    documents = {
                        ref: text for ref in work["evidence"]
                        if (text := research.lookup(state["messages"], work, ref))
                    }
                    matches = await asyncio.to_thread(search, work, documents, query)
                if not matches:
                    return _error_message(call, "NO_MATCH", "任务内没有匹配资料")
                return ToolMessage(content=json.dumps(matches,ensure_ascii=False),
                                   tool_call_id=call["id"],name=call["name"])
            if call["name"] == "read_evidence":
                ref = str(call["args"].get("evidence_id", ""))
                text = research.lookup(state["messages"], work, ref)
                if text is None:
                    return _error_message(call, "MISSING_EVIDENCE", "当前任务没有该证据")
                return ToolMessage(content=text, tool_call_id=call["id"], name=call["name"])
            if call["name"] == TASK_TOOL_NAME:
                try:
                    assignment = research.Assignment.model_validate(call["args"])
                except ValidationError:
                    return _error_message(call, "BAD_ASSIGNMENT", "检查专家、任务描述与证据列表")
                missing = [ref for ref in assignment.depends_on if ref not in work["evidence"]]
                if missing:
                    return _error_message(call, "DEPENDENCY_MISSING", "请先获取证据：" + ", ".join(missing))
                args = {**call["args"], "description": assignment.briefing(work["evidence"])}
                call = {**call, "args": args}
                try:
                    return await asyncio.wait_for(
                        _run_call(call, decisions, work["request_id"]), timeout=settings.research_timeout_seconds
                    )
                except TimeoutError:
                    return _error_message(call, "TIMEOUT", "专家超时，请说明缺口或调整查询")
            return await _run_call(call, decisions)

        replies = await asyncio.gather(*(dispatch(i, c) for i, c in enumerate(calls)))
        for reply in replies:
            if reply.text.startswith("{"):
                try:
                    payload = json.loads(reply.text)
                except ValueError:
                    continue
                if isinstance(payload, dict) and payload.get("ok") is False:
                    reply.status = "error"
        return {"messages": list(replies), "research": research.merge_results(work, calls, replies)}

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
