"""Agent 组装入口。

两个后端并存，默认走 LangGraph 原生实现：

- `langgraph`（默认）：`app/agent/graph/` 里的主图 + 子图，逻辑全部可见；
- `deepagents`（legacy）：原来的 `create_deep_agent(...)` 封装，保留用于对照。

对外接口不变：`get_main_agent()` 返回一个带 `.astream(input, config)` 的可执行对象，
所以 `run_deep_agent` / API 层 / smoke test 都不需要改。
"""

from __future__ import annotations

import logging
from typing import Any

from langgraph.checkpoint.memory import InMemorySaver

from app.agent.context.manager import build_context_middleware
from app.agent.graph.subagents import build_subagent
from app.agent.graph.supervisor import build_supervisor_graph
from app.agent.llm import model
from app.agent.subagents.builder import build_subagents
from app.config import get_settings
from app.prompts.registry import get_prompt_set
from app.tools.markdown_tools import generate_markdown
from app.tools.pdf_tools import convert_md_to_pdf
from app.tools.upload_file_read_tool import read_file_content

logger = logging.getLogger(__name__)

MAIN_TOOLS = [generate_markdown, convert_md_to_pdf, read_file_content]

_checkpointer: Any = None


async def get_checkpointer():
    """SQLite checkpointer：进程重启后同一 thread_id 仍可恢复。

    `astream` 走异步路径，LangGraph 要求异步 checkpointer，因此用
    `AsyncSqliteSaver` + `aiosqlite`。它必须在事件循环里创建，所以这里做成 async，
    并在首次任务前调用，而不是在模块 import 时创建。
    """
    global _checkpointer
    if _checkpointer is not None:
        return _checkpointer

    settings = get_settings()
    if settings.checkpoint_backend == "sqlite":
        try:
            import aiosqlite
            from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

            settings.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            conn = aiosqlite.connect(str(settings.checkpoint_path))
            saver = AsyncSqliteSaver(conn)
            await saver.setup()
            logger.info("使用 AsyncSqliteSaver: %s", settings.checkpoint_path)
            _checkpointer = saver
            return saver
        except Exception as exc:  # noqa: BLE001
            logger.warning("SQLite checkpointer 初始化失败，回退内存：%s", exc)

    _checkpointer = InMemorySaver()
    return _checkpointer


async def ensure_checkpointer_ready() -> None:
    """兼容旧调用：确保 checkpointer 已创建并建表。"""
    await get_checkpointer()


async def close_checkpointer() -> None:
    """脚本退出时关闭 aiosqlite 线程，避免进程挂住。"""
    global _checkpointer
    if _checkpointer is None:
        return
    conn = getattr(_checkpointer, "conn", None)
    if conn is not None and hasattr(conn, "close"):
        try:
            await conn.close()
        except Exception:
            pass
    _checkpointer = None
    _AGENT_CACHE.clear()


def _build_langgraph_agent(
    prompt_set: Any,
    *,
    checkpointer: Any,
    name: str,
    context_version: str,
) -> Any:
    """组装 LangGraph 主图：先把每个子智能体编译成子图，再交给 supervisor。"""
    settings = get_settings()
    # 子图是否独立落 checkpoint：开了才能"失败续跑"，代价是 checkpoint 条数变多
    subagent_checkpointer = checkpointer if settings.subagent_checkpoint_enabled else None

    compiled_subagents: dict[str, Any] = {}
    for spec in build_subagents(prompt_set):
        compiled_subagents[spec["name"]] = build_subagent(
            name=spec["name"],
            description=spec["description"],
            system_prompt=spec["system_prompt"],
            tools=spec["tools"],
            model=model,
            checkpointer=subagent_checkpointer,
            context_version=context_version,
        )
    return build_supervisor_graph(
        prompt_set=prompt_set,
        subagents=compiled_subagents,
        tools=MAIN_TOOLS,
        model=model,
        checkpointer=checkpointer,
        name=name,
        context_version=context_version,
    )


def _build_deepagents_agent(
    prompt_set: Any,
    *,
    context_strategy: str,
    checkpointer: Any,
    name: str,
) -> Any:
    """legacy：DeepAgents 封装，保留用于对照实验。"""
    from deepagents import create_deep_agent

    middleware = []
    if context_strategy != "off":
        middleware.append(build_context_middleware(context_strategy))

    return create_deep_agent(
        model=model,
        system_prompt=prompt_set.main_system_prompt,
        tools=MAIN_TOOLS,
        middleware=middleware,
        checkpointer=checkpointer,
        subagents=build_subagents(prompt_set),
        name=name,
    )


def build_agent(
    agent_version: str | None = None,
    prompt_version: str | None = None,
    context_strategy: str | None = None,
    *,
    checkpointer: Any | None = None,
    backend: str | None = None,
) -> Any:
    settings = get_settings()
    agent_version = (agent_version or settings.agent_version).lower()
    prompt_version = (prompt_version or settings.prompt_version).lower()
    context_strategy = (context_strategy or settings.context_strategy).lower()
    backend = (backend or settings.agent_backend).lower()

    prompt_set = get_prompt_set(prompt_version)
    name = f"deepresearch-{agent_version}-{prompt_set.version}-ctx{context_strategy}-{backend}"
    checkpointer = checkpointer or InMemorySaver()

    if backend == "deepagents":
        if context_strategy in ("v4", "v5"):
            raise ValueError("v4/v5 上下文策略需要 LangGraph 后端")
        agent = _build_deepagents_agent(
            prompt_set,
            context_strategy=context_strategy,
            checkpointer=checkpointer,
            name=name,
        )
    else:
        agent = _build_langgraph_agent(
            prompt_set,
            checkpointer=checkpointer,
            context_version=context_strategy,
            name=name,
        )

    logger.info(
        "Agent 已组装：backend=%s agent=%s prompt=%s context=%s",
        backend,
        agent_version,
        prompt_set.version,
        context_strategy,
    )
    return agent


_AGENT_CACHE: dict[tuple[str, str, str, str], Any] = {}


async def get_main_agent(
    agent_version: str | None = None,
    prompt_version: str | None = None,
    context_strategy: str | None = None,
) -> Any:
    """异步获取 Agent 单例：先创建 checkpointer，再组装。"""
    settings = get_settings()
    key = (
        (agent_version or settings.agent_version).lower(),
        (prompt_version or settings.prompt_version).lower(),
        (context_strategy or settings.context_strategy).lower(),
        (settings.agent_backend or "langgraph").lower(),
    )
    if key not in _AGENT_CACHE:
        checkpointer = await get_checkpointer()
        _AGENT_CACHE[key] = build_agent(
            key[0],
            key[1],
            key[2],
            checkpointer=checkpointer,
            backend=key[3],
        )
    return _AGENT_CACHE[key]
