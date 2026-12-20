"""
主智能体组装与异步执行模块

负责组装 LangGraph 主图（supervisor + 三个子图）并执行一次任务，
并提供 run_deep_agent 作为后续 API 层调用的统一入口。运行时还会为每个
session_id 创建独立工作目录，并把工具调用、子智能体调用和最终结果推送给前端。
"""

import asyncio
import shutil
from pathlib import Path

# ---------------------------------------------------------------------------
# [v0 原实现保留] 原项目在模块顶层直接组装 DeepAgent：
#
# from deepagents import create_deep_agent
# from langgraph.checkpoint.memory import InMemorySaver
#
# from app.agent.llm import model
# from app.agent.prompts import main_agent_content
# from app.agent.subagents.database_query_agent import database_query_agent
# from app.agent.subagents.knowledge_base_agent import knowledge_base_agent
# from app.agent.subagents.network_search_agent import network_search_agent
# from app.tools.markdown_tools import generate_markdown
# from app.tools.pdf_tools import convert_md_to_pdf
# from app.tools.upload_file_read_tool import read_file_content
#
# main_agent = create_deep_agent(
#     model=model,
#     system_prompt=main_agent_content["system_prompt"],
#     tools=[generate_markdown, convert_md_to_pdf, read_file_content],
#     checkpointer=InMemorySaver(),
#     subagents=[database_query_agent, network_search_agent, knowledge_base_agent],
# )
#
# v2 起把“组装”抽到 app/agent/builder.py：
# - 按 AGENT_VERSION / PROMPT_VERSION 选择 v1/v2 子智能体与提示词；
# - 默认 SQLite checkpointer，进程重启后同一 thread_id 仍可恢复；
# - 后续上下文/记忆中间件也在这里挂载，避免 main_agent.py 继续膨胀。
# ---------------------------------------------------------------------------
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.types import Command

from app.agent.builder import ensure_checkpointer_ready, get_main_agent
from app.api.context import (
    reset_session_context,
    set_session_context,
    set_thread_context,
)
from app.api.monitor import monitor
from app.config import get_settings
from app.observability.tracer import (
    JsonlTracer,
    reset_current_tracer,
    set_current_tracer,
)

# 注意：Agent 在首次任务时通过 get_main_agent() 异步组装，
# 因为 AsyncSqliteSaver 必须在事件循环内创建。

# 当前文件位于 app/agent/main_agent.py，parents[1] 即 app 目录
project_root_path = Path(__file__).parents[1].resolve()


def _file_versions(folder):
    versions = {}
    for path in folder.iterdir():
        try:
            if path.is_file():
                versions[path.name] = path.stat().st_mtime_ns
        except FileNotFoundError:
            continue
    return versions


async def run_deep_agent(
    task_query,
    session_id,
    user_id: str = "default_user",
    resume=None,
):
    """
    异步流式执行主智能体

    API 层会为每次任务传入用户问题和 session_id。本函数负责准备会话目录、
    复制上传文件、写入 ContextVar，并在流式执行过程中把关键事件上报给前端。
    :param task_query: 前端提交的原始任务问题
    :param session_id: 当前任务 ID，同时用于 thread_id、输出目录和 WebSocket 定向推送
    :param user_id: 长期记忆的归属用户；demo 默认 default_user
    :param resume: 审批结果。传入时表示"从 interrupt 处恢复"，此时不重新组装用户消息
    """
    print(f"[MainAgent] 开始执行会话，session_id={session_id}, user_id={user_id}")

    # AsyncSqliteSaver 需要先建表；幂等，失败时降级为警告
    await ensure_checkpointer_ready()
    agent = await get_main_agent()

    # 每个会话独立使用 output/session_{session_id}，避免不同用户的产物互相覆盖
    session_dir = project_root_path / "output" / f"session_{session_id}"
    session_dir.mkdir(parents=True, exist_ok=True)

    # 前端和工具使用绝对路径；提示词里只给模型相对路径，降低模型误用系统绝对路径的概率
    session_dir_str = str(session_dir).replace("\\", "/")
    relative_session_dir_str = str(session_dir.relative_to(project_root_path)).replace(
        "\\", "/"
    )

    # 上传文件先落在 updated/session_{session_id}，执行前复制到本次 output 工作目录
    # 这样读文件工具和生成文件工具都只需要围绕同一个 session_dir 工作
    updated_dir_path = project_root_path / "updated" / f"session_{session_id}"
    updated_info_prompt = ""
    uploaded_names: set[str] = set()
    if updated_dir_path.exists():
        files = [f.name for f in updated_dir_path.iterdir() if f.is_file()]
        if files:
            uploaded_names = set(files)
            for filename in files:
                # copy2 会保留上传文件的修改时间、权限等元数据，便于后续排查文件来源
                shutil.copy2(updated_dir_path / filename, session_dir / filename)

            # 把上传文件列表注入用户消息，提醒模型先调用 read_file_content 获取附件内容
            updated_info_prompt = (
                "\n    [已上传文件] 已加载到工作目录:\n"
                + "\n".join([f"    - {f}" for f in files])
                + "\n    请优先使用工具（read_file_content）读取并参考这些文件。"
            )

    # ContextVar 让深层工具无需显式传参，也能拿到当前会话目录和 WebSocket thread_id
    session_dir_token = set_session_context(session_dir_str)
    session_id_token = set_thread_context(session_id)

    # 每个任务一份 JSONL trace，monitor 事件会自动写入
    tracer = JsonlTracer.start(
        session_id,
        thread_id=session_id,
        query=task_query,
        meta={"user_id": user_id, "session_dir": session_dir_str},
    )
    trace_token = set_current_tracer(tracer)

    # 前端拿到工作目录后，可以展示本次任务生成的 Markdown/PDF 等产物
    monitor.report_session_dir(session_dir_str)

    # 长期记忆：任务开始前按 query 检索，注入到用户消息的 <memory> 段。
    # v1 只读同 thread 的会话缓冲，v2 读 episodic，v3/v4 读取四类记忆。
    memory_strategy = None
    memory_context = ""
    if task_query:
        try:
            from app.agent.memory.factory import get_memory_strategy

            memory_strategy = get_memory_strategy()
            if resume is None:
                memory_context = await asyncio.to_thread(
                    memory_strategy.read_for_task, user_id, session_id, task_query
                )
            if memory_context:
                monitor._emit(
                    "memory_read",
                    f"注入长期记忆 {len(memory_context)} 字符",
                    {
                        "user_id": user_id,
                        "chars": len(memory_context),
                        "preview": memory_context[:200],
                    },
                )
        except Exception as exc:  # noqa: BLE001
            print(f"[Memory] 初始化/读取失败，忽略：{exc}")

    # checkpointer 依赖 thread_id 区分会话记忆；同一 session_id 会复用同一条执行上下文。
    # recursion_limit 是 LangGraph 的步数上限，防止模型在工具之间来回打转。
    config = {
        "configurable": {"thread_id": session_id},
        "recursion_limit": 60,
    }

    # 工作环境指令是运行时动态补充的，约束模型只在当前会话目录读写文件
    path_instruction = f"""
    【工作环境指令】
    工作目录: {relative_session_dir_str}
    {updated_info_prompt}

    规则：
    1. 新生成文件必须保存到工作目录：'{relative_session_dir_str}/filename'
    2. 读取已上传的文件时，请直接将文件名（例如：'开篇.txt'）作为 filename 参数传入（read_file_content）读取工具，不要带上任何目录前缀。
    3. 使用相对路径，禁止使用绝对路径
    4. 若存在上传文件，请先分析内容
    """

    if resume is None:
        user_content = task_query + path_instruction
        separate_memory = get_settings().context_strategy == "v5"
        if memory_context and not separate_memory:
            user_content = f"{memory_context}\n\n[当前任务]\n{user_content}"
        graph_input = {"messages": [HumanMessage(content=user_content)]}
        if separate_memory:
            graph_input.update(owner=user_id, task_memory=memory_context)
    else:
        # 从挂起点恢复：输入是一个 Command，而不是新消息
        graph_input = Command(resume=resume)

    research = None
    # Count files produced by this run, excluding prior outputs in a reused session.
    scoped = getattr(memory_strategy, "name", "") == "v5_scoped"
    final_answer = ""
    interrupted = False
    artifacts: list[str] = []
    status = "running"
    try:
        previous_files = _file_versions(session_dir) if scoped else {}
        # astream 的每个 chunk 形如 {"节点名": {"messages": [...]}}。
        # LangGraph 原生图里节点是 supervisor / tools；DeepAgents 后端则是 model / tools。
        # 这里不依赖具体节点名，只看「最新一条 AIMessage」的语义，两个后端都能用。
        async for chunk in agent.astream(graph_input, config=config):
            for node_name, state in chunk.items():
                if node_name == "__interrupt__":
                    # HITL：图在这里暂停，进程可以退出；审批后带同一个 thread_id 恢复
                    interrupted = True
                    payload = {}
                    try:
                        payload = getattr(state[0], "value", {}) or {}
                    except Exception:  # noqa: BLE001
                        payload = {}
                    monitor._emit(
                        "approval_required",
                        "任务已暂停，等待人工确认",
                        {"payload": payload},
                    )
                    continue
                if isinstance(state, dict) and state.get("research"):
                    research = state["research"]
                if not state or "messages" not in state:
                    continue
                messages = state.get("messages") or []
                if not isinstance(messages, list) or not messages:
                    continue
                last_msg = messages[-1]
                if not isinstance(last_msg, AIMessage):
                    continue

                tool_calls = getattr(last_msg, "tool_calls", None) or []
                if tool_calls:
                    # 子智能体在协议上就是一次名为 task 的工具调用：
                    # 主图在 tools 节点里按 subagent_type 分派给对应子图。
                    for tool_call in tool_calls:
                        if tool_call.get("name") != "task":
                            continue
                        args = tool_call.get("args") or {}
                        monitor.report_assistant(
                            args.get("subagent_type", "unknown"),
                            {"description": args.get("description", "")},
                        )
                    continue

                text = last_msg.content if isinstance(last_msg.content, str) else ""
                if text.strip():
                    # 模型这一轮没有再调工具，且给出了文本 —— 视为最终结果
                    final_answer = text
                    print(f"主智能体执行结果，最终结果：{text[:100]}")
                    monitor.report_task_result(text)

        # 任务结束后写记忆：v1 存会话；v2 存 episodic；v3 抽多类型并去重/冲突。
        # 注意：写记忆可能调用 LLM，失败不能影响任务结果。
        artifacts = [
            path.name
            for path in session_dir.iterdir()
            if path.is_file() and path.name not in uploaded_names
        ]
        if interrupted:
            status = "waiting_approval"
        elif final_answer:
            status = "success"
        else:
            status = "empty"
        if status == "success" and memory_strategy is not None:
            try:
                extra = {}
                outputs = artifacts
                if scoped:
                    extra["research"] = research
                    current = _file_versions(session_dir)
                    outputs = [
                        name for name in artifacts
                        if name in current and previous_files.get(name) != current[name]
                    ]
                stored = await asyncio.to_thread(
                    memory_strategy.write_from_task,
                    user_id,
                    session_id,
                    task_query=task_query,
                    final_answer=final_answer,
                    artifacts=outputs,
                    transcript="",
                    **extra,
                )
                stored_count = len(stored) if stored else 0
                monitor._emit(
                    "memory_write",
                    f"写入 {stored_count} 条记忆",
                    {
                        "user_id": user_id,
                        "count": stored_count,
                        "items": [
                            {"id": item.id, "type": item.type.value, "content": item.content}
                            for item in (stored or [])
                        ],
                    },
                )
            except Exception as exc:  # noqa: BLE001
                print(f"[Memory] 写入失败，忽略：{exc}")

    except asyncio.CancelledError:
        status = "cancelled"
        monitor.report_task_cancelled()
        raise
    except Exception as e:
        status = "error"
        # 异步执行异常也走 monitor，保证前端能收到明确错误事件
        monitor._emit("error", f"执行主智能发生异常信息：{str(e)}")
    finally:
        tracer.finish(
            status,
            final_answer_chars=len(final_answer),
            artifacts=artifacts,
        )
        reset_current_tracer(trace_token)
        # 任务结束后恢复 ContextVar，避免后续请求复用到本次会话目录或 thread_id
        reset_session_context(session_dir_token, session_id_token)

    return status


if __name__ == "__main__":
    import asyncio

    from app.agent.builder import close_checkpointer

    async def _main() -> None:
        await run_deep_agent(
            "从网络查询机器人信息，并生成Markdown文件",
            "test_session_001",
        )
        # 脚本模式必须关闭 aiosqlite 连接，否则进程不会退出
        await close_checkpointer()

    asyncio.run(_main())
