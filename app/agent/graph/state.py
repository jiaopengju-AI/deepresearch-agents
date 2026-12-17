"""LangGraph 状态定义。

`messages` 用 `add_messages` 作为 reducer：节点返回 `{"messages": [msg]}` 时是**追加**，
并且会按 message id 去重，而不是覆盖整个列表。
"""

from __future__ import annotations

from typing import Annotated, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages

from app.agent.graph.research import ResearchState


class AgentState(TypedDict, total=False):
    """主图与子图共用的最小状态。

    v5 在主图额外保存任务进度和证据索引。工作目录、thread_id 这类运行时信息走 ContextVar，
    避免状态在 checkpoint 里膨胀，也避免多会话串台。
    """

    owner: str
    task_memory: str
    research: ResearchState
    messages: Annotated[list[AnyMessage], add_messages]
