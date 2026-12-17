"""Offline v5 regressions at graph, memory and retrieval entry points."""

import json
from types import SimpleNamespace

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from app.agent.context.hooks import compress_for_model
from app.agent.graph.supervisor import build_supervisor_graph
from app.agent.memory.manager import MemoryManager
from app.agent.memory.store import InMemoryMemoryStore
from app.agent.memory.strategies.v5_scoped import ScopedMemoryStrategy
from app.config import get_settings
from app.rag.adaptive import search_with_evidence_check
from app.rag.types import Chunk, RetrievalHit


class Expert:
    def __init__(self, title):
        self.title = title
        self.calls = 0

    async def ainvoke(self, payload, config):
        self.calls += 1
        self.briefing = payload["messages"][0]["content"]
        hit = {
            "title": self.title,
            "page": 3,
            "text": "原始数据",
            "chunk_id": "c1",
            "citation_id": "S1",
        }
        return {
            "messages": [
                ToolMessage(
                    content=json.dumps({"results": [hit]}, ensure_ascii=False),
                    tool_call_id="local",
                ),
                AIMessage(content="简短结论"),
            ]
        }


def call(key, name="task", **kwargs):
    return {"id": key, "name": name, "args": kwargs, "type": "tool_call"}


def ask(key, name="A"):
    return call(key, subagent_type=name, description="查增长率")


def actions(*calls):
    return AIMessage(content="", tool_calls=list(calls))


def graph(responses, experts, tools=()):
    return build_supervisor_graph(
        model=GenericFakeChatModel(messages=iter(responses)),
        tools=list(tools),
        prompt_set=SimpleNamespace(main_system_prompt="研究"),
        subagents=experts,
        checkpointer=InMemorySaver(),
        context_version="v5",
    )


CONFIG = {"configurable": {"thread_id": "research"}}


async def test_parallel_index_lookup_and_new_request_isolation():
    a, b = Expert("报告A"), Expert("报告B")
    agent = graph(
        [
            actions(ask("a"), ask("b", "B")),
            actions(call("read", "read_evidence", evidence_id="E002")),
            AIMessage(content="完成 [E002]"),
            actions(call("stale", "read_evidence", evidence_id="E002")),
            AIMessage(content="缺失"),
        ],
        {"A": a, "B": b},
    )
    result = await agent.ainvoke({"messages": [HumanMessage(content="比对")]}, CONFIG)
    assert list(result["research"]["evidence"]) == ["E001", "E002"]
    assert "报告B" in result["messages"][-2].text
    assert "原始数据" in result["messages"][-2].text
    result = await agent.ainvoke({"messages": [HumanMessage(content="新任务")]}, CONFIG)
    assert result["research"]["evidence"] == {}
    assert "MISSING_EVIDENCE" in result["messages"][-2].text


async def test_duplicate_and_stall_guard():
    expert = Expert("报告")
    agent = graph(
        [
            actions(ask("a"), ask("dup")),
            actions(ask("b")),
            actions(ask("c")),
            AIMessage(content="仅完成部分查询"),
        ],
        {"A": expert},
    )
    result = await agent.ainvoke({"messages": [HumanMessage(content="查行情")]}, CONFIG)
    assert expert.calls == 1
    assert result["research"]["phase"] == "partial"
    assert result["research"]["tasks"]["dup"]["status"] == "error"


async def test_approval_resumes_same_research(monkeypatch):
    written = []

    @tool
    def save_report(text: str) -> str:
        """保存报告。"""
        written.append(text)
        return "ok"

    monkeypatch.setattr(get_settings(), "enable_hitl", True)
    monkeypatch.setattr(
        "app.agent.graph.supervisor._needs_approval", lambda n: n == "save_report"
    )
    expert = Expert("报告")
    agent = graph(
        [
            actions(ask("a")),
            actions(call("save", "save_report", text="报告")),
            AIMessage(content="完成"),
        ],
        {"A": expert},
        [save_report],
    )
    paused = await agent.ainvoke({"messages": [HumanMessage(content="写报告")]}, CONFIG)
    assert not written and paused["research"]["evidence"]
    done = await agent.ainvoke(Command(resume={"approved": True}), CONFIG)
    assert written == ["报告"] and expert.calls == 1
    assert done["research"]["evidence"] == paused["research"]["evidence"]


async def test_soft_limit_can_expand_for_current_request(monkeypatch):
    monkeypatch.setattr(get_settings(), "context_soft_tokens", 10)
    request = HumanMessage(content="本次仅查华东。" * 80)
    messages, _ = await compress_for_model(
        [request], version="v5", system_prompt="研究"
    )
    assert messages[-1].text == request.text


def test_scoped_memory_override_revoke_and_isolation():
    memory = ScopedMemoryStrategy(MemoryManager(store=InMemoryMemoryStore()))

    def write(query):
        memory.write_from_task("u", "t", task_query=query, final_answer="以后改用英文")

    write("以后都用表格，这次用要点")
    assert "表格" in memory.read_for_task("u", "next", "查询销售")
    assert "表格" not in memory.read_for_task("u", "next", "这次用要点")
    assert not memory.read_for_task("v", "next", "查询销售")
    write("以后使用纯文本")
    assert "表格" not in memory.read_for_task("u", "next", "查询销售")
    write("取消纯文本偏好")
    assert not memory.read_for_task("u", "next", "查询销售")


def test_followup_keeps_only_source_for_other_requirement(monkeypatch):
    monkeypatch.setattr("app.rag.adaptive._requirements", lambda _: ["alpha", "beta"])
    monkeypatch.setattr("app.rag.adaptive._terms", lambda s: {s})

    def page(name):
        return RetrievalHit(Chunk(name, name, name, {}), 1, "test")

    def search(query):
        return [page("noise"), page("alpha")] if query == "both" else [page("beta")]

    trace = search_with_evidence_check("both", search, top_k=2, preserve_coverage=True)
    assert [hit.chunk.text for hit in trace.hits] == ["alpha", "beta"]


async def test_dependencies_need_committed_evidence():
    a, b = Expert("前序报告"), Expert("后续报告")
    followup = ask("b", "B")
    followup["args"].update(
        depends_on=["E001"], constraints=["华东"], required_evidence=["销售额"]
    )
    agent = graph(
        [
            actions(ask("a"), followup),
            actions({**followup, "id": "retry"}),
            AIMessage(content="汇总"),
        ],
        {"A": a, "B": b},
    )
    result = await agent.ainvoke({"messages": [HumanMessage(content="研究")]}, CONFIG)
    assert b.calls == 1
    assert "华东" in b.briefing and "前序报告" in b.briefing
    assert "DEPENDENCY_MISSING" in result["research"]["tasks"]["b"]["result"]
    assert result["research"]["tasks"]["retry"]["depends_on"] == ["E001"]


async def test_expert_timeout_keeps_sibling(monkeypatch):
    import asyncio

    class Slow:
        async def ainvoke(self, *args, **kwargs):
            await asyncio.sleep(5)

    monkeypatch.setattr(get_settings(), "research_timeout_seconds", 0.1)
    agent = graph(
        [actions(ask("a"), ask("b", "B")), AIMessage(content="部分结果")],
        {"A": Expert("报告"), "B": Slow()},
    )
    result = await agent.ainvoke({"messages": [HumanMessage(content="研究")]}, CONFIG)
    assert "TIMEOUT" in result["research"]["tasks"]["b"]["result"]
    assert result["research"]["tasks"]["a"]["refs"] == ["E001"]


async def test_budget_limits_parallel_batch(monkeypatch):
    monkeypatch.setattr(get_settings(), "research_max_calls", 1)
    a, b = Expert("A"), Expert("B")
    agent = graph(
        [actions(ask("a"), ask("b", "B")), AIMessage(content="预算已用完")],
        {"A": a, "B": b},
    )
    result = await agent.ainvoke({"messages": [HumanMessage(content="研究")]}, CONFIG)
    assert (a.calls, b.calls) == (1, 0)
    assert "LIMIT" in result["research"]["tasks"]["b"]["result"]
    assert result["research"]["phase"] == "partial"


def test_v5_factory_without_vector_model(monkeypatch, tmp_path):
    from app.agent.memory.factory import get_memory_strategy

    monkeypatch.setattr(get_settings(), "memory_db_path", tmp_path / "test.db")
    monkeypatch.setattr(get_settings(), "local_embedding_dir", tmp_path / "missing")
    get_memory_strategy.cache_clear()
    memory = get_memory_strategy("v5")
    try:
        memory.write_from_task(
            "u", "t", task_query="以后都使用中文", final_answer="好的"
        )
        assert "中文" in memory.read_for_task("u", "t2", "查销量")
        assert "中文" not in memory.read_for_task("u", "t2", "本次用英文")
    finally:
        memory.close()
        get_memory_strategy.cache_clear()
