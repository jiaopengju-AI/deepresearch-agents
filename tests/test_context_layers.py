"""v5 context boundaries, structured handoff and recovery."""

import json
from langchain_core.messages import HumanMessage, ToolMessage
from app.agent.graph import research as r
from app.agent.context.strategies.v4_evidence import ARTIFACT_KEY


def handoff(work, key, quotes, gaps):
    call = {
        "name": "task",
        "id": key,
        "args": {
            "description": "退货上限",
            "constraints": ["华东"],
            "subagent_type": "本地知识库助手",
        },
    }
    payload = json.dumps(
        {"quotes": quotes, "inferences": ["可能与促销有关"], "gaps": gaps},
        ensure_ascii=False,
    )
    reply = ToolMessage(
        content=payload,
        tool_call_id=key,
        artifact={ARTIFACT_KEY: {"test": "华东门店退货上限为46件。"}},
    )
    return r.merge_results(work, [call], [reply])


def test_incremental_handoff_and_recovery():
    messages = [HumanMessage(content="查退货", id="one")]
    original = r.workspace({"messages": messages})
    first = handoff(original, "a", ["上限为46件", "全国上限50件"], ["适用范围"])
    summary = first["tasks"]["a"]["summary"]
    assert summary["excerpts"] == [{"ref": "E001", "quote": "上限为46件"}]
    assert "全国上限50件" in summary["inferences"]
    assert not original["tasks"]
    view = r.model_view(messages, first, 10, 100)[0].text
    assert "适用范围" in view and "上限为46件" in view
    assert messages[0].text == "查退货"
    second = handoff(first, "b", ["华东门店退货上限为46件"], [])
    assert r.open_gaps(first) and not r.open_gaps(second)
    assert second["tasks"]["a"] == first["tasks"]["a"]
    assert len(second["evidence"]) == 1


def test_notes_do_not_leak():
    messages = [HumanMessage(content="查退货", id="one")]
    work = handoff(r.workspace({"messages": messages}), "a", ["上限为46件"], [])
    task = r.Assignment(
        description="退货上限", subagent_type="本地知识库助手", constraints=["华东"]
    )
    assert r.previous_work(work, task)[0]["refs"] == ["E001"]
    for change in [
        {"constraints": ["华北"]},
        {"subagent_type": "网络搜索助手"},
        {"description": "查配送"},
    ]:
        assert not r.previous_work(work, task.model_copy(update=change))
    assert not r.workspace({"messages": messages, "research": work, "owner": "other"})[
        "tasks"
    ]
    assert not r.workspace(
        {"messages": [HumanMessage(content="新请求", id="two")], "research": work}
    )["tasks"]


def test_plain_text_is_not_a_quote():
    result = r.summarize("据说上限46件", {})
    assert result["gaps"] and result["inferences"] and not result["excerpts"]


async def test_expert_budgets_and_legacy(monkeypatch):
    from app.agent.context import hooks
    from types import SimpleNamespace

    limits = []

    class Strategy:
        async def acompress(self, messages, **kwargs):
            limits.append(kwargs["max_tool_tokens"])
            return SimpleNamespace(messages=messages)

    monkeypatch.setattr(hooks, "get_context_strategy", lambda _: Strategy())
    monkeypatch.setattr(hooks.get_settings(), "max_tool_output_tokens", 1000)
    for name, version in [
        ("本地知识库助手", "v5"),
        ("网络搜索助手", "v5"),
        ("数据库查询助手", "v5"),
        ("数据库查询助手", "v4"),
    ]:
        messages, _ = await hooks.build_context(
            [HumanMessage(content="查退货")],
            system_prompt="原提示",
            expert=name,
            tools=[],
            version=version,
        )
        assert ("quotes" in messages[0].text) == (version == "v5")
    assert limits == [1000, 700, 500, 1000]


async def test_graph_gap_and_reuse():
    from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
    from langchain_core.messages import AIMessage
    from langchain_core.tools import tool
    from app.agent.graph.subagents import build_subagent
    from app.agent.graph.supervisor import build_supervisor_graph
    from types import SimpleNamespace

    calls = []

    @tool
    def policy(query: str) -> str:
        """Read one fixture."""
        calls.append(query)
        return "华东退货上限46件"

    expert = build_subagent(
        name="本地知识库助手",
        description="查政策",
        system_prompt="查证",
        tools=[policy],
        context_version="v5",
        model=GenericFakeChatModel(
            messages=iter(
                [
                    AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "id": "lookup",
                                "name": "policy",
                                "args": {"query": "退货"},
                            }
                        ],
                    ),
                    AIMessage(
                        content=json.dumps(
                            {
                                "quotes": ["退货上限46件"],
                                "inferences": [],
                                "gaps": ["生效日期"],
                            },
                            ensure_ascii=False,
                        )
                    ),
                ]
            )
        ),
    )
    args = {"subagent_type": "本地知识库助手", "description": "退货政策"}
    model = GenericFakeChatModel(
        messages=iter(
            [
                AIMessage(
                    content="",
                    tool_calls=[{"id": "first", "name": "task", "args": args}],
                ),
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "again",
                            "name": "task",
                            "args": dict(args, constraints=[]),
                        }
                    ],
                ),
                AIMessage(content="待核验日期"),
            ]
        )
    )
    graph = build_supervisor_graph(
        model=model,
        tools=[],
        prompt_set=SimpleNamespace(main_system_prompt="主管"),
        subagents={"本地知识库助手": expert},
        context_version="v5",
    )
    result = await graph.ainvoke({"messages": [HumanMessage(content="退货政策")]})
    work = result["research"]
    assert calls == ["退货"]
    assert work["phase"] == "partial" and r.open_gaps(work) == ["生效日期"]
    assert "E001" in work["tasks"]["again"]["result"]
    assert work["tasks"]["first"]["summary"]["excerpts"][0]["ref"] == "E001"
