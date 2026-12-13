"""Failure injection and deterministic report delivery on the actual API routes."""
import asyncio
import multiprocessing as mp
import os
from uuid import uuid4

import httpx
import pytest

from app.api.task_queue import TaskQueue
from app.api.worker import Worker
from app.config import Settings
from evals.expanded.e2e_cases import load_suite

pytestmark = pytest.mark.skipif(not os.getenv("TEST_REDIS_URL"), reason="set TEST_REDIS_URL")


@pytest.fixture
async def isolated():
    settings = Settings(redis_url=os.environ["TEST_REDIS_URL"], task_namespace="fault_" + uuid4().hex)
    queue = TaskQueue(settings)
    await queue.setup()
    try:
        yield queue
    finally:
        keys = [key async for key in queue.client.scan_iter(match=queue.prefix + ":*")]
        if keys:
            await queue.client.delete(*keys)
        await queue.client.aclose()


def crash_after_write(namespace, artifact):
    async def crash():
        queue = TaskQueue(Settings(redis_url=os.environ["TEST_REDIS_URL"], task_namespace=namespace))

        async def runner(*args, **kwargs):
            artifact.write_text("written", encoding="utf8")
            os._exit(23)

        await Worker(queue, runner).once(2000)

    asyncio.run(crash())


async def test_exit_after_write(isolated, tmp_path):
    artifact = tmp_path / "report.md"
    await isolated.submit("crash", {"query": "fixture", "user_id": "test"})
    child = mp.get_context("spawn").Process(
        target=crash_after_write, args=(isolated.prefix, artifact),
    )
    child.start()
    try:
        await asyncio.to_thread(child.join, 30)
        assert child.exitcode == 23
    finally:
        if child.is_alive():
            child.terminate()
            child.join()
    await asyncio.sleep(.15)
    await Worker(isolated, None, idle_ms=100).once(200)
    assert await isolated.client.hget(isolated.state("crash"), "status") == "interrupted"
    assert artifact.read_text() == "written"
    assert await isolated.client.xlen(isolated.stream) == 0


async def test_timeout_releases_slot_and_worker(isolated):
    from app.agent.model_budget import invoke_model

    class Slow:
        async def ainvoke(self, messages):
            async with asyncio.timeout(.02):
                await asyncio.sleep(1)

    async def runner(query, *args, **kwargs):
        if query == "slow":
            await invoke_model(Slow(), [])
        return "success"

    worker = Worker(isolated, runner)
    for name, expected in [("slow", "error"), ("next", "success")]:
        await isolated.submit(name, {"query": name, "user_id": "test"})
        assert await worker.once(200)
        assert await isolated.client.hget(isolated.state(name), "status") == expected
        assert await isolated.client.zcard(isolated.prefix + ":models") == 0


async def test_paired_report_delivery(isolated, monkeypatch, tmp_path):
    from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
    from langchain_core.messages import AIMessage
    from app.agent import builder, main_agent
    from app.agent.memory import factory
    from app.api import server
    from app.config import get_settings

    # Use the frozen citation targets as fixture input. Do not score retrieval here.
    cases = load_suite()["reports"]
    settings = get_settings()
    for name, value in dict(checkpoint_backend="sqlite", agent_backend="langgraph",
                            checkpoint_path=tmp_path / "checkpoints.db", enable_trace=False,
                            enable_hitl=True, approval_required_tools="generate_markdown").items():
        monkeypatch.setattr(settings, name, value)
    monkeypatch.setattr(main_agent, "project_root_path", tmp_path)
    monkeypatch.setattr(builder, "_checkpointer", None)
    monkeypatch.setattr(builder, "_AGENT_CACHE", {})
    from unittest.mock import Mock
    memory = Mock()
    memory.read_for_task.return_value = ""
    memory.write_from_task.return_value = []
    monkeypatch.setattr(factory, "get_memory_strategy", lambda: memory)
    api = server.app
    worker = Worker(isolated, main_agent.run_deep_agent)

    async def settle(thread, queued):
        if queued:
            assert await worker.once(500)
            return await isolated.client.hget(isolated.state(thread), "status")
        return await asyncio.wait_for(server.active_tasks[thread], 10)

    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api),
                                     base_url="http://test") as client:
            for case in cases:
                refs = [f"{g['title']} p.{p}" for g in case["gold"] for p in g["pages"]]
                content = "\n".join([case["query"], *refs])
                for mode in ["local", "redis"]:
                    thread = mode + case["id"]
                    folder = tmp_path / "output" / f"session_{thread}"
                    monkeypatch.setattr(api.state, "queue", isolated if mode == "redis" else None)
                    call = {"name": "generate_markdown", "id": thread, "type": "tool_call",
                            "args": {"filename": "report.md", "content": content}}
                    messages = [AIMessage(content="", tool_calls=[call]), AIMessage(content="done")]
                    builder._AGENT_CACHE.clear()
                    monkeypatch.setattr(builder, "model", GenericFakeChatModel(messages=iter(messages)))
                    response = await client.post("/api/task", json={"thread_id": thread, "query": case["query"]})
                    response.raise_for_status()
                    assert await settle(thread, mode == "redis") == "waiting_approval"
                    assert not (folder / "report.md").exists()
                    approval = await client.post(f"/api/task/{thread}/approve", json={"approved": True})
                    approval.raise_for_status()
                    assert await settle(thread, mode == "redis") == "success"
                    assert (folder / "report.md").read_text(encoding="utf8") == content
    finally:
        await builder.close_checkpointer()
