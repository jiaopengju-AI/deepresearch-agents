"""Use TEST_REDIS_URL for an isolated namespace on a real Redis 6.2+ server."""
import asyncio
import json
import os
from uuid import uuid4

import pytest

from app.api.monitor import monitor
from app.api.task_queue import GROUP, TaskQueue
from app.api.worker import Worker
from app.config import Settings

pytestmark = pytest.mark.skipif(not os.getenv("TEST_REDIS_URL"), reason="set TEST_REDIS_URL")
REQUEST = {"query": "test", "user_id": "alice"}


@pytest.fixture
async def queue():
    settings = Settings(redis_url=os.environ["TEST_REDIS_URL"], task_capacity=3, task_submissions_per_minute=0,
                        task_namespace="test_" + uuid4().hex)
    queue = TaskQueue(settings)
    await queue.setup()
    try:
        yield queue
    finally:
        keys = [key async for key in queue.client.scan_iter(match=queue.prefix + ":*")]
        if keys:
            await queue.client.delete(*keys)
        await queue.client.aclose()


async def test_concurrent_admission(queue):
    results = await asyncio.gather(*(queue.submit("same", REQUEST) for _ in range(20)))
    assert results.count("busy") == 19
    more = await asyncio.gather(*(queue.submit(str(i), REQUEST) for i in range(20)))
    assert more.count("full") == 18
    assert await queue.cancel("same") == "cancelled"
    assert await queue.client.xlen(queue.stream) == 2
    assert await queue.cancel("same") == "missing"
    events = await queue.client.xrange(queue.events("same"))
    assert json.loads(events[-1][1]["payload"])["event"] == "task_cancelled"


async def test_limit_is_per_user_and_exempts_approvals(queue):
    queue.per_minute = 1
    await queue.submit("first", REQUEST)
    assert await queue.submit("second", REQUEST) == "limited"
    assert await queue.submit("other", {**REQUEST, "user_id": "bob"}) != "limited"

    async def pause(*args, **kwargs):
        return "waiting_approval"

    await Worker(queue, pause).once()
    assert await queue.submit("first", {"approved": True}, approval=True) != "limited"
    assert 0 < await queue.client.ttl(queue.prefix + ":rate:alice") <= 60


async def test_approval_is_persisted_and_resumed_once(queue):
    async def run(query, thread, user, resume):
        assert (query, thread, user) == ("test", "a", "alice")
        if resume is None:
            monitor._emit("approval_required", "approve?")
            return "waiting_approval"
        assert resume == {"approved": True}
        monitor.report_task_result("done")
        return "success"

    job = await queue.submit("a", REQUEST)
    await Worker(queue, run).once()
    assert await queue.submit("a", REQUEST) == "busy"
    approvals = await asyncio.gather(*(
        queue.submit("a", {"approved": True}, approval=True) for _ in range(8)
    ))
    assert approvals.count(job) == 1 and approvals.count("busy") == 7
    await Worker(queue, run).once()
    assert await queue.client.hget(queue.state("a"), "status") == "success"
    assert await queue.client.hget(queue.state("a"), "request") is None
    events = await queue.client.xrange(queue.events("a"))
    assert [json.loads(item["payload"])["event"] for _, item in events] == [
        "approval_required", "task_result",
    ]
    assert await queue.client.xlen(queue.stream) == 0


async def test_cancel_running(queue):
    started = asyncio.Event()

    async def run(*args, **kwargs):
        started.set()
        await asyncio.sleep(10)

    await queue.submit("b", REQUEST)
    pending = asyncio.create_task(Worker(queue, run).once())
    await asyncio.wait_for(started.wait(), 3)
    assert await queue.cancel("b") == "cancelling"
    await asyncio.wait_for(pending, 3)
    assert await queue.client.hget(queue.state("b"), "status") == "cancelled"


@pytest.mark.parametrize("begun", [False, True])
async def test_dead_consumer_and_late_result(queue, begun):
    calls = []

    async def run(*args, **kwargs):
        calls.append(args)
        monitor.report_task_result("ok")
        return "success"

    await queue.submit("c", REQUEST)
    result = await queue.client.xreadgroup(GROUP, "dead", {queue.stream: ">"}, count=1)
    entry = result[0][1][0][0]
    if begun:
        assert await queue.update("c", entry, "dead", "begin") == "queued"
    await asyncio.sleep(0.03)
    assert await Worker(queue, run, idle_ms=10).once(100)
    assert await queue.update("c", entry, "dead", "success") == "lost"
    assert len(calls) == (0 if begun else 1)
    assert await queue.client.hget(queue.state("c"), "status") == (
        "interrupted" if begun else "success"
    )


async def test_http_and_websocket_replay(queue, monkeypatch):
    import httpx
    from app.api.server import app, stream_events
    from fastapi import WebSocketDisconnect

    monkeypatch.setattr(app.state, "queue", queue)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                 base_url="http://test") as http:
        payload = {**REQUEST, "thread_id": "session"}
        response = await http.post("/api/task", json=payload)
        assert response.json()["status"] == "queued"
        assert (await http.post("/api/task", json=payload)).status_code == 409
        assert (await http.get("/api/task/session")).json() == response.json()
        assert (await http.post("/api/task/session/cancel")).json()["status"] == "cancelled"

    stream = queue.events("session")
    first = await queue.client.xadd(stream, {"payload": "{}"})
    second = await queue.client.xadd(stream, {"payload": '{"event":"task_result"}'})

    class Socket:
        query_params = {"after": first}

        async def accept(self):
            pass

        async def receive_text(self):
            await asyncio.sleep(5)

        async def send_json(self, message):
            if message.get("type") == "cursor":
                assert message["event_id"] == first
                return
            assert message["event_id"] == second
            assert message["event"] == "task_result"
            assert message["timestamp"]
            raise WebSocketDisconnect()

    await asyncio.wait_for(stream_events(Socket(), queue, "session"), 2)


async def test_shared_model_limit_and_cleanup(queue):
    from app.agent.model_budget import invoke_model, model_budget

    class Model:
        active = peak = 0

        async def ainvoke(self, messages):
            self.active += 1
            self.peak = max(self.peak, self.active)
            try:
                await asyncio.sleep(0.05)
                return messages
            finally:
                self.active -= 1

    model = Model()
    key = queue.prefix + ":models"
    token = model_budget.set((queue.client, key, 2))
    try:
        assert await asyncio.gather(*(invoke_model(model, i) for i in range(8))) == list(range(8))
        assert model.peak == 2
        assert await queue.client.zcard(key) == 0
    finally:
        model_budget.reset(token)


def consume_batch(namespace):
    async def consume():
        settings = Settings(redis_url=os.environ["TEST_REDIS_URL"], task_namespace=namespace)
        queue = TaskQueue(settings)

        async def run(query, thread, user, resume):
            await queue.client.hincrby(namespace + ":runs", thread, 1)
            await asyncio.sleep(0.02)
            monitor.report_task_result(thread)
            return "success"

        try:
            worker = Worker(queue, run)
            for _ in range(50):
                assert await worker.once(2000)
        finally:
            await queue.client.aclose()

    asyncio.run(consume())


async def test_two_worker_processes_consume_100_jobs(queue):
    import multiprocessing

    queue.capacity = 100
    threads = [f"job-{n}" for n in range(100)]
    ids = await asyncio.gather(*(queue.submit(thread, REQUEST) for thread in threads))
    assert len(set(ids)) == 100
    ctx = multiprocessing.get_context("spawn")
    processes = [ctx.Process(target=consume_batch, args=(queue.prefix,)) for _ in range(2)]
    for process in processes:
        process.start()
    try:
        for process in processes:
            await asyncio.to_thread(process.join, 45)
            assert process.exitcode == 0
        counts = await queue.client.hgetall(queue.prefix + ":runs")
        assert counts == {thread: "1" for thread in threads}
        assert await queue.client.xlen(queue.stream) == 0
        for thread in threads:
            assert await queue.client.hget(queue.state(thread), "status") == "success"
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
                process.join()


async def test_agent_runner_with_sqlite_and_fake_model(queue, monkeypatch, tmp_path):
    from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
    from langchain_core.messages import AIMessage
    from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
    from app.agent import builder, main_agent
    from app.config import get_settings

    settings = get_settings()
    monkeypatch.setattr(settings, "checkpoint_path", tmp_path / "checkpoints.db")
    monkeypatch.setattr(settings, "checkpoint_backend", "sqlite")
    monkeypatch.setattr(settings, "agent_backend", "langgraph")
    monkeypatch.setattr(settings, "trace_dir", tmp_path / "traces")
    monkeypatch.setattr(main_agent, "project_root_path", tmp_path)
    monkeypatch.setattr(builder, "_checkpointer", None)
    monkeypatch.setattr(builder, "_AGENT_CACHE", {})
    monkeypatch.setattr(builder, "model", GenericFakeChatModel(
        messages=iter([AIMessage(content="queue-ok")])
    ))
    try:
        assert isinstance(await builder.get_checkpointer(), AsyncSqliteSaver)
        await queue.submit("runner", {"query": "", "user_id": "test"})
        await Worker(queue, main_agent.run_deep_agent).once()
        assert await queue.client.hget(queue.state("runner"), "status") == "success"
        events = await queue.client.xrange(queue.events("runner"))
        assert json.loads(events[-1][1]["payload"])["data"]["result"] == "queue-ok"
    finally:
        await builder.close_checkpointer()
