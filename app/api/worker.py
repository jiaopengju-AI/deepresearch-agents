"""Run one Agent at a time per process: python -m app.api.worker."""
import asyncio
import json
import logging
from uuid import uuid4

from app.agent.model_budget import model_budget
from app.api.monitor import event_sink
from app.api.task_queue import GROUP, TaskQueue
from app.config import get_settings

logger = logging.getLogger(__name__)


def failure(message):
    return {"type": "monitor_event", "event": "error", "message": message, "data": {}}


class Worker:
    def __init__(self, queue, runner, *, idle_ms=60000):
        self.queue = queue
        self.runner = runner
        self.consumer = uuid4().hex
        self.idle_ms = idle_ms
        self.cursor = "0-0"

    async def once(self, block_ms=1000):
        client = self.queue.client
        stream = self.queue.stream
        self.cursor, entries, *_ = await client.xautoclaim(
            stream, GROUP, self.consumer, self.idle_ms, self.cursor, count=1,
        )
        if not entries:
            rows = await client.xreadgroup(
                GROUP, self.consumer, {stream: ">"}, count=1, block=block_ms,
            )
            if not rows:
                return False
            entries = rows[0][1]
        entry, fields = entries[0]
        await self.execute(fields["thread"], entry)
        return True

    async def execute(self, thread, entry):
        async def update(action, event=None):
            return await self.queue.update(thread, entry, self.consumer, action, event)

        state = await update("begin")
        if state == "lost":
            return
        if state != "queued":
            # The previous owner may have written a file before it lost the lease.
            await update("interrupted", failure("执行进程中断，请核对任务产物后重试"))
            return

        record = await self.queue.client.hgetall(self.queue.state(thread))
        request = json.loads(record["request"])
        events = asyncio.Queue()
        loop = asyncio.get_running_loop()

        def emit(payload):
            loop.call_soon_threadsafe(events.put_nowait, payload)

        budget_token = model_budget.set((
            self.queue.client, f"{self.queue.prefix}:models", self.queue.model_limit,
        ))
        token = event_sink.set(emit)
        try:
            task = asyncio.create_task(self.runner(
                request["query"], thread, request["user_id"],
                resume=json.loads(record.get("resume", "null")),
            ))
        finally:
            event_sink.reset(token)
            model_budget.reset(budget_token)

        terminal = None
        try:
            while True:
                state = await update("heartbeat")
                if state == "lost":
                    return
                if state == "cancelling" and not task.done():
                    task.cancel()
                await asyncio.wait([task], timeout=min(0.25, self.idle_ms / 3000))
                await asyncio.sleep(0)  # flush callbacks from the monitor
                while not events.empty():
                    payload = events.get_nowait()
                    if payload["event"] in {"approval_required", "task_result", "error", "task_cancelled"}:
                        terminal = payload
                    else:
                        await update("progress", payload)
                if task.done():
                    break

            if task.cancelled():
                status = "cancelled"
                terminal = terminal or {"type": "monitor_event", "event": "task_cancelled",
                                        "message": "任务已取消", "data": {}}
            elif task.exception():
                logger.error("Agent failed", exc_info=task.exception())
                status, terminal = "error", failure("任务执行失败")
            else:
                status = task.result()
                if status == "empty":
                    terminal = failure("任务未返回有效结果")
            await update(status, terminal)
        finally:
            if not task.done():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)


async def main():
    from app.agent.builder import close_checkpointer, get_checkpointer
    from app.agent.main_agent import run_deep_agent
    from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

    settings = get_settings()
    if settings.task_backend != "redis":
        raise RuntimeError("Set TASK_BACKEND=redis for the worker")
    queue = TaskQueue(settings)
    try:
        if not isinstance(await get_checkpointer(), AsyncSqliteSaver):
            raise RuntimeError("Redis workers require a working shared SQLite checkpoint")
        await queue.setup()
        worker = Worker(queue, run_deep_agent)
        while True:
            await worker.once()
    finally:
        await queue.client.aclose()
        await close_checkpointer()


if __name__ == "__main__":
    asyncio.run(main())
