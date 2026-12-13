"""HTTP bursts against loopback Uvicorn with deterministic model latency."""
import asyncio
import json
import math
import multiprocessing as mp
import os
import socket
import time
from uuid import uuid4

import httpx
import psutil
import uvicorn

from app.agent.model_budget import invoke_model
from app.api.task_queue import TaskQueue
from app.api.worker import Worker
from app.config import get_settings


class FixedModel:
    async def ainvoke(self, messages):
        start = time.perf_counter()
        await asyncio.to_thread(time.sleep, .05)
        if time.perf_counter() - start < .05:
            raise RuntimeError("Model fixture returned before its 50 ms deadline")


async def simulate(query, thread, user, resume=None):
    await invoke_model(FixedModel(), [])
    return "success"


def consume(ready, stop, gate=None):
    async def run():
        queue = TaskQueue(get_settings())
        await queue.setup()
        async def run_job(*args, **kwargs):
            while gate is not None and not gate.value:
                await asyncio.sleep(.02)
            return await simulate(*args, **kwargs)

        worker = Worker(queue, run_job)
        ready.set()
        try:
            while not stop.is_set():
                await worker.once(100)
        finally:
            await queue.client.aclose()
    asyncio.run(run())


def serve(listener, stop, concurrency=2, gate=None):
    import sys
    sys.stdout = sys.stderr
    from app.api import server

    async def run():
        slots = asyncio.Semaphore(concurrency)
        completed = set()
        running = 0

        async def local(query, thread, user):
            nonlocal running
            async with slots:
                running += 1
                while gate is not None and not gate.value:
                    await asyncio.sleep(.02)
                await simulate(query, thread, user)
                running -= 1
                completed.add(thread)
                return "success"

        @server.app.get("/_benchmark")
        async def counters():
            queue = server.app.state.queue
            if queue:
                async with queue.client.pipeline() as pipe:
                    total, groups = await pipe.xlen(queue.stream).xinfo_groups(queue.stream).execute()
                return total, total - groups[0]["pending"]
            return len(server.active_tasks), len(server.active_tasks) - running

        @server.app.get("/_completed")
        async def successes():
            return list(completed)

        server.run_deep_agent = local
        config = uvicorn.Config(server.app, log_level="error", access_log=False, backlog=512)
        api = uvicorn.Server(config)
        serving = asyncio.create_task(api.serve(sockets=[listener]))
        while not serving.done() and not stop.is_set():
            await asyncio.sleep(.1)
        api.should_exit = True
        await serving

    asyncio.run(run())


async def burst(http, queue, processes, count, redis_mode):
    durations = []
    accepted = []
    samples = []
    sent = asyncio.Event()

    async def sample():
        while True:
            total, waiting = (await http.get("/_benchmark")).json()
            samples.append((total, waiting, sum(p.memory_info().rss for p in processes)))
            if sent.is_set() and not total:
                return
            await asyncio.sleep(.01)

    async def post():
        thread = uuid4().hex
        tick = time.perf_counter()
        response = await http.post("/api/task", json={"thread_id": thread, "query": "fixture"})
        durations.append(1000 * (time.perf_counter() - tick))
        if response.status_code != 429:
            response.raise_for_status()
            accepted.append(thread)

    start = time.perf_counter()
    async with asyncio.timeout(45), asyncio.TaskGroup() as group:
        group.create_task(sample())
        await asyncio.gather(*(post() for _ in range(count)))
        submitted = time.perf_counter()
        sent.set()
    elapsed = time.perf_counter() - start
    if redis_mode:
        async with queue.client.pipeline(transaction=False) as pipe:
            for thread in accepted:
                pipe.hget(queue.state(thread), "status")
            completed = (await pipe.execute()).count("success")
    else:
        results = (await http.get("/_completed")).json()
        completed = sum(thread in results for thread in accepted)
    if (not accepted or (queue.capacity >= count and len(accepted) != count)
            or completed != len(accepted) or completed / elapsed > 40.0):
        raise RuntimeError("Missing completions or invalid fixture timing")
    outstanding, waiting, rss = map(max, zip(*samples))
    return dict(n=count, accepted=len(accepted), rejected=count-len(accepted), completed=completed,
                submit_qps=round(count / (submitted - start), 1),
                p95_ms=round(sorted(durations)[math.ceil(count * .95) - 1], 1),
                drain_s=round(elapsed, 3), jobs_s=round(completed / elapsed, 2),
                outstanding=outstanding, waiting=waiting, rss_mib=round(rss / 2**20, 1))


async def measure(mode, capacity):
    ctx = mp.get_context("spawn")
    os.environ.update(TASK_BACKEND=mode, TASK_CAPACITY=str(capacity),
                      TASK_NAMESPACE="bench_" + uuid4().hex, TASK_MODEL_CONCURRENCY="2",
                      TASK_SUBMISSIONS_PER_MINUTE="0", REDIS_URL=os.environ["TEST_REDIS_URL"])
    get_settings.cache_clear()
    queue = TaskQueue(get_settings())
    redis_mode = mode == "redis"
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(512)
    listener.setblocking(False)
    url = f"http://127.0.0.1:{listener.getsockname()[1]}"
    stop = ctx.Event()
    children = [ctx.Process(target=serve, args=(listener, stop))]
    ready = [ctx.Event(), ctx.Event()] if redis_mode else []
    children.extend(ctx.Process(target=consume, args=(flag, stop)) for flag in ready)
    for child in children:
        child.start()
    try:
        processes = [psutil.Process(child.pid) for child in children]
        async with httpx.AsyncClient(base_url=url, trust_env=False, timeout=45,
                                     limits=httpx.Limits(max_connections=256, max_keepalive_connections=256)) as http:
            for flag in ready:
                if not await asyncio.to_thread(flag.wait, 45):
                    raise RuntimeError("worker startup failed")
            (await http.get("/_benchmark")).raise_for_status()
            if redis_mode and os.getenv("BENCH_REDIS_PID"):
                processes.append(psutil.Process(int(os.environ["BENCH_REDIS_PID"])))
            await burst(http, queue, processes, 4, redis_mode)
            for repeat in range(3):
                for n in ([10, 50, 100, 200] if capacity == 256 else [200]):
                    result = await burst(http, queue, processes, n, redis_mode)
                    print(json.dumps(dict(mode=mode, capacity=capacity, repeat=repeat+1, **result)), flush=True)
    finally:
        stop.set()
        for child in children:
            child.join(5)
            if child.is_alive():
                child.terminate()
                child.join()
        listener.close()
        if redis_mode:
            keys = [key async for key in queue.client.scan_iter(match=queue.prefix + ":*")]
            if keys:
                await queue.client.delete(*keys)
        await queue.client.aclose()


async def main():
    await measure("local", 256)
    await measure("redis", 256)
    await measure("redis", 64)


if __name__ == "__main__":
    asyncio.run(main())
