"""Closed-loop HTTP load, worker scaling and API process loss on an isolated Redis."""
import asyncio
import json
import math
import multiprocessing as mp
import os
import socket
import time
from uuid import uuid4

import httpx

from app.api.task_queue import TaskQueue
from app.config import get_settings
from evals.expanded.queue_bench import consume, serve


async def submit(http, count):
    accepted = []
    latencies = []

    async def client():
        for _ in range(count // 16):
            thread = uuid4().hex
            start = time.perf_counter()
            response = await http.post("/api/task", json={"thread_id": thread, "query": "fixture"})
            response.raise_for_status()
            latencies.append((time.perf_counter() - start) * 1000)
            accepted.append(thread)

    start = time.perf_counter()
    await asyncio.gather(*(client() for _ in range(16)))
    elapsed = time.perf_counter() - start
    assert len(set(accepted)) == count
    return accepted, elapsed, sorted(latencies)[math.ceil(count * .95) - 1]


async def measure(mode, slots, crash=False):
    redis_mode = mode == "redis"
    ctx = mp.get_context("spawn")
    os.environ.update(TASK_BACKEND=mode, TASK_CAPACITY="2048",
                      TASK_NAMESPACE="scale_" + uuid4().hex, TASK_MODEL_CONCURRENCY=str(slots),
                      TASK_SUBMISSIONS_PER_MINUTE="0", REDIS_URL=os.environ["TEST_REDIS_URL"])
    get_settings.cache_clear()
    queue = TaskQueue(get_settings())
    stop = ctx.Event()
    gate = ctx.RawValue('b', 0) if crash else None
    children = []
    listeners = []

    def api():
        listener = socket.socket()
        listener.bind(("127.0.0.1", 0))
        listener.listen(512)
        listener.setblocking(False)
        listeners.append(listener)
        process = ctx.Process(target=serve, args=(listener, stop, slots, gate))
        process.start()
        children.append(process)
        return process, httpx.AsyncClient(
            base_url=f"http://127.0.0.1:{listener.getsockname()[1]}", trust_env=False, timeout=60,
        )

    async def count_done(http, ids):
        async with asyncio.timeout(90):
            while (await http.get("/_benchmark")).json()[0]:
                await asyncio.sleep(.02)
        end = time.perf_counter()
        if redis_mode:
            async with queue.client.pipeline(transaction=False) as pipe:
                for thread in ids:
                    pipe.hget(queue.state(thread), "status")
                completed = (await pipe.execute()).count("success")
        else:
            done = set((await http.get("/_completed")).json())
            completed = len(done.intersection(ids))
        return end, completed

    try:
        process, http = api()
        async with http:
            (await http.get("/_benchmark")).raise_for_status()
            if redis_mode:
                ready = [ctx.Event() for _ in range(slots)]
                for flag in ready:
                    child = ctx.Process(target=consume, args=(flag, stop, gate))
                    child.start()
                    children.append(child)
                for flag in ready:
                    if not await asyncio.to_thread(flag.wait, 45):
                        raise RuntimeError("Worker startup failed")
            if crash:
                ids, _, _ = await submit(http, 96)
                assert (await http.get("/_benchmark")).json()[0] == len(ids)
                process.terminate()
                process.join(10)
                assert process.exitcode is not None
                _, replacement = api()
                async with replacement:
                    before = (await replacement.get("/_benchmark")).json()[0]
                    gate.value = 1
                    _, completed = await count_done(replacement, ids)
                    print(json.dumps(dict(mode=mode, slots=slots, test="restart", accepted=len(ids),
                                          retained=before, completed=completed)), flush=True)
                return

            warmup, _, _ = await submit(http, 32)
            await count_done(http, warmup)
            for repeat in range(1, 4):
                start = time.perf_counter()
                ids, duration, p95 = await submit(http, 160 * slots)
                end, completed = await count_done(http, ids)
                assert completed == len(ids)
                print(json.dumps(dict(mode=mode, slots=slots, test="load", repeat=repeat,
                                      completed=completed, submit_s=round(duration, 3),
                                      submit_qps=round(len(ids) / duration, 2), p95_ms=round(p95, 2),
                                      jobs_s=round(completed / (end - start), 2))), flush=True)
    finally:
        if gate is not None:
            gate.value = 1
        stop.set()
        for child in children:
            child.join(5)
            if child.is_alive():
                child.terminate()
                child.join()
        for listener in listeners:
            listener.close()
        if redis_mode:
            keys = [key async for key in queue.client.scan_iter(match=queue.prefix + ":*")]
            if keys:
                await queue.client.delete(*keys)
        await queue.client.aclose()


async def main():
    for mode in ["local", "redis"]:
        await measure(mode, 2, crash=True)
    for slots in (2, 8):
        for mode in ["local", "redis"]:
            await measure(mode, slots)


if __name__ == "__main__":
    asyncio.run(main())
