"""Cross-process model concurrency budget scoped to a Redis worker task."""
import asyncio
from contextvars import ContextVar
from uuid import uuid4

model_budget = ContextVar("model_budget", default=None)

# Redis time avoids skew between workers. The lease outlives the local timeout.
ACQUIRE = """
local t = redis.call('TIME')
local now = t[1] * 1000 + math.floor(t[2] / 1000)
redis.call('ZREMRANGEBYSCORE', KEYS[1], '-inf', now)
if redis.call('ZCARD', KEYS[1]) >= tonumber(ARGV[1]) then return 0 end
redis.call('ZADD', KEYS[1], now + 630000, ARGV[2])
redis.call('EXPIRE', KEYS[1], 630)
return 1
"""


async def invoke_model(llm, messages):
    budget = model_budget.get()
    if budget is None:
        return await llm.ainvoke(messages)

    client, key, limit = budget
    token = uuid4().hex
    try:
        async with asyncio.timeout(600):
            while not await client.eval(ACQUIRE, 1, key, limit, token):
                await asyncio.sleep(0.1)
        async with asyncio.timeout(600):
            return await llm.ainvoke(messages)
    finally:
        await client.zrem(key, token)
