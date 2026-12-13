"""Single Redis instance, one outstanding operation per conversation."""
import json
from uuid import uuid4

from redis.asyncio import Redis
from redis.exceptions import ResponseError

GROUP = "workers"

# Admission and publication must succeed together, including across API processes.
SUBMIT = """
local status = redis.call('HGET', KEYS[1], 'status')
if ARGV[3] == 'approve' then
    if not status then return 'missing' end
    if status ~= 'waiting_approval' then return 'busy' end
else
    if status == 'queued' or status == 'running' or status == 'cancelling'
       or status == 'waiting_approval' then return 'busy' end
end
if redis.call('XLEN', KEYS[2]) >= tonumber(ARGV[5]) then return 'full' end
local id = redis.call('XADD', KEYS[2], '*', 'thread', ARGV[1])
if ARGV[3] == 'start' then
    redis.call('DEL', KEYS[1])
    redis.call('HSET', KEYS[1], 'request', ARGV[4], 'job_id', ARGV[2])
else
    redis.call('HSET', KEYS[1], 'resume', ARGV[4])
end
redis.call('PERSIST', KEYS[1])
redis.call('HSET', KEYS[1], 'status', 'queued', 'entry', id)
return redis.call('HGET', KEYS[1], 'job_id')
"""

CANCEL = """
local state = redis.call('HGET', KEYS[1], 'status')
if state == 'running' or state == 'cancelling' then
    redis.call('HSET', KEYS[1], 'status', 'cancelling')
    return 'cancelling'
end
if state ~= 'queued' then return 'missing' end
local id = redis.call('HGET', KEYS[1], 'entry')
redis.call('XACK', KEYS[2], ARGV[1], id)
redis.call('XDEL', KEYS[2], id)
redis.call('HSET', KEYS[1], 'status', 'cancelled')
redis.call('HDEL', KEYS[1], 'request', 'resume')
redis.call('EXPIRE', KEYS[1], ARGV[2])
return 'cancelled'
"""

# Check PEL ownership before renewing or publishing. A delayed worker must never
# overwrite another attempt, even when a conversation ID has been reused.
UPDATE = """
local pending = redis.call('XPENDING', KEYS[2], ARGV[1], ARGV[2], ARGV[2], 1)
if #pending == 0 or pending[1][2] ~= ARGV[3]
   or redis.call('HGET', KEYS[1], 'entry') ~= ARGV[2] then return 'lost' end
local status = redis.call('HGET', KEYS[1], 'status')
if ARGV[4] == 'begin' then
    if status == 'queued' then redis.call('HSET', KEYS[1], 'status', 'running') end
    return status
end
if ARGV[4] == 'heartbeat' then
    redis.call('XCLAIM', KEYS[2], ARGV[1], ARGV[3], 0, ARGV[2], 'JUSTID')
    return status
end
if ARGV[5] ~= '' then
    redis.call('XADD', KEYS[3], 'MAXLEN', '~', 512, '*', 'payload', ARGV[5])
    redis.call('EXPIRE', KEYS[3], ARGV[6])
end
if ARGV[4] == 'progress' then return status end
redis.call('HSET', KEYS[1], 'status', ARGV[4])
if ARGV[4] ~= 'waiting_approval' then
    redis.call('HDEL', KEYS[1], 'request', 'resume')
end
redis.call('EXPIRE', KEYS[1], ARGV[6])
redis.call('XACK', KEYS[2], ARGV[1], ARGV[2])
redis.call('XDEL', KEYS[2], ARGV[2])
return ARGV[4]
"""


class TaskQueue:
    def __init__(self, settings):
        self.client = Redis.from_url(settings.redis_url, decode_responses=True,
                                     socket_connect_timeout=3, socket_timeout=5)
        self.prefix = settings.task_namespace
        self.stream = f"{self.prefix}:jobs"
        self.model_limit = settings.task_model_concurrency
        self.capacity = settings.task_capacity
        self.ttl = settings.task_retention_seconds

    def state(self, thread):
        return f"{self.prefix}:state:{thread}"

    def events(self, thread):
        return f"{self.prefix}:events:{thread}"

    async def setup(self):
        try:
            await self.client.xgroup_create(self.stream, GROUP, id="0", mkstream=True)
        except ResponseError as exc:
            if not str(exc).startswith("BUSYGROUP"):
                raise

    async def submit(self, thread, payload, *, approval=False):
        return await self.client.eval(
            SUBMIT, 2, self.state(thread), self.stream, thread, uuid4().hex,
            "approve" if approval else "start", json.dumps(payload), self.capacity,
        )

    async def cancel(self, thread):
        return await self.client.eval(
            CANCEL, 2, self.state(thread), self.stream, GROUP, self.ttl,
        )

    async def update(self, thread, entry, consumer, action, event=None):
        return await self.client.eval(
            UPDATE, 3, self.state(thread), self.stream, self.events(thread),
            GROUP, entry, consumer, action,
            json.dumps(event, default=str) if event else "", self.ttl,
        )
