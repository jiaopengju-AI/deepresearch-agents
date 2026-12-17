"""Replay committed SQLite changes without holding a database lock during inference."""

import asyncio
import logging
from hashlib import sha256

from app.agent.memory.store import SQLiteMemoryStore
from app.config import get_settings
from app.retrieval.service import Collection, identity, local_encoder

logger = logging.getLogger(__name__)


def digest(item):
    return sha256(item.content.encode()).hexdigest()


def sync_once(store, encoder, *, rebuild=False):
    import portalocker

    collection = Collection("user_memories", identity(encoder), encoder.dim)
    # Only the publisher is serialized; API and worker writes remain available.
    with portalocker.Lock(str(store.db_path) + ".vectors.lock", timeout=0):
        rows = store.pending_vectors(collection.name, 64, rebuild)
        items = []
        for row in rows:
            item = store.get(row["memory_id"])
            if (
                not item
                or item.user_id != row["user_id"]
                or item.superseded_by
                or item.is_expired()
            ):
                collection.delete(row["user_id"], [row["memory_id"]])
            else:
                items.append(item)
        if items:
            vectors = encoder.embed([item.content for item in items])
            collection.upsert(
                [
                    (
                        item.user_id,
                        item.id,
                        vector,
                        {
                            "digest": digest(item),
                            "type": item.type.value,
                            "history": item.type.value == "episodic",
                        },
                    )
                    for item, vector in zip(items, vectors, strict=True)
                ]
            )
        store.acknowledge_vectors(rows)
        return len(rows)


def drain(rebuild=False):
    settings = get_settings()
    if settings.vector_backend != "qdrant":
        raise ValueError("Set VECTOR_BACKEND=qdrant")
    encoder = local_encoder(settings.local_embedding_dir)
    store = SQLiteMemoryStore()
    try:
        count = sync_once(store, encoder, rebuild=rebuild)
        while count == 64:
            count = sync_once(store, encoder)
    finally:
        store.close()
    from app.retrieval.evidence import expire

    expire(encoder)


async def publish_loop():
    while True:
        try:
            await asyncio.to_thread(drain)
        except Exception:
            logger.warning(
                "Memory index sync deferred; changes remain pending", exc_info=True
            )
        await asyncio.sleep(5)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--rebuild", action="store_true")
    drain(parser.parse_args().rebuild)
