"""Search task evidence without publishing raw observations to the vector store."""

import logging
import time

from app.config import get_settings
from app.rag.index.tokenize import tokenize
from app.retrieval.rerank import rerank
from app.retrieval.service import Collection, identity, local_encoder

logger = logging.getLogger(__name__)


def collection(encoder):
    return Collection("task_evidence", identity(encoder), encoder.dim)


def expire(encoder):
    from qdrant_client import models

    store = collection(encoder)
    if store.db.collection_exists(store.name):
        condition = models.FieldCondition(
            key="expires_at", range=models.Range(lte=time.time())
        )
        store.db.delete(
            store.name, points_selector=models.Filter(must=[condition]), wait=True
        )


def passages(documents):
    for ref, body in documents.items():
        for offset in range(0, len(body), 360):
            yield ref, offset, body[offset : offset + 440]


def search(work, documents, query, limit=3):
    if not documents or not query.strip():
        return []
    settings = get_settings()
    candidates = []
    if settings.vector_backend == "qdrant":
        try:
            encoder = local_encoder(settings.local_embedding_dir)
            store = collection(encoder)
            scope = work["request_id"]
            user = work.get("owner", "default_user")
            now = time.time()
            # Deterministic IDs allow retry after a partially persisted batch.
            pending = []
            for ref, offset, body in passages(documents):
                entry = work["evidence"][ref]
                if (
                    entry.get("indexed_in") == store.name
                    and entry.get("until", 0) > now
                ):
                    continue
                pending.append((ref, offset, body))
            until = now + settings.evidence_ttl_seconds
            if pending:
                vectors = encoder.embed([row[2] for row in pending])
                store.upsert(
                    [
                        (
                            scope,
                            f"{ref}:{offset}",
                            v,
                            {
                                "user_id": user,
                                "ref": ref,
                                "offset": offset,
                                "digest": work["evidence"][ref]["digest"],
                                "expires_at": until,
                            },
                        )
                        for (ref, offset, _), v in zip(pending, vectors, strict=True)
                    ]
                )
                for ref, _, _ in pending:
                    work["evidence"][ref].update(indexed_in=store.name, until=until)
            for payload, _ in store.search(
                scope, encoder, query, limit * 4, user_id=user
            ):
                ref = payload["ref"]
                if (
                    ref in documents
                    and payload["expires_at"] > now
                    and payload["digest"] == work["evidence"][ref]["digest"]
                ):
                    offset = payload["offset"]
                    candidates.append((ref, documents[ref][offset : offset + 440]))
        except Exception:
            logger.warning(
                "Semantic evidence lookup unavailable; falling back to terms",
                exc_info=True,
            )
    if not candidates:
        terms = set(tokenize(query))
        scored = [
            (len(terms.intersection(tokenize(body))), ref, body)
            for ref, _, body in passages(documents)
        ]
        candidates = [
            (ref, body)
            for score, ref, body in sorted(scored, reverse=True)[: limit * 4]
            if score
        ]
    selected = {}
    for ref, body in rerank(query, candidates, lambda pair: pair[1]):
        selected.setdefault(ref, body)
    return [
        {"id": ref, "excerpt": body} for ref, body in list(selected.items())[:limit]
    ]
