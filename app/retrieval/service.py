"""Versioned cosine collections. Payloads contain references, not source text."""

from __future__ import annotations

from functools import lru_cache
from hashlib import sha256
from uuid import NAMESPACE_URL, uuid5

import numpy as np

from app.config import get_settings
from app.rag.embedders.local_bge import LocalBGEEmbedder


@lru_cache(maxsize=2)
def local_encoder(path):
    return LocalBGEEmbedder(path)


def identity(encoder):
    name = getattr(encoder, "active_name", encoder.name)
    if name == "auto":
        raise ValueError("Encoder identity unresolved")
    actual = getattr(encoder, "primary", encoder) if name != "hash" else encoder
    revision = getattr(actual, "revision", getattr(actual, "model", ""))
    return f"{name}:{revision}"


def query_vector(encoder, query, expected, dim):
    if identity(encoder) != expected:
        raise ValueError("Embedding model changed; rebuild the index")
    encode = getattr(encoder, "embed_query", None)
    vector = encode(query) if encode else encoder.embed([query])[0]
    if (
        identity(encoder) != expected
        or vector.shape != (dim,)
        or not np.isfinite(vector).all()
    ):
        raise ValueError("Invalid embedding or model fallback during query")
    return vector


@lru_cache(maxsize=2)
def client(url, key, timeout):
    from qdrant_client import QdrantClient

    if url == ":memory:":
        return QdrantClient(":memory:")
    return QdrantClient(
        url=url, api_key=key, timeout=timeout, check_compatibility=False
    )


def connection():
    settings = get_settings()
    return client(settings.qdrant_url, settings.qdrant_api_key, settings.qdrant_timeout)


def point_id(scope, key):
    return str(uuid5(NAMESPACE_URL, f"{len(scope)}:{scope}{key}"))


class Collection:
    def __init__(self, kind, model, dim):
        self.db = connection()
        self.model = model
        self.dim = dim
        revision = sha256(model.encode()).hexdigest()[:16]
        self.name = f"{get_settings().qdrant_prefix}_{kind}_{revision}_{dim}"

    def ensure(self):
        from qdrant_client import models

        if not self.db.collection_exists(self.name):
            try:
                self.db.create_collection(
                    self.name,
                    vectors_config=models.VectorParams(
                        size=self.dim, distance=models.Distance.COSINE
                    ),
                )
            except Exception:
                if not self.db.collection_exists(self.name):
                    raise
        params = self.db.get_collection(self.name).config.params.vectors
        if params.size != self.dim or params.distance != models.Distance.COSINE:
            raise ValueError("Incompatible Qdrant collection")

    def upsert(self, rows):
        from qdrant_client import models

        self.ensure()
        for start in range(0, len(rows), 64):
            points = [
                models.PointStruct(
                    id=point_id(scope, key),
                    vector=vector.tolist(),
                    payload={**metadata, "scope": scope, "key": key},
                )
                for scope, key, vector, metadata in rows[start : start + 64]
            ]
            self.db.upsert(self.name, points=points, wait=True)

    def search(self, scope, encoder, query, limit, **filters):
        from qdrant_client import models

        vector = query_vector(encoder, query, self.model, self.dim)
        conditions = [
            models.FieldCondition(key=k, match=models.MatchValue(value=v))
            for k, v in {"scope": scope, **filters}.items()
        ]
        result = self.db.query_points(
            self.name,
            query=vector.tolist(),
            query_filter=models.Filter(must=conditions),
            limit=limit,
            search_params=models.SearchParams(exact=get_settings().qdrant_exact),
            with_payload=True,
            with_vectors=False,
        )
        return [(p.payload, p.score) for p in result.points]

    def delete(self, scope, keys):
        if keys and self.db.collection_exists(self.name):
            self.db.delete(
                self.name,
                points_selector=[point_id(scope, key) for key in keys],
                wait=True,
            )
