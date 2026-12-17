"""Knowledge index adapter. The active generation is selected by meta.json."""

import logging
from app.retrieval.service import Collection

logger = logging.getLogger(__name__)


class KnowledgeIndex:
    def __init__(self, chunks, meta):
        self.chunks = {chunk.chunk_id: chunk for chunk in chunks}
        self.scope = meta["generation"]
        self.model = meta["encoder_id"]
        self.dim = meta["dim"]
        self.embedder_name = meta["embedder"]

    def upload(self, vectors):
        rows = [
            (
                self.scope,
                chunk.chunk_id,
                vector,
                {
                    "doc_id": chunk.doc_id,
                    "page": chunk.metadata.get("page"),
                    "title": chunk.metadata.get("title"),
                    "source": chunk.metadata.get("source"),
                },
            )
            for chunk, vector in zip(self.chunks.values(), vectors, strict=True)
        ]
        Collection("knowledge_chunks", self.model, self.dim).upsert(rows)

    def search(self, query, embedder, top_k=20):
        if embedder is None:
            return []
        try:
            store = Collection("knowledge_chunks", self.model, self.dim)
            hits = store.search(self.scope, embedder, query, top_k)
            return [
                (self.chunks[p["key"]], score)
                for p, score in hits
                if p["key"] in self.chunks
            ]
        except Exception:
            logger.warning(
                "Knowledge vector search unavailable, retaining BM25", exc_info=True
            )
            return []
