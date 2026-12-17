"""
混合检索：BM25 + dense，用 RRF 融合。

RRF（Reciprocal Rank Fusion）
-----------------------------
score(d) = sum_i 1 / (k + rank_i(d))

优点：
- 不需要把 BM25 分数和余弦分数校准到同一量纲；
- 对某一路召回缺失比较鲁棒；
- 实现简单，工业界常用。

k 通常取 60；rank 从 1 开始。
"""

from __future__ import annotations

from app.rag.embedders.base import Embedder
from app.rag.index.bm25_index import BM25Index
from app.rag.index.vector_index import VectorIndex
from app.retrieval.knowledge import KnowledgeIndex
from app.rag.types import Chunk, RetrievalHit


def _key(chunk: Chunk) -> str:
    return chunk.chunk_id


def reciprocal_rank_fusion(
    result_lists: list[list[tuple[Chunk, float]]],
    *,
    retriever_names: list[str],
    k: int = 60,
    top_k: int = 20,
    weights: list[float] | None = None,
) -> list[RetrievalHit]:
    scores: dict[str, float] = {}
    chunks: dict[str, Chunk] = {}
    sources: dict[str, set[str]] = {}

    if weights is None:
        weights = [1.0] * len(result_lists)

    for index, (results, name) in enumerate(zip(result_lists, retriever_names)):
        weight = weights[index] if index < len(weights) else 1.0
        for rank, item in enumerate(results, start=1):
            if isinstance(item, RetrievalHit):
                chunk = item.chunk
            else:
                chunk, _score = item
            key = _key(chunk)
            chunks[key] = chunk
            scores[key] = scores.get(key, 0.0) + weight / (k + rank)
            sources.setdefault(key, set()).add(name)

    ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)[:top_k]
    return [
        RetrievalHit(
            chunk=chunks[key],
            score=score,
            retriever="+".join(sorted(sources[key])),
        )
        for key, score in ranked
    ]


class HybridRetriever:
    version = "v2"

    def __init__(self, bm25: BM25Index, vector: VectorIndex | KnowledgeIndex, embedder: Embedder):
        self.bm25 = bm25
        self.vector = vector
        self.embedder = embedder

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        candidate_k: int = 20,
        weights: list[float] | None = None,
    ) -> list[RetrievalHit]:
        bm25_results = self.bm25.search(query, top_k=candidate_k)
        dense_results = self.vector.search(query, self.embedder, top_k=candidate_k)
        return reciprocal_rank_fusion(
            [bm25_results, dense_results],
            retriever_names=["bm25", "dense"],
            top_k=top_k,
            weights=weights,
        )
