"""
RAG 管线：检索 -> 融合 -> 重排 -> 组装上下文。

版本：
- v1：BM25 only；用来做基线；
- v2：BM25 + dense + RRF + heuristic rerank；
- v3：在 v2 基础上启用 parent-child 展开；query rewrite / LLM rerank 作为可选开关。

对外只暴露 `search()` 和 `format_context()`，Agent 工具和评测脚本共用，
保证“线上”和“评测”走同一条路径。
"""

from __future__ import annotations

import json
import logging

from app.retrieval.rerank import rerank as rank_pairs
from app.retrieval.service import identity, local_encoder
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

from app.config import get_settings
from app.rag.embedders.base import Embedder
from app.rag.embedders.factory import get_embedder
from app.rag.index.manager import RagIndex, load_index
from app.rag.query.rewrite import MultiQueryRewriter
from app.rag.rerankers.heuristic import HeuristicReranker
from app.rag.retrievers.hybrid import HybridRetriever, reciprocal_rank_fusion
from app.rag.types import RetrievalHit


class RagPipeline:
    def __init__(
        self,
        index_dir: str | Path,
        *,
        version: str = "v2",
        embedder: Embedder | None = None,
        rerank: bool = True,
        dense_only: bool = False,
    ):
        self.index_dir = Path(index_dir)
        self.version = version
        # 评测用的消融开关：dense_only 走纯向量，rerank=False 去掉启发式重排
        self.rerank_enabled = rerank
        self.dense_only = dense_only
        self.index: RagIndex = load_index(index_dir)
        settings = get_settings()
        # 必须用“建索引时实际使用的 embedder”，而不是当前配置：
        # 如果建索引时 zhipu 限流降级到了 hash，这里再用 zhipu 会维度不一致。
        if embedder is None:
            embedder_name = self.index.meta.get("embedder", "hash")
            if embedder_name == "hash":
                from app.rag.embedders.hash import HashEmbedder

                embedder = HashEmbedder(dim=int(self.index.meta.get("dim") or 512))
            elif embedder_name == "zhipu":
                embedder = get_embedder("zhipu")
            elif embedder_name in {"local_bge", "local"}:
                try:
                    embedder = local_encoder(settings.local_embedding_dir)
                except Exception:
                    logging.getLogger(__name__).warning("Local encoder unavailable, using BM25", exc_info=True)
            else:
                embedder = get_embedder("auto")
        expected = self.index.meta.get("encoder_id")
        if embedder and expected and identity(embedder) != expected:
            logging.getLogger(__name__).warning("Encoder mismatch; rebuild required. Using BM25.")
            embedder = None
        self.embedder = embedder
        self.reranker = HeuristicReranker()
        self.rewriter = MultiQueryRewriter() if version == "v3" else None

    def _expand_parent(self, hits: list[RetrievalHit]) -> list[RetrievalHit]:
        """v3：child 命中后，用 parent_text 提供更完整的上下文，并按 parent 去重。"""
        if self.version != "v3":
            return hits

        expanded: list[RetrievalHit] = []
        seen_parents: set[str] = set()
        for hit in hits:
            parent_text = hit.chunk.metadata.get("parent_text")
            parent_id = hit.chunk.metadata.get("parent_id")
            if parent_text and parent_id:
                if parent_id in seen_parents:
                    continue
                seen_parents.add(parent_id)
                parent_chunk = replace(
                    hit.chunk,
                    text=str(parent_text),
                    metadata={**hit.chunk.metadata, "expanded_from": hit.chunk.chunk_id},
                )
                expanded.append(replace(hit, chunk=parent_chunk))
            else:
                expanded.append(hit)
        return expanded

    def search(
        self,
        query: str,
        *,
        top_k: int | None = None,
        candidate_k: int | None = None,
        doc_filter: str = "",
    ) -> list[RetrievalHit]:
        settings = get_settings()
        top_k = top_k or settings.rag_top_k
        candidate_k = candidate_k or settings.rag_candidate_k

        if self.version == "v1" or self.embedder is None:
            raw = self.index.bm25.search(query, top_k=top_k)
            hits = [
                RetrievalHit(chunk=chunk, score=score, retriever="bm25")
                for chunk, score in raw
            ]
        elif self.dense_only:
            raw = self.index.vector.search(
                query, self.embedder, top_k=max(top_k, candidate_k)
            )
            hits = [
                RetrievalHit(chunk=chunk, score=score, retriever="dense")
                for chunk, score in raw
            ]
            if self.version == "v3":
                hits = self._expand_parent(hits)
            hits = hits[:top_k]
        else:
            retriever = HybridRetriever(
                self.index.bm25, self.index.vector, self.embedder
            )
            rrf_weights = [settings.rag_bm25_weight, settings.rag_dense_weight]
            queries = [query]
            if self.version == "v3" and settings.rag_enable_query_rewrite and self.rewriter:
                queries.extend(self.rewriter.rewrite(query))

            if len(queries) == 1:
                hits = retriever.search(
                    query,
                    top_k=max(top_k, candidate_k),
                    candidate_k=candidate_k,
                    weights=rrf_weights,
                )
            else:
                result_lists = [
                    retriever.search(
                        variant,
                        top_k=max(top_k, candidate_k),
                        candidate_k=candidate_k,
                        weights=rrf_weights,
                    )
                    for variant in queries
                ]
                hits = reciprocal_rank_fusion(
                    [list(results) for results in result_lists],
                    retriever_names=[f"variant{i}" for i in range(len(queries))],
                    top_k=max(top_k, candidate_k),
                    # 原 query 权重更高：改写只做补充，不喧宾夺主。
                    weights=[2.0] + [1.0] * (len(queries) - 1),
                )

            if self.rerank_enabled and settings.cross_encoder_dir:
                hits = rank_pairs(query, hits, lambda hit: hit.chunk.text)
            elif self.rerank_enabled:
                hits = self.reranker.rerank(query, hits, top_k=max(top_k, candidate_k))
            hits = self._expand_parent(hits)
            if settings.rag_enable_llm_rerank:
                from app.rag.rerankers.llm import LLMReranker

                hits = LLMReranker().rerank(query, hits, top_k=max(top_k, candidate_k))
            if self.version == "v3" and self.rerank_enabled and not settings.cross_encoder_dir:
                # parent 文本比 child 长，重新用词面覆盖度排一次，
                # 避免“child 命中但 parent 与问题无关”的噪声排到前面。
                hits = self.reranker.rerank(query, hits, top_k=max(top_k, candidate_k))
            hits = hits[:top_k]

        if doc_filter:
            keyword = doc_filter.lower()
            hits = [
                hit
                for hit in hits
                if keyword in str(hit.chunk.metadata.get("source", "")).lower()
                or keyword in str(hit.chunk.metadata.get("title", "")).lower()
            ]
        return hits

    @staticmethod
    def format_context(hits: list[RetrievalHit], max_chars: int = 4000) -> str:
        """把召回结果拼成带引用 ID 的上下文。"""
        blocks: list[str] = []
        used = 0
        for index, hit in enumerate(hits, start=1):
            hit.citation_id = f"S{index}"
            meta = hit.chunk.metadata
            header = (
                f"[{hit.citation_id}] 《{meta.get('title', '')}》"
                f" page={meta.get('page', '-')} section={meta.get('section', '-')}"
            )
            body = hit.chunk.text.strip()
            remaining = max_chars - used - len(header) - 2
            if remaining <= 0:
                break
            body = body[:remaining]
            blocks.append(f"{header}\n{body}")
            used += len(header) + len(body) + 2
        return "\n\n".join(blocks)

    def search_payload(
        self,
        query: str,
        *,
        top_k: int | None = None,
        candidate_k: int | None = None,
        doc_filter: str = "",
        max_context_chars: int = 4000,
    ) -> dict:
        settings = get_settings()
        diagnostics = {}
        if settings.rag_enable_evidence_followup or settings.rag_preserve_coverage:
            from app.rag.adaptive import search_with_evidence_check

            limit = top_k or settings.rag_top_k
            pool_size = max(limit, candidate_k or settings.rag_candidate_k)
            trace = search_with_evidence_check(
                query,
                lambda text: self.search(
                    text,
                    top_k=pool_size,
                    candidate_k=pool_size,
                    doc_filter=doc_filter,
                ),
                top_k=limit,
                preserve_coverage=settings.rag_preserve_coverage,
                max_followups=settings.rag_max_followups if settings.rag_preserve_coverage else 1,
            )
            hits = trace.hits
            diagnostics["evidence_followup"] = {
                "queries": trace.queries,
                "requirements": trace.requirements,
                "first_pass_coverage": trace.first_pass_coverage,
                "promoted": trace.promoted,
            }
        else:
            hits = self.search(
                query,
                top_k=top_k,
                candidate_k=candidate_k,
                doc_filter=doc_filter,
            )
        context = self.format_context(hits, max_chars=max_context_chars)
        return {
            **diagnostics,
            "query": query,
            "index_version": self.index.meta.get("version"),
            "embedder": self.index.meta.get("embedder"),
            "results": [hit.to_dict() for hit in hits],
            "context": context,
        }


@lru_cache(maxsize=4)
def get_pipeline(
    version: str | None = None,
    index_dir: str | Path | None = None,
) -> RagPipeline:
    settings = get_settings()
    return RagPipeline(
        index_dir or settings.rag_index_dir,
        version=version or settings.rag_version,
    )


def main() -> None:
    """命令行调试：uv run python -m app.rag.pipeline --query ..."""
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--query", required=True)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--version", default=None)
    args = parser.parse_args()

    pipeline = get_pipeline(args.version)
    payload = pipeline.search_payload(args.query, top_k=args.top_k)
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
