"""索引构建/加载的统一入口。"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from app.config import get_settings
from app.retrieval.knowledge import KnowledgeIndex
from app.retrieval.service import identity

from app.rag.embedders.base import Embedder
from app.rag.index.bm25_index import BM25Index
from app.rag.index.vector_index import VectorIndex
from app.rag.types import Chunk


@dataclass
class RagIndex:
    bm25: BM25Index
    vector: VectorIndex | KnowledgeIndex
    meta: dict

    @property
    def chunks(self) -> list[Chunk]:
        return self.bm25.chunks


def build_index(
    chunks: list[Chunk],
    embedder: Embedder,
    index_dir: str | Path,
    *,
    version: str,
    chunker: str,
) -> RagIndex:
    index_dir = Path(index_dir)
    index_dir.mkdir(parents=True, exist_ok=True)

    bm25 = BM25Index.build(chunks)
    vector = VectorIndex.build(chunks, embedder)
    generation = uuid4().hex
    remote = get_settings().vector_backend == "qdrant"
    if remote and vector.embedder_name == "hash" and embedder.name == "auto":
        raise RuntimeError("Automatic encoding failed; refusing to publish a hash fallback index")

    meta = {
        "version": version,
        "encoder_id": identity(embedder),
        "chunker": chunker,
        # 记录实际生效的 embedder（AutoEmbedder 可能已降级）
        "embedder": vector.embedder_name,
        "chunk_count": len(chunks),
        "dim": vector.dim,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    if remote:
        meta["generation"] = generation
        remote_index = KnowledgeIndex(chunks, meta)
        remote_index.upload(vector.vectors)
        bm25.save(index_dir / generation)
        vector = remote_index
    else:
        bm25.save(index_dir)
        vector.save(index_dir)
    pending = index_dir / f"{generation}.tmp"
    pending.write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    pending.replace(index_dir / "meta.json")
    return RagIndex(bm25=bm25, vector=vector, meta=meta)


def load_index(index_dir: str | Path) -> RagIndex:
    index_dir = Path(index_dir)
    meta_path = index_dir / "meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(
            f"RAG 索引不存在：{index_dir}/meta.json。"
            "请先运行：uv run python -m app.rag.ingest"
        )
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if "generation" in meta:
        bm25 = BM25Index.load(index_dir / meta["generation"])
        return RagIndex(bm25, KnowledgeIndex(bm25.chunks, meta), meta)
    bm25 = BM25Index.load(index_dir)
    vector = VectorIndex.load(index_dir)
    return RagIndex(bm25=bm25, vector=vector, meta=meta)
