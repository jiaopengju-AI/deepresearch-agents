"""Embedding 工厂：auto 优先真实 embedding，失败自动降级到离线 hash。"""

from __future__ import annotations

import logging

import numpy as np

from app.config import get_settings
from app.rag.embedders.base import Embedder
from app.rag.embedders.hash import HashEmbedder

logger = logging.getLogger(__name__)


class AutoEmbedder:
    """先试 primary，失败一次后永久切到 fallback，避免每次调用都等超时。"""

    name = "auto"

    def __init__(self, primary: Embedder, fallback: Embedder):
        self.primary = primary
        self.fallback = fallback
        self._use_fallback = False
        self.dim = getattr(primary, "dim", 0) or getattr(fallback, "dim", 512)

    @property
    def active_name(self) -> str:
        return self.fallback.name if self._use_fallback else self.primary.name

    def embed_query(self, text: str) -> np.ndarray:
        if not self._use_fallback:
            fn = getattr(self.primary, "embed_query", None)
            if callable(fn):
                return fn(text)
            return self.primary.embed([text])[0]
        fn = getattr(self.fallback, "embed_query", None)
        if callable(fn):
            return fn(text)
        return self.embed([text])[0]

    def embed(self, texts: list[str]) -> np.ndarray:
        if not self._use_fallback:
            try:
                matrix = self.primary.embed(texts)
                self.dim = int(matrix.shape[1])
                return matrix
            except Exception as exc:  # noqa: BLE001
                logger.warning("embedding 主后端失败，切换到离线 hash：%s", exc)
                self._use_fallback = True
                self.dim = getattr(self.fallback, "dim", 512)
        return self.fallback.embed(texts)


def get_embedder(backend: str | None = None, dim: int | None = None) -> Embedder:
    settings = get_settings()
    backend = (backend or settings.embedding_backend).lower()
    dim = dim or settings.embedding_dim

    if backend == "hash":
        return HashEmbedder(dim=dim)

    if backend in {"local", "auto"}:
        model_dir = settings.local_embedding_dir
        if (model_dir / "model.onnx").exists():
            try:
                from app.retrieval.service import local_encoder

                primary = local_encoder(model_dir)
                if backend == "local":
                    return primary
                return AutoEmbedder(primary=primary, fallback=HashEmbedder(dim=dim))
            except Exception as exc:  # noqa: BLE001
                if backend == "local":
                    raise
                logger.warning("本地 embedding 不可用，尝试 zhipu：%s", exc)
        elif backend == "local":
            raise FileNotFoundError(
                f"本地 embedding 模型不存在：{model_dir / 'model.onnx'}"
            )

    if backend in {"zhipu", "auto"}:
        try:
            from app.rag.embedders.zhipu import ZhipuEmbedder

            primary = ZhipuEmbedder(model=settings.embedding_model)
        except Exception as exc:  # noqa: BLE001
            if backend == "zhipu":
                raise
            logger.warning("初始化 embedding 失败，使用离线 hash：%s", exc)
            return HashEmbedder(dim=dim)

        if backend == "zhipu":
            return primary
        return AutoEmbedder(primary=primary, fallback=HashEmbedder(dim=dim))

    raise ValueError(f"未知 embedding 后端：{backend}")
