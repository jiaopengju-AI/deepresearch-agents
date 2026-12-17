"""本地 BGE 中文 embedding（ONNX Runtime，无需 torch）。

为什么用 ONNX
-------------
这台机器没有 torch，也不方便从外网装大依赖；但 `onnxruntime` 已经在了。
bge-small-zh-v1.5 只有 24M 参数、512 维，ONNX 权重约 90MB，CPU 上给几千个 chunk
做一次全量编码是分钟级，完全够用。

模型文件从 ModelScope 下载（Xenova/bge-small-zh-v1.5，单文件 ONNX）：
    data/models/bge-small-zh-v1.5/
      ├── model.onnx
      └── tokenizer.json

用法上有一个容易忽略的点：BGE 检索时 **query 要加指令前缀，文档不加**。
所以除了 `embed()`，这里额外提供 `embed_query()`，pipeline 查询侧优先调用它。
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

# BGE 中文检索指令（v1.5 官方推荐写法）
QUERY_INSTRUCTION = "为这个句子生成表示以用于检索相关文章："


class LocalBGEEmbedder:
    name = "local_bge"

    def __init__(
        self,
        model_dir: str | Path,
        *,
        dim: int = 512,
        max_length: int = 512,
        batch_size: int = 16,
        query_instruction: str = QUERY_INSTRUCTION,
    ):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        model_dir = Path(model_dir)
        onnx_path = model_dir / "model.onnx"
        tokenizer_path = model_dir / "tokenizer.json"
        if not onnx_path.exists():
            raise FileNotFoundError(
                f"本地 embedding 模型不存在：{onnx_path}。"
                "请把 bge-small-zh-v1.5 的 model.onnx / tokenizer.json 放到该目录。"
            )
        if not tokenizer_path.exists():
            raise FileNotFoundError(f"tokenizer.json 不存在：{tokenizer_path}")

        from hashlib import file_digest

        with onnx_path.open("rb") as stream:
            digest = file_digest(stream, "sha256")
        digest.update(tokenizer_path.read_bytes())
        digest.update(f"{max_length}:{query_instruction}".encode())
        self.revision = digest.hexdigest()
        self.dim = dim
        self.max_length = max_length
        self.batch_size = batch_size
        self.query_instruction = query_instruction

        self.tokenizer = Tokenizer.from_file(str(tokenizer_path))
        self.tokenizer.enable_truncation(max_length=max_length)
        self.tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")

        options = ort.SessionOptions()
        options.log_severity_level = 3
        options.intra_op_num_threads = 4
        self.session = ort.InferenceSession(
            str(onnx_path),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        output_dim = self.session.get_outputs()[0].shape[-1]
        if isinstance(output_dim, int):
            self.dim = output_dim
        self._input_names = {i.name for i in self.session.get_inputs()}

    # ------------------------------------------------------------------
    def _encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)

        vectors: list[np.ndarray] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            encodings = self.tokenizer.encode_batch(batch)
            input_ids = np.asarray([e.ids for e in encodings], dtype=np.int64)
            attention_mask = np.asarray(
                [e.attention_mask for e in encodings], dtype=np.int64
            )
            feeds = {"input_ids": input_ids, "attention_mask": attention_mask}
            if "token_type_ids" in self._input_names:
                feeds["token_type_ids"] = np.zeros_like(input_ids)

            hidden = self.session.run(None, feeds)[0]
            # BGE v1.5 用 CLS pooling
            pooled = hidden[:, 0, :].astype(np.float32)
            norms = np.linalg.norm(pooled, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            vectors.append(pooled / norms)

        return np.vstack(vectors)

    # ------------------------------------------------------------------
    def embed(self, texts: list[str]) -> np.ndarray:
        """编码文档：不加指令前缀。"""
        return self._encode(texts)

    def embed_query(self, text: str) -> np.ndarray:
        """编码查询：加 BGE 检索指令。"""
        return self._encode([self.query_instruction + text])[0]
