"""Optional local single-logit ONNX cross-encoder. Preserve ranking on failure."""

import logging
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from threading import BoundedSemaphore

import numpy as np

from app.config import get_settings

logger = logging.getLogger(__name__)
_pool = ThreadPoolExecutor(max_workers=1)
_slot = BoundedSemaphore(1)


@lru_cache(maxsize=1)
def load_model(directory):
    import onnxruntime as ort
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
    tokenizer.enable_truncation(max_length=512)
    pad = tokenizer.token_to_id("<pad>")
    tokenizer.enable_padding(
        pad_id=pad if pad is not None else tokenizer.token_to_id("[PAD]") or 0
    )
    model = ort.InferenceSession(
        str(directory / "model.onnx"), providers=["CPUExecutionProvider"]
    )
    return tokenizer, model


def scores(directory, query, texts):
    tokenizer, model = load_model(directory)
    result = []
    for start in range(0, len(texts), 8):
        batch = tokenizer.encode_batch(
            [(query, text) for text in texts[start : start + 8]]
        )
        fields = {
            "input_ids": "ids",
            "attention_mask": "attention_mask",
            "token_type_ids": "type_ids",
        }
        inputs = {
            node.name: np.array(
                [getattr(item, fields[node.name]) for item in batch], dtype=np.int64
            )
            for node in model.get_inputs()
        }
        logits = model.run(None, inputs)[0].reshape(-1)
        if len(logits) != len(batch) or not np.isfinite(logits).all():
            raise ValueError("Expected one finite relevance logit per pair")
        result.extend(logits.tolist())
    return result


def rerank(query, items, text):
    settings = get_settings()
    directory = settings.cross_encoder_dir
    if not directory or len(items) < 2 or not _slot.acquire(blocking=False):
        return items
    try:
        future = _pool.submit(scores, directory, query, [text(item) for item in items])
    except Exception:
        _slot.release()
        logger.warning("Could not schedule reranking", exc_info=True)
        return items
    future.add_done_callback(lambda _: _slot.release())
    try:
        values = future.result(timeout=settings.rerank_timeout_seconds)
        return [
            items[i]
            for i in sorted(range(len(items)), key=values.__getitem__, reverse=True)
        ]
    except Exception:
        logger.warning(
            "Cross-encoder unavailable, preserving recall order", exc_info=True
        )
        return items
