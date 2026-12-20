"""Conservative episodic deduplication within one user's thread."""

from datetime import datetime, timezone
from math import log2
import json
import logging
import re
from hashlib import sha256

import numpy as np

from app.config import get_settings
from .manager import normalize_text, redact_pii
from .preferences import unit
from .schemas import MemoryItem, MemoryType

logger = logging.getLogger(__name__)
GUARDS = re.compile(
    r"[a-z]+(?:[-_]\w*?[0-9]+)*|[-+]?\d+(?:\.\d+)?%?|营收|营业收入|利润|毛利|销量|销售额|退货率|退款率|华[东西南北]|东北|西北|西南|增长|下降|减少|上升|下跌|不|无|未|禁止|排除|仅|超过|低于|去年|今年|上月|本月|[一二三四五六七八九十]+[月年季度]",
    re.I,
)


def fingerprint(*parts):
    return sha256(json.dumps(parts, ensure_ascii=False).encode()).hexdigest()


def anchors(text):
    return GUARDS.findall(text.lower().replace("营业收入", "营收"))


METRICS = re.compile(
    "毛利率|净利率|净利润|毛利润|毛利|利润|营收|销量|销售额|退货率|退款率"
)


def metrics(text):
    return set(METRICS.findall(text.replace("营业收入", "营收")))


def matches_metrics(item, requested):
    if not requested or item.type != MemoryType.EPISODIC:
        return True
    known = metrics(item.metadata.get("query") or "")
    return not known or not known.isdisjoint(requested)


def duplicate(records, query, result, encoder):
    if encoder is None or len(query) > 240 or len(query) < 5:
        return None
    guards = anchors(query)
    pool = [
        r
        for r in records
        if r.metadata.get("result_hash") == result
        and r.metadata.get("query")
        and metrics(r.metadata["query"]) == metrics(query)
        and anchors(r.metadata["query"]) == guards
    ][:32]
    if not pool:
        return None
    try:
        vectors = unit(encoder.embed([query] + [r.metadata["query"] for r in pool]))
        scores = vectors[1:] @ vectors[0]
        idx = int(np.argmax(scores))
        if scores[idx] >= get_settings().memory_dedup_cosine:
            return pool[idx]
    except Exception:
        logger.warning(
            "History encoder unavailable, using exact identity", exc_info=True
        )
    return None


def retention(item, now):
    """Half-life grows with actual injections, with bounded reinforcement."""
    if item.type != MemoryType.EPISODIC:
        return 1.0
    last = datetime.fromisoformat(item.last_used_at or item.created_at)
    age = max(0.0, (now - last).total_seconds() / 86400)
    reinforcement = 1 + min(2.0, log2(1 + item.use_count) / 2)
    half = get_settings().memory_half_life_days * reinforcement
    return (0.5 + 0.5 * item.importance) * 2 ** (-age / half)


def review(store, user):
    """Lazy review on the next interaction. Preserve original research date."""
    now = datetime.now(timezone.utc)
    for item in store.list(user):
        decision = item.review_status(now)
        if decision == "retire":
            store.delete(item.id)
        elif decision == "renew":
            item.metadata.update(
                reviewed_at=now.isoformat(), review_uses=item.use_count
            )
            store.add(item)


def prune(store, user, keep):
    # Only episodes created under this policy are subject to destructive eviction.
    now = datetime.now(timezone.utc)
    candidates = []
    for item in store.list(user):
        if (
            item.type != MemoryType.EPISODIC
            or item.metadata.get("policy") != "bounded-v1"
            or item.id == keep
        ):
            continue
        if item.is_expired():
            store.delete(item.id)
        else:
            candidates.append(item)
    candidates.sort(key=lambda x: (retention(x, now), x.created_at), reverse=True)
    for item in candidates[get_settings().memory_history_limit - 1 :]:
        store.delete(item.id)


def score_parts(task, answer, artifacts, research):
    """Integer points for auditability. Reserve ten for later feedback."""
    work = research or {}
    phase = work.get("phase")
    completion = {"answered": 35, "partial": 15}.get(phase, 20) if answer.strip() else 0
    explicit = bool(re.search("记住|长期保存|留档|以后还要用|下次继续|重点保留", task))
    if re.search("不要|不用|不必|无需|别记|别保存", task):
        explicit = False
    return {
        "completion": completion,
        "artifacts": 30 if artifacts else 0,
        "intent": 15 if explicit else 0,
        "evidence": 10 if work.get("evidence") else 0,
    }


def set_feedback(store, user, memory_id, helpful):
    item = store.get(memory_id)
    if (
        not item
        or item.user_id != user
        or item.type != MemoryType.EPISODIC
        or item.is_expired()
        or item.superseded_by
    ):
        return None
    if item.metadata.get("policy") != "bounded-v1":
        return None
    if item.metadata.get("feedback") is helpful:
        return item.importance
    base = item.metadata.setdefault("base_points", round(item.importance * 100))
    item.metadata["feedback"] = helpful
    item.importance = min(100, base + (10 if helpful else 0)) / 100
    store.add(item)
    return item.importance


def remember(store, encoder, user, thread, task, answer, artifacts, research=None):
    query = redact_pii(task).strip()
    result = fingerprint(answer.strip(), sorted(artifacts))
    key = "episode:" + fingerprint(user, thread, normalize_text(task), result)
    exact = store.find_by_normalized(user, key)
    if exact and not exact.is_expired():
        return exact
    records = sorted(
        (
            r
            for r in store.list(user)
            if r.type == MemoryType.EPISODIC
            and r.thread_id == thread
            and not r.is_expired()
        ),
        key=lambda r: r.updated_at,
        reverse=True,
    )
    match = (
        duplicate(records, query, result, encoder)
        if query == task.strip() and answer.strip()
        else None
    )
    if match:
        return match
    content = (
        f"任务：{query[:240]}；产出：{redact_pii(', '.join(artifacts))[:100] or '无'}；"
        f"结论：{redact_pii(answer)[:120]}"
    )
    parts = score_parts(task, answer, artifacts, research)
    base = sum(parts.values())
    item = MemoryItem(
        id=key,
        user_id=user,
        thread_id=thread,
        type=MemoryType.EPISODIC,
        source="task",
        normalized=key,
        content=content,
        ttl_days=get_settings().memory_history_days,
        importance=base / 100,
        metadata={
            "scope": "temporary",
            "score_parts": parts,
            "base_points": base,
            "policy": "bounded-v1",
            "result_hash": result,
            "query": query if len(query) <= 240 and query == task.strip() else "",
        },
    )
    store.add(item)
    return item
