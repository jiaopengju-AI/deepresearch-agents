from app.agent.memory.manager import MemoryManager
from app.agent.memory.store import InMemoryMemoryStore
from app.agent.memory.strategies.v5_scoped import ScopedMemoryStrategy
from app.agent.memory.preferences import PreferenceParser


def write(strategy, query, answer="结果", user="u", thread="t"):
    return strategy.write_from_task(
        user, thread, task_query=query, final_answer=answer
    )[-1]


def test_slots_and_temporary_override():
    m = ScopedMemoryStrategy(MemoryManager(store=InMemoryMemoryStore()))
    write(m, "以后用中文表格，深入分析，优先参考官方资料，用大白话，标注页码，先给结论")
    assert len(m.manager.store.list("u")) == 8
    write(m, "本次用英文，快速概览")
    current = m.read_for_task("u", "t", "这次用英文，快速概览")
    assert "中文" not in current and "深度研究" not in current and "表格" in current
    write(m, "取消研究深度偏好")
    block = m.read_for_task("u", "t", "分析公司财报")
    assert "深度研究" not in block and "中文" in block and "官方来源" in block


def test_ambiguous_intent():
    parser = PreferenceParser(None)
    for q in [
        "以后不要用英文",
        "以后用中文还是英文？",
        "这次取消默认表格偏好",
        "上次用英文",
        "以后分析公司财报",
        "他说“以后都用英文”",
    ]:
        assert not parser.parse(q)[1]


class SameMeaning:
    def embed(self, texts):
        return [[1.0, 0.0] for _ in texts]


def test_semantic_merge_and_conflict_boundaries():
    m = ScopedMemoryStrategy(MemoryManager(store=InMemoryMemoryStore()), SameMeaning())
    a = write(m, "查华东2025年营收")
    b = write(m, "请查询华东2025年的营收情况")
    assert a.id == b.id
    for q in [
        "查华东2025年利润",
        "查华北2025年营收",
        "查华东2024年营收",
        "不查华东2025年营收",
    ]:
        assert write(m, q).id != a.id
    assert write(m, a.metadata["query"], user="v").id != a.id
    assert write(m, a.metadata["query"], thread="other").id != a.id
    assert write(m, "查华东2025年营收", "修正").id != a.id
    assert write(m, "比较AB-12条款").id != write(m, "比较CD-12条款").id


def test_offline_exact_and_full_answer():
    m = ScopedMemoryStrategy(MemoryManager(store=InMemoryMemoryStore()))
    a = write(m, "研究退货政策", "x" * 121)
    assert write(m, "研究退货政策", "x" * 121).id == a.id
    assert write(m, "研究退货政策", "x" * 121 + "y").id != a.id
    assert write(m, "调研退货政策", "x" * 121).id != a.id


def test_forgetting_sqlite_and_outbox(tmp_path, monkeypatch):
    from datetime import datetime, timezone, timedelta
    from app.agent.memory.store import SQLiteMemoryStore
    from app.config import get_settings
    from app.agent.memory.history import retention

    settings = get_settings()
    monkeypatch.setattr(settings, "memory_history_limit", 2)
    monkeypatch.setattr(settings, "vector_backend", "qdrant")
    store = SQLiteMemoryStore(tmp_path / "m.db")
    m = ScopedMemoryStrategy(MemoryManager(store=store))
    try:
        a = write(m, "以后用中文")
        b = write(m, "第二次任务")
        other = write(m, "其他人的任务", user="v")
        now = datetime.now(timezone.utc)
        b.created_at = (now - timedelta(days=30)).isoformat()
        store.update(b)
        store.mark_used([a.id])
        assert retention(store.get(a.id), now) > retention(b, now)
        store.acknowledge_vectors(store.pending_vectors("x", 64))
        c = write(m, "第三次任务")
        assert store.get(b.id) is None and store.get(other.id)
        assert b.id in {row["memory_id"] for row in store.pending_vectors("x", 64)}
        a.created_at = (now - timedelta(days=90, seconds=1)).isoformat()
        store.update(a)
        assert store.get(a.id).is_expired()
        write(m, "第四次任务")
        assert not store.get(a.id) and store.get(c.id)
        assert len(store.preferences("u")) == 1
    finally:
        store.close()


def test_budget_skipped_items_not_reinforced():
    m = ScopedMemoryStrategy(MemoryManager(store=InMemoryMemoryStore()))
    write(m, "以后用中文表格")
    assert not m.read_for_task("u", "t", "查询", max_chars=1)
    assert all(i.use_count == 0 for i in m.manager.store.list("u"))


def test_history_query_metric_guard():
    import numpy as np

    class Encoder:
        def embed(self, texts):
            return np.ones((len(texts), 1))

        def embed_query(self, text):
            return np.ones(1)

    m = ScopedMemoryStrategy(MemoryManager(store=InMemoryMemoryStore()), Encoder())
    write(m, "查华东2025年营收")
    write(m, "查华东2025年利润")
    block = m.read_for_task("u", "x", "回顾上次营业收入")
    assert "营收" in block and "利润" not in block
    both = m.read_for_task("u", "x", "回顾上次营收和利润")
    assert "营收" in both and "利润" in both


def test_semantic_preferences_abstain_on_ties():
    from app.agent.memory.preferences import EXAMPLES
    import numpy as np

    class Encoder:
        def embed(self, texts):
            if len(texts) > 1:
                return np.repeat(np.eye(len(EXAMPLES)), 2, axis=0)
            if "小朋友" in texts[0]:
                return [np.eye(len(EXAMPLES))[2]]
            return np.ones((1, len(EXAMPLES)))

    parser = PreferenceParser(Encoder())
    assert parser.parse("以后讲给小朋友听")[1] == [("style", "通俗易懂", False)]
    assert not parser.parse("以后研究新能源产业")[1]


def test_cycle_renewal_and_reset(tmp_path):
    from datetime import datetime, timezone, timedelta
    from app.agent.memory.store import SQLiteMemoryStore

    store = SQLiteMemoryStore(tmp_path / "cycle.db")
    m = ScopedMemoryStrategy(MemoryManager(store=store))
    try:
        item = write(m, "分析消费市场")
        past = (datetime.now(timezone.utc) - timedelta(days=91)).isoformat()
        item.created_at = past
        store.add(item)
        store.mark_used([item.id])
        store.mark_used([item.id])
        assert not store.get(item.id).is_expired()
        m.read_for_task("u", "x", "新任务")
        renewed = store.get(item.id)
        assert renewed.metadata["review_uses"] == 2 and renewed.created_at == past
        assert renewed.updated_at == item.updated_at
        renewed.metadata["reviewed_at"] = past
        store.add(renewed)
        m.list_memories("u")
        assert store.get(item.id) is None
    finally:
        store.close()


def test_scoring_and_feedback():
    m = ScopedMemoryStrategy(MemoryManager(store=InMemoryMemoryStore()))
    item = m.write_from_task(
        "u",
        "t",
        task_query="请记住这次调研",
        final_answer="结果",
        artifacts=["a.pdf"],
        research={"phase": "answered", "evidence": {"E001": {}}},
    )[-1]
    assert item.metadata["score_parts"] == dict(
        completion=35, artifacts=30, intent=15, evidence=10
    )
    assert item.importance == 0.9
    assert m.feedback("v", item.id, True) is None
    assert m.feedback("u", item.id, True) == 1
    assert m.feedback("u", item.id, True) == 1
    assert m.feedback("u", item.id, False) == 0.9
    assert write(m, "普通任务").importance == 0.20
    partial = m.write_from_task(
        "u",
        "t",
        task_query="不要记住",
        final_answer="部分结果",
        research={"phase": "partial"},
    )[-1]
    assert partial.importance == 0.15


async def test_feedback_api(monkeypatch, tmp_path):
    from app.agent.memory import factory
    from app.agent.memory.store import SQLiteMemoryStore
    from app.api.server import rate_memory, MemoryFeedback
    from fastapi import HTTPException
    import pytest

    store = SQLiteMemoryStore(tmp_path / "feedback.db")
    m = ScopedMemoryStrategy(MemoryManager(store=store))
    monkeypatch.setattr(factory, "get_memory_strategy", lambda: m)
    try:
        item = write(m, "调研")
        with pytest.raises(HTTPException) as error:
            await rate_memory(item.id, MemoryFeedback(user_id="v", helpful=True))
        assert error.value.status_code == 404
        for _ in range(2):
            result = await rate_memory(
                item.id, MemoryFeedback(user_id="u", helpful=True)
            )
            assert result["importance"] == 0.30
        assert store.get(item.id).importance == 0.30
    finally:
        store.close()
