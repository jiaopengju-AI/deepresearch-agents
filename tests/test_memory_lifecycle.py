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
