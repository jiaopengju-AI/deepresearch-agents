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
