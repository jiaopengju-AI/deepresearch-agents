import pytest
from app.config import get_settings
from app.rag.embedders.hash import HashEmbedder
from app.retrieval.service import Collection, identity


@pytest.fixture
def vectors(monkeypatch):
    pytest.importorskip("qdrant_client")
    settings = get_settings()
    monkeypatch.setattr(settings, "qdrant_url", ":memory:")
    monkeypatch.setattr(settings, "vector_backend", "qdrant")
    return HashEmbedder(dim=64)


def test_scoped_collection(vectors):
    store = Collection("smoke", identity(vectors), 64)
    v = vectors.embed(["test"])[0]
    store.upsert([("a", "1", v, {}), ("b", "1", v, {})])
    assert len(store.search("a", vectors, "test", 10)) == 1
    store.delete("a", ["1"])
    assert not store.search("a", vectors, "test", 10)
    assert store.search("b", vectors, "test", 10)
    with pytest.raises(ValueError):
        store.search("a", HashEmbedder(dim=32), "test", 1)


def test_knowledge_generation_is_atomic(vectors, tmp_path, monkeypatch):
    from app.rag.index.manager import build_index
    from app.rag.pipeline import RagPipeline
    from app.rag.types import Chunk

    def build(text):
        build_index(
            [Chunk("one", "report", text, {"page": 1})],
            vectors,
            tmp_path,
            version="v2",
            chunker="test",
        )

    build("research")
    assert not (tmp_path / "vectors.npy").exists()

    def broken(*args):
        raise RuntimeError("offline")

    monkeypatch.setattr(Collection, "upsert", broken)
    with pytest.raises(RuntimeError):
        build("unpublished")
    pipeline = RagPipeline(tmp_path, embedder=vectors)
    assert pipeline.search("research")[0].chunk.text == "research"
    monkeypatch.setattr(Collection, "search", broken)
    assert pipeline.index.vector.search("research", vectors) == []


def test_memory_outbox_isolation_and_retry(vectors, tmp_path, monkeypatch):
    from app.agent.memory.store import SQLiteMemoryStore
    from app.agent.memory.schemas import MemoryItem, MemoryType, MemoryQuery
    from app.agent.memory.strategies.v5_scoped import ScopedRetriever
    from app.retrieval.sync import sync_once

    store = SQLiteMemoryStore(tmp_path / "m.db")
    record = MemoryItem(
        id="first",
        user_id="alice",
        type=MemoryType.SEMANTIC,
        content="history",
        normalized="history",
    )
    store.add(record)
    retriever = ScopedRetriever(store, vectors, view="routed")
    query = MemoryQuery(user_id="alice", query="history")
    with monkeypatch.context() as patch:

        def offline(*args):
            raise RuntimeError("unavailable")

        patch.setattr(Collection, "upsert", offline)
        with pytest.raises(RuntimeError):
            sync_once(store, vectors)
    assert sync_once(store, vectors) == 1
    assert retriever.retrieve(query)[0][0].id == "first"
    assert not retriever.retrieve(MemoryQuery(user_id="bob", query="history"))
    store.mark_used(["first"])
    assert sync_once(store, vectors) == 0
    record.content = "replacement"
    store.update(record)
    assert not retriever.retrieve(query)
    assert sync_once(store, vectors) == 1
    store.delete("first")
    assert not retriever.retrieve(query)
    assert sync_once(store, vectors) == 1
    assert not Collection("user_memories", identity(vectors), 64).search(
        "alice", vectors, "history", 5
    )
    store.close()


def test_evidence_lookup_and_expiry(vectors, monkeypatch):
    from app.retrieval import evidence

    monkeypatch.setattr(evidence, "local_encoder", lambda _: vectors)
    work = {
        "owner": "alice",
        "request_id": "task1",
        "evidence": {"E001": {"digest": "d1"}},
    }
    docs = {"E001": "unrelated " * 70 + "refunds"}
    assert evidence.search(work, docs, "refunds")[0]["id"] == "E001"
    store = evidence.collection(vectors)
    assert not store.search("task1", vectors, "refunds", 3, user_id="bob")
    assert not store.search("task2", vectors, "refunds", 3, user_id="alice")
    assert store.search("task1", vectors, "refunds", 3, user_id="alice")
    with monkeypatch.context() as patch:
        patch.setattr(
            evidence.time, "time", lambda: work["evidence"]["E001"]["until"] + 1
        )
        evidence.expire(vectors)
    assert not store.search("task1", vectors, "refunds", 3, user_id="alice")


def test_two_gap_budget_preserves_first_win(monkeypatch):
    from app.rag import adaptive
    from app.rag.types import Chunk, RetrievalHit

    monkeypatch.setattr(adaptive, "_requirements", lambda _: ["a", "b", "c"])
    monkeypatch.setattr(adaptive, "_terms", lambda t: {t})

    def fetch(text):
        return [RetrievalHit(Chunk(text, text, text, {}), 1, "test")]

    result = adaptive.search_with_evidence_check(
        "x", fetch, top_k=2, preserve_coverage=True, max_followups=2
    )
    assert result.queries == ["x", "a", "b"]
    assert [hit.chunk.text for hit in result.hits] == ["a", "b"]


def test_pair_rerank_and_fallback(monkeypatch, tmp_path):
    from app.retrieval import rerank

    monkeypatch.setattr(get_settings(), "cross_encoder_dir", tmp_path)
    monkeypatch.setattr(rerank, "scores", lambda *_: [0.1, 0.9])
    assert rerank.rerank("q", ["a", "b"], str) == ["b", "a"]

    def fail(*args):
        raise RuntimeError("offline")

    monkeypatch.setattr(rerank, "scores", fail)
    assert rerank.rerank("q", ["a", "b"], str) == ["a", "b"]


def test_context_loads_target_passages_only_when_compacting(monkeypatch, vectors):
    from langchain_core.messages import HumanMessage
    from app.agent.graph import research

    msgs = [HumanMessage(content="分析退款", id="request")]
    work = research.workspace({"messages": msgs})
    work["evidence"] = {"E001": {"source": "report", "preview": "摘要" * 100}}
    monkeypatch.setattr(
        research, "search_material", lambda *_: [{"id": "E001", "excerpt": "退款凭证"}]
    )
    assert "退款凭证" in research.model_view(msgs, work, 12, 120, semantic=True)[0].text
    assert (
        "退款凭证"
        not in research.model_view(msgs, work, 12, 8000, semantic=True)[0].text
    )
