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
