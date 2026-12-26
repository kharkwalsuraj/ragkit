import os

from ragkit.schema import Chunk
from ragkit.store import QdrantStore


def test_add_and_search(store: QdrantStore):
    chunks = [Chunk("cats", "a.pdf", "test-doc", "", 0), Chunk("stocks", "a.pdf", "test-doc", "", 1)]
    store.add(chunks, [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    found = store.search([0.9, 0.1, 0.0], limit=1)
    print(found)
    assert found[0].chunk.text == "cats"
    print("PASS: nearest chunk found")


def test_collections_are_separate(store: QdrantStore):
    assert store.search([1.0, 0.0, 0.0], collection="someone-else") == []
    print("PASS: other collections see nothing")


def test_delete(store: QdrantStore):
    assert store.exists("test-doc")
    store.delete("test-doc")
    assert not store.exists("test-doc")
    print("PASS: document deleted")


if __name__ == "__main__":
    # uses your cluster when QDRANT_URL is set, otherwise runs in memory
    url = os.getenv("QDRANT_URL") or ":memory:"
    store = QdrantStore(url, os.getenv("QDRANT_API_KEY"), name="ragkit_test", dimensions=3)
    try:
        test_add_and_search(store)
        test_collections_are_separate(store)
        test_delete(store)
    finally:
        store.client.delete_collection("ragkit_test")
        store.close()
