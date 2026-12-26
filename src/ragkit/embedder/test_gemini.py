import os

from ragkit.embedder import GeminiEmbedder


def test_documents(embedder: GeminiEmbedder):
    vectors = embedder.embed_documents(["Cats are small pets.", "The stock market fell."])
    print(f"{len(vectors)} vectors of size {len(vectors[0])}")
    assert len(vectors) == 2 and len(vectors[0]) == 768
    print("PASS: one vector per text")


def test_query(embedder: GeminiEmbedder):
    query = embedder.embed_query("Which animal is a pet?")
    cats, stocks = embedder.embed_documents(["Cats are small pets.", "The stock market fell."])
    close = sum(a * b for a, b in zip(query, cats))
    far = sum(a * b for a, b in zip(query, stocks))
    print(f"cats: {close:.3f}, stocks: {far:.3f}")
    assert close > far
    print("PASS: related text scores higher")


if __name__ == "__main__":
    embedder = GeminiEmbedder(os.environ["GEMINI_API_KEY"])
    test_documents(embedder)
    test_query(embedder)
