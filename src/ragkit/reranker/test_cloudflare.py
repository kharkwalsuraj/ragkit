import os

from ragkit.reranker import CloudflareReranker
from ragkit.schema import Chunk, Source


def test_rerank(reranker: CloudflareReranker):
    texts = ["The stock market fell.", "Paris is the capital of France."]
    sources = [Source(Chunk(text, "a.pdf", "abc", "", position), 0.0) for position, text in enumerate(texts)]
    ranked = reranker.rerank("What is the capital of France?", sources, top_k=1)
    print(ranked[0].chunk.text, ranked[0].score)
    assert len(ranked) == 1 and "Paris" in ranked[0].chunk.text
    print("PASS: best match comes first")


def test_empty(reranker: CloudflareReranker):
    assert reranker.rerank("anything", []) == []
    print("PASS: empty input returns nothing")


if __name__ == "__main__":
    reranker = CloudflareReranker(os.environ["CLOUDFLARE_ACCOUNT_ID"], os.environ["CLOUDFLARE_API_TOKEN"])
    test_rerank(reranker)
    test_empty(reranker)
