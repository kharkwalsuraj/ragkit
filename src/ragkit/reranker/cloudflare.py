import httpx

from ragkit.schema import Source


class CloudflareReranker:
    def __init__(self, account_id: str, token: str, model: str = "@cf/baai/bge-reranker-base"):
        self.url = f"https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/run/{model}"
        self.client = httpx.Client(headers={"Authorization": f"Bearer {token}"}, timeout=60)

    def rerank(self, query: str, sources: list[Source], top_k: int = 5) -> list[Source]:
        if not sources:
            return []

        contexts = [{"text": source.chunk.text} for source in sources]
        response = self.client.post(self.url, json={"query": query, "contexts": contexts, "top_k": top_k})
        response.raise_for_status()

        # each result's id is the position of the text we sent
        results = response.json()["result"]["response"]
        ranked = [Source(sources[item["id"]].chunk, item["score"]) for item in results]
        return sorted(ranked, key=lambda source: source.score, reverse=True)[:top_k]

    def close(self):
        self.client.close()
