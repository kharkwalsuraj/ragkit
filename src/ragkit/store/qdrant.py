from dataclasses import asdict
from uuid import NAMESPACE_URL, uuid5

from qdrant_client import QdrantClient, models

from ragkit.schema import Chunk, Source


class QdrantStore:
    """One Qdrant collection, with the user's `collection` names kept apart by a filter."""

    def __init__(self, url: str, api_key: str | None = None, name: str = "ragkit", dimensions: int = 768):
        self.client = QdrantClient(location=url, api_key=api_key)
        self.name = name

        if not self.client.collection_exists(name):
            vectors = models.VectorParams(size=dimensions, distance=models.Distance.COSINE)
            self.client.create_collection(name, vectors_config=vectors)

            # Qdrant Cloud needs an index on every field used in a filter
            if url != ":memory:":
                for field in ("collection", "doc_id"):
                    self.client.create_payload_index(name, field, models.PayloadSchemaType.KEYWORD)

    def add(self, chunks: list[Chunk], vectors: list[list[float]], collection: str = "default"):
        points = []
        for chunk, vector in zip(chunks, vectors):
            point_id = str(uuid5(NAMESPACE_URL, f"{collection}/{chunk.doc_id}/{chunk.position}"))
            points.append(models.PointStruct(id=point_id, vector=vector, payload={**asdict(chunk), "collection": collection}))

        self.client.upsert(self.name, points=points)

    def search(self, vector: list[float], limit: int = 20, collection: str = "default") -> list[Source]:
        response = self.client.query_points(self.name, query=vector, query_filter=make_filter(collection), limit=limit)
        sources = []

        for point in response.points:
            payload = dict(point.payload)
            payload.pop("collection")
            sources.append(Source(Chunk(**payload), point.score))

        return sources

    def exists(self, doc_id: str, collection: str = "default") -> bool:
        return self.client.count(self.name, count_filter=make_filter(collection, doc_id)).count > 0

    def delete(self, doc_id: str, collection: str = "default"):
        self.client.delete(self.name, points_selector=make_filter(collection, doc_id))

    def close(self):
        self.client.close()


def make_filter(collection: str, doc_id: str | None = None) -> models.Filter:
    values = {"collection": collection, "doc_id": doc_id}
    conditions = [models.FieldCondition(key=key, match=models.MatchValue(value=value)) for key, value in values.items() if value]
    return models.Filter(must=conditions)
