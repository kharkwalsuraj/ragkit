from hashlib import sha256
from pathlib import Path

from ragkit.chunker import MarkdownChunker
from ragkit.config import Config
from ragkit.embedder import GeminiEmbedder
from ragkit.llm import GeminiLLM
from ragkit.parser import MinerUParser
from ragkit.reranker import CloudflareReranker
from ragkit.schema import Answer
from ragkit.store import QdrantStore


class RAG:
    def __init__(self, **settings):
        config = Config(**settings)
        self.config = config
        self.parser = MinerUParser(config.language, config.ocr)
        self.chunker = MarkdownChunker(config.chunk_size)
        self.embedder = GeminiEmbedder(config.gemini_key, config.embed_model, config.embed_dimensions)
        self.store = QdrantStore(config.qdrant_url, config.qdrant_key, config.qdrant_collection, config.embed_dimensions)
        self.reranker = CloudflareReranker(config.cf_account_id, config.cf_token, config.rerank_model)
        self.llm = GeminiLLM(config.gemini_key, config.llm_model)

    def add(self, path: str, collection: str = "default") -> str:
        """Stores a document and returns its ID. A file that is already stored is skipped."""
        file = Path(path)
        doc_id = sha256(file.read_bytes()).hexdigest()[:16]
        if self.store.exists(doc_id, collection):
            return doc_id

        chunks = self.chunker.chunk(self.parser.parse(str(file)), file.name, doc_id)
        if not chunks:
            raise ValueError(f"No text found in {file.name}")

        vectors = self.embedder.embed_documents([chunk.text for chunk in chunks], [chunk.heading for chunk in chunks])
        self.store.add(chunks, vectors, collection)
        return doc_id

    def ask(self, question: str, collection: str = "default") -> Answer:
        found = self.store.search(self.embedder.embed_query(question), self.config.fetch_k, collection)
        if not found:
            return Answer("No documents found in this collection.")

        sources = self.reranker.rerank(question, found, self.config.top_k)
        return Answer(self.llm.generate(question, sources), sources)

    def delete(self, doc_id: str, collection: str = "default"):
        self.store.delete(doc_id, collection)

    def close(self):
        for part in (self.parser, self.embedder, self.store, self.reranker, self.llm):
            part.close()
