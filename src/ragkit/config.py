import os
from dataclasses import dataclass

ENV_NAMES = {
    "gemini_key": "GEMINI_API_KEY",
    "qdrant_url": "QDRANT_URL",
    "qdrant_key": "QDRANT_API_KEY",
    "cf_account_id": "CLOUDFLARE_ACCOUNT_ID",
    "cf_token": "CLOUDFLARE_API_TOKEN",
}


@dataclass
class Config:
    gemini_key: str | None = None
    qdrant_url: str | None = None
    qdrant_key: str | None = None
    cf_account_id: str | None = None
    cf_token: str | None = None

    llm_model: str = "gemini-3.5-flash-lite"
    embed_model: str = "gemini-embedding-2"
    embed_dimensions: int = 768
    rerank_model: str = "@cf/baai/bge-reranker-base"
    qdrant_collection: str = "ragkit"

    language: str = "en"
    ocr: bool = False
    chunk_size: int = 1500  # in characters, kept small for the reranker's input limit
    fetch_k: int = 20
    top_k: int = 5

    def __post_init__(self):
        for name, env in ENV_NAMES.items():
            setattr(self, name, getattr(self, name) or os.getenv(env))

        # an in-memory Qdrant needs no API key
        optional = {"qdrant_key"} if self.qdrant_url == ":memory:" else set()
        missing = [f"{name} (or {env})" for name, env in ENV_NAMES.items() if not getattr(self, name) and name not in optional]
        if missing:
            raise ValueError(f"Missing settings: {', '.join(missing)}")
