# ragkit

A small server-side RAG toolkit for Python. All the heavy work runs on cloud services.

| Step   | Service                              |
| ------ | ------------------------------------ |
| Parse  | MinerU (no token needed)             |
| Chunk  | semantic-text-splitter               |
| Embed  | Gemini `gemini-embedding-2`          |
| Store  | Qdrant Cloud                         |
| Rerank | Cloudflare `bge-reranker-base`       |
| Answer | Gemini `gemini-3.5-flash-lite`       |

## Install

```bash
uv add "git+https://github.com/<user>/<repo>@v2"
```

## Keys

Pass them to `RAG(...)`, or set them as environment variables.

| Argument        | Environment variable    | Where to get it           |
| --------------- | ----------------------- | ------------------------- |
| `gemini_key`    | `GEMINI_API_KEY`        | Google AI Studio          |
| `qdrant_url`    | `QDRANT_URL`            | Qdrant Cloud cluster page |
| `qdrant_key`    | `QDRANT_API_KEY`        | Qdrant Cloud cluster page |
| `cf_account_id` | `CLOUDFLARE_ACCOUNT_ID` | Cloudflare dashboard      |
| `cf_token`      | `CLOUDFLARE_API_TOKEN`  | Workers AI API token      |

## Usage

```python
from ragkit import RAG

rag = RAG()

doc_id = rag.add("report.pdf")
answer = rag.ask("What was the revenue?")
print(answer.text)

for source in answer.sources:
    print(source.chunk.file, source.chunk.heading, source.score)

rag.delete(doc_id)
rag.close()
```

`add`, `ask` and `delete` accept `collection="..."` to keep users' documents apart.

Other settings, such as `llm_model`, `language`, `ocr`, `chunk_size` and `top_k`, are listed in `config.py`.

Each module also works on its own, for example `from ragkit.parser import MinerUParser`.

## Tests

Clone the repo, copy `.env.example` to `.env`, fill it in, then run any of these:

```bash
uv run python -m ragkit.parser.test_mineru          # add a file path to test your own file
uv run python -m ragkit.chunker.test_markdown       # no keys needed
uv run --env-file .env python -m ragkit.embedder.test_gemini
uv run --env-file .env python -m ragkit.store.test_qdrant
uv run --env-file .env python -m ragkit.reranker.test_cloudflare
uv run --env-file .env python -m ragkit.llm.test_gemini
```

## Limits

- Files up to 10 MB and 20 pages (MinerU's no-token mode).
- No page numbers, so sources show the file and heading.
- A table bigger than one chunk is split, and later parts have no header row.
- A free Qdrant cluster is suspended after a week without use.
- Documents are sent to third-party services, so avoid sensitive data.
