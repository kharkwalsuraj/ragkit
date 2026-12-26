from google import genai
from google.genai import types

BATCH_SIZE = 100


class GeminiEmbedder:
    def __init__(self, api_key: str, model: str = "gemini-embedding-2", dimensions: int = 768):
        retry = types.HttpRetryOptions(attempts=5)
        self.client = genai.Client(api_key=api_key, http_options=types.HttpOptions(retry_options=retry))
        self.model = model
        self.dimensions = dimensions

    # gemini-embedding-2 takes the task as a text prefix instead of a task_type setting
    def embed_documents(self, texts: list[str], titles: list[str] | None = None) -> list[list[float]]:
        titles = titles or [""] * len(texts)
        return self.embed([f"title: {title or 'none'} | text: {text}" for title, text in zip(titles, texts)])

    def embed_query(self, text: str) -> list[float]:
        return self.embed([f"task: question answering | query: {text}"])[0]

    def embed(self, texts: list[str]) -> list[list[float]]:
        config = types.EmbedContentConfig(output_dimensionality=self.dimensions)
        vectors = []

        for start in range(0, len(texts), BATCH_SIZE):
            # each text needs its own Content, a plain list of strings returns one combined vector
            contents = [types.Content(parts=[types.Part.from_text(text=text)]) for text in texts[start:start + BATCH_SIZE]]
            response = self.client.models.embed_content(model=self.model, contents=contents, config=config)
            vectors.extend(item.values for item in response.embeddings)

        return vectors

    def close(self):
        self.client.close()
