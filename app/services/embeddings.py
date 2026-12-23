from functools import lru_cache

from google import genai
from google.genai import types

from app.config import get_settings

BATCH_SIZE = 50


class EmbeddingError(RuntimeError):
    """Raised when embeddings cannot be generated."""


@lru_cache
def _get_client() -> genai.Client:
    return genai.Client(api_key=get_settings().gemini_api_key.get_secret_value())


def _embed(texts: list[str]) -> list[list[float]]:
    settings = get_settings()
    vectors: list[list[float]] = []

    for start in range(0, len(texts), BATCH_SIZE):
        batch = texts[start : start + BATCH_SIZE]
        response = _get_client().models.embed_content(
            model=settings.gemini_embedding_model,
            contents=[
                types.Content(parts=[types.Part.from_text(text=text)])
                for text in batch
            ],
            config=types.EmbedContentConfig(
                output_dimensionality=settings.embedding_dim
            ),
        )
        embeddings = response.embeddings or []
        if len(embeddings) != len(batch):
            raise EmbeddingError("Embedding count does not match input count.")
        vectors.extend(list(item.values or []) for item in embeddings)

    return vectors


def embed_documents(chunks: list[str], title: str = "none") -> list[list[float]]:
    """Embed document chunks for retrieval."""
    return _embed([f"title: {title} | text: {chunk}" for chunk in chunks])


def embed_query(query: str) -> list[float]:
    """Embed a user question for retrieval."""
    return _embed([f"task: question answering | query: {query}"])[0]