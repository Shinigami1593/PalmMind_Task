import uuid
from dataclasses import dataclass
from functools import lru_cache

from qdrant_client import QdrantClient, models

from app.config import get_settings

COLLECTION_NAME = "documents"


@dataclass(frozen=True)
class RetrievedChunk:
    """A chunk returned by a similarity search."""

    text: str
    filename: str
    chunk_index: int
    score: float


@lru_cache
def _get_client() -> QdrantClient:
    return QdrantClient(url=get_settings().qdrant_url)


def ensure_collection() -> None:
    """Create the collection if it does not exist."""
    client = _get_client()
    if not client.collection_exists(COLLECTION_NAME):
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=models.VectorParams(
                size=get_settings().embedding_dim,
                distance=models.Distance.COSINE,
            ),
        )


def upsert_chunks(
    document_id: str,
    filename: str,
    chunks: list[str],
    vectors: list[list[float]],
) -> None:
    """Store a document's chunks with their vectors."""
    points = [
        models.PointStruct(
            id=str(uuid.uuid4()),
            vector=vector,
            payload={
                "document_id": document_id,
                "filename": filename,
                "chunk_index": index,
                "text": chunk,
            },
        )
        for index, (chunk, vector) in enumerate(zip(chunks, vectors, strict=True))
    ]
    _get_client().upsert(collection_name=COLLECTION_NAME, points=points)


def search(vector: list[float], limit: int = 4) -> list[RetrievedChunk]:
    """Return the chunks most similar to the query vector."""
    result = _get_client().query_points(
        collection_name=COLLECTION_NAME,
        query=vector,
        limit=limit,
        with_payload=True,
    )
    return [
        RetrievedChunk(
            text=point.payload["text"],
            filename=point.payload["filename"],
            chunk_index=point.payload["chunk_index"],
            score=point.score,
        )
        for point in result.points
        if point.payload
    ]