
import uuid
from datetime import datetime
from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from google.genai.errors import APIError
from pydantic import BaseModel, ConfigDict
from sqlalchemy.orm import Session

from app.database import get_db
from app.models import ChunkingStrategy, Document
from app.services.chunking import chunk_text
from app.services.embeddings import EmbeddingError, embed_documents
from app.services.extraction import ExtractionError, extract_text
from app.services.vector_store import upsert_chunks

MAX_FILE_SIZE = 5 * 1024 * 1024

router = APIRouter(prefix="/documents", tags=["documents"])


class DocumentResponse(BaseModel):
    """Metadata returned after ingestion."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    filename: str
    file_type: str
    chunking_strategy: ChunkingStrategy
    chunk_count: int
    created_at: datetime


@router.post("", response_model=DocumentResponse, status_code=status.HTTP_201_CREATED)
def ingest_document(
    file: Annotated[UploadFile, File()],
    db: Annotated[Session, Depends(get_db)],
    strategy: Annotated[ChunkingStrategy, Form()] = ChunkingStrategy.FIXED,
) -> Document:
    """Extract, chunk, embed and store an uploaded .pdf or .txt file."""
    content = file.file.read(MAX_FILE_SIZE + 1)
    if len(content) > MAX_FILE_SIZE:
        raise HTTPException(413, "File is larger than 5 MB.")

    filename = file.filename or ""
    try:
        chunks = chunk_text(extract_text(filename, content), strategy)
    except ExtractionError as exc:
        raise HTTPException(400, str(exc)) from exc

    document_id = str(uuid.uuid4())
    try:
        vectors = embed_documents(chunks)
    except (APIError, EmbeddingError) as exc:
        raise HTTPException(502, "Embedding service failed.") from exc

    upsert_chunks(document_id, filename, chunks, vectors)

    document = Document(
        id=document_id,
        filename=filename,
        file_type=filename.rsplit(".", 1)[-1].lower(),
        chunking_strategy=strategy,
        chunk_count=len(chunks),
    )
    db.add(document)
    db.commit()
    return document