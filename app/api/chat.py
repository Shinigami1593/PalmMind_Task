"""Conversational RAG API."""

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException
from google.genai.errors import APIError
from pydantic import BaseModel, Field
from redis.exceptions import RedisError
from sqlalchemy.orm import Session

from app.database import get_db
from app.services.embeddings import EmbeddingError
from app.services.llm import LLMError
from app.services.rag import handle_chat

router = APIRouter(prefix="/chat", tags=["chat"])


class ChatRequest(BaseModel):
    """A user message within a session."""

    session_id: str = Field(min_length=1, max_length=100)
    message: str = Field(min_length=1, max_length=2000)


class ChatResponse(BaseModel):
    """The assistant's reply."""

    session_id: str
    answer: str
    sources: list[str]


@router.post("", response_model=ChatResponse)
def chat(
    request: ChatRequest,
    db: Annotated[Session, Depends(get_db)],
) -> ChatResponse:
    """Answer a question or handle an interview booking."""
    try:
        result = handle_chat(db, request.session_id, request.message)
    except (APIError, LLMError, EmbeddingError) as exc:
        raise HTTPException(503, "The AI service is unavailable. Try again.") from exc
    except RedisError as exc:
        raise HTTPException(503, "Chat memory is unavailable.") from exc

    return ChatResponse(
        session_id=request.session_id,
        answer=result.answer,
        sources=result.sources,
    )