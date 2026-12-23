"""Chat history stored in Redis."""

from functools import lru_cache
from typing import Literal

from pydantic import BaseModel
from redis import Redis

from app.config import get_settings

MAX_MESSAGES = 10
SESSION_TTL_SECONDS = 24 * 60 * 60


class ChatMessage(BaseModel):
    """A single message in a conversation."""

    role: Literal["user", "assistant"]
    content: str


@lru_cache
def _get_client() -> Redis:
    return Redis.from_url(get_settings().redis_url, decode_responses=True)


def _key(session_id: str) -> str:
    return f"chat:{session_id}"


def get_history(session_id: str) -> list[ChatMessage]:
    """Return the recent messages of a session, oldest first."""
    raw_messages = _get_client().lrange(_key(session_id), 0, -1)
    return [ChatMessage.model_validate_json(raw) for raw in raw_messages]


def append_turn(session_id: str, question: str, answer: str) -> None:
    """Save a question and answer, trimming old messages."""
    key = _key(session_id)
    messages = (
        ChatMessage(role="user", content=question),
        ChatMessage(role="assistant", content=answer),
    )
    with _get_client().pipeline() as pipe:
        pipe.rpush(key, *(message.model_dump_json() for message in messages))
        pipe.ltrim(key, -MAX_MESSAGES, -1)
        pipe.expire(key, SESSION_TTL_SECONDS)
        pipe.execute()