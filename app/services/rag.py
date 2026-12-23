"""Custom retrieval-augmented chat pipeline."""

from dataclasses import dataclass, field

from sqlalchemy.orm import Session

from app.services.booking import handle_booking
from app.services.embeddings import embed_query
from app.services.llm import analyze_message, generate_answer
from app.services.memory import append_turn, get_history
from app.services.vector_store import search


@dataclass(frozen=True)
class ChatResult:
    """Reply to a chat message and the files it drew on."""

    answer: str
    sources: list[str] = field(default_factory=list)


def handle_chat(db: Session, session_id: str, message: str) -> ChatResult:
    """Process one turn of a conversation."""
    history = get_history(session_id)
    analysis = analyze_message(history, message)

    if analysis.intent == "booking":
        result = ChatResult(handle_booking(db, session_id, analysis.booking))
    else:
        chunks = search(embed_query(analysis.standalone_question))
        answer = generate_answer(message, [chunk.text for chunk in chunks], history)
        sources = sorted({chunk.filename for chunk in chunks})
        result = ChatResult(answer, sources)

    append_turn(session_id, message, result.answer)
    return result