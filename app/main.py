from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from fastapi import FastAPI
from app.api import documents
from app.api import chat
from app.database import init_db
from app.services.vector_store import ensure_collection

@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    """Prepare storage before serving requests."""
    init_db()
    ensure_collection()
    yield

app = FastAPI(title="PalmMind RAG API", version="1.0.0", lifespan=lifespan)
app.include_router(documents.router)
app.include_router(chat.router)