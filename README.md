# PalmMind RAG API

FastAPI backend with document ingestion and custom conversational RAG (Gemini, Qdrant, Redis, SQLite).

## Setup

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # add your Gemini API key
docker compose up -d   # or: podman-compose up -d
uvicorn app.main:app --reload
```

API docs: http://127.0.0.1:8000/docs

## Endpoints

- `POST /documents`: upload a `.pdf` or `.txt` file with `strategy` set to `fixed` or `sentence`.
- `POST /chat`: send `session_id` and `message` to ask questions or book an interview.