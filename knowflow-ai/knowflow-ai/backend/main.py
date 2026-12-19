"""FastAPI app. Run with: uvicorn backend.main:app --reload   (docs at /docs)."""
import hashlib
import json
import logging
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal, Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, field_validator

from . import chat, config, db, ingest, llm, rag

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("knowflow")


@asynccontextmanager
async def lifespan(_: FastAPI):
    config.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    db.init_db()
    yield


app = FastAPI(title="KnowFlow AI", description="Local RAG knowledge assistant", version="1.0.0",
              lifespan=lifespan)


# ---------- schemas ----------
class ChatRequest(BaseModel):
    question: str = Field(max_length=1000)
    conversation_id: Optional[str] = None
    document_ids: Optional[list[str]] = None
    mode: Literal["hybrid", "vector"] = "hybrid"

    @field_validator("question")
    @classmethod
    def not_blank(cls, v: str) -> str:
        v = v.strip()
        if len(v) < 2:
            raise ValueError("Question is too short")
        return v


class FeedbackRequest(BaseModel):
    message_id: int
    rating: Literal[-1, 1]


class ConversationCreate(BaseModel):
    title: str = Field(default="New chat", max_length=80)


# ---------- system ----------
@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/system/status")
def system_status():
    return {"ollama": llm.status(), "embedding_model": config.EMBED_MODEL,
            "indexed_chunks": rag.count(), "database": "ok"}


@app.get("/analytics")
def analytics():
    return db.stats()


# ---------- documents ----------
def _index(doc_id: str, filename: str, path: Path) -> dict:
    try:
        chunks = ingest.build_chunks(path)
        rag.add_chunks(doc_id, filename, chunks, db.now())
        db.update_document(doc_id, status="ready", chunk_count=len(chunks), error=None)
        return {"filename": filename, "document_id": doc_id, "status": "ready", "chunks": len(chunks)}
    except ingest.IngestError as exc:
        error = str(exc)
    except Exception:
        log.exception("Indexing failed for %s", filename)
        error = "Unexpected error while indexing this file. Check the backend logs."
    rag.delete_document(doc_id)
    db.update_document(doc_id, status="failed", chunk_count=0, error=error)
    return {"filename": filename, "document_id": doc_id, "status": "failed", "error": error}


def _stored_file(doc_id: str):
    return next(config.UPLOAD_DIR.glob(f"{doc_id}.*"), None)


def _remove(doc_id: str) -> None:
    rag.delete_document(doc_id)
    path = _stored_file(doc_id)
    if path:
        path.unlink(missing_ok=True)
    db.delete_document(doc_id)


def _process_upload(filename: str, data: bytes) -> dict:
    filename = Path(filename).name  # drop any directory parts for safety
    try:
        ext = ingest.validate(filename, data)
    except ingest.IngestError as exc:
        return {"filename": filename, "status": "rejected", "error": str(exc)}

    file_hash = hashlib.sha256(data).hexdigest()
    existing = db.find_by_hash(file_hash)
    if existing and existing["status"] != "failed":
        return {"filename": filename, "document_id": existing["id"], "status": "duplicate",
                "error": f"Already uploaded as '{existing['filename']}'."}
    if existing:  # a previous attempt failed, so allow a clean retry
        _remove(existing["id"])

    doc_id = uuid.uuid4().hex[:12]
    config.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    path = config.UPLOAD_DIR / f"{doc_id}{ext}"  # stored under a generated name, never the user's
    path.write_bytes(data)
    db.add_document(doc_id, filename, file_hash, ext.lstrip("."), len(data))
    return _index(doc_id, filename, path)


@app.post("/documents/upload")
def upload_documents(files: list[UploadFile] = File(...)):
    limit = config.MAX_UPLOAD_MB * 1024 * 1024 + 1
    return [_process_upload(f.filename or "unnamed", f.file.read(limit)) for f in files]


@app.get("/documents")
def list_documents():
    return db.list_documents()


@app.get("/documents/{document_id}")
def get_document(document_id: str):
    doc = db.get_document(document_id)
    if not doc:
        raise HTTPException(404, "Document not found")
    return doc


@app.delete("/documents/{document_id}", status_code=204)
def delete_document(document_id: str):
    if not db.get_document(document_id):
        raise HTTPException(404, "Document not found")
    _remove(document_id)


@app.post("/documents/{document_id}/reindex")
def reindex_document(document_id: str):
    doc = db.get_document(document_id)
    path = _stored_file(document_id)
    if not doc or not path:
        raise HTTPException(404, "Document not found")
    rag.delete_document(document_id)
    db.update_document(document_id, status="processing", error=None)
    return _index(document_id, doc["filename"], path)


# ---------- chat ----------
def _require_conversation(conversation_id):
    if conversation_id and not db.get_conversation(conversation_id):
        raise HTTPException(404, "Conversation not found")


@app.post("/chat")
def chat_once(req: ChatRequest):
    """Non-streaming chat. Returns the full answer with its sources."""
    _require_conversation(req.conversation_id)
    events = list(chat.run_turn(req.question, req.conversation_id, req.document_ids, req.mode))
    pick = lambda t: [e for e in events if e["type"] == t]
    done, meta = pick("done")[0], pick("meta")[0]
    errors = pick("error")
    return {
        "conversation_id": meta["conversation_id"],
        "answer": "".join(e["text"] for e in pick("token")),
        "sources": pick("sources")[0]["sources"] if pick("sources") else [],
        "message_id": done["message_id"],
        "latency_ms": done["latency_ms"],
        "error": errors[0]["message"] if errors else None,
    }


@app.post("/chat/stream")
def chat_stream(req: ChatRequest):
    """Streaming chat as newline-delimited JSON events (used by the Streamlit UI)."""
    _require_conversation(req.conversation_id)

    def generate():
        for event in chat.run_turn(req.question, req.conversation_id, req.document_ids, req.mode):
            yield json.dumps(event) + "\n"

    return StreamingResponse(generate(), media_type="application/x-ndjson")


# ---------- conversations and feedback ----------
@app.get("/conversations")
def list_conversations():
    return db.list_conversations()


@app.post("/conversations", status_code=201)
def create_conversation(body: ConversationCreate):
    return {"id": db.create_conversation(body.title)}


@app.get("/conversations/{conversation_id}")
def get_conversation(conversation_id: str):
    conv = db.get_conversation(conversation_id)
    if not conv:
        raise HTTPException(404, "Conversation not found")
    return conv


@app.delete("/conversations/{conversation_id}", status_code=204)
def delete_conversation(conversation_id: str):
    if not db.get_conversation(conversation_id):
        raise HTTPException(404, "Conversation not found")
    db.delete_conversation(conversation_id)


@app.post("/feedback", status_code=201)
def submit_feedback(body: FeedbackRequest):
    if not db.message_exists(body.message_id):
        raise HTTPException(404, "Message not found")
    db.add_feedback(body.message_id, body.rating)
    return {"status": "saved"}
