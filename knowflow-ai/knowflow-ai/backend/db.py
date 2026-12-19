"""SQLite storage for documents, conversations, messages and feedback (standard library only)."""
import json
import sqlite3
import uuid
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone

from . import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id TEXT PRIMARY KEY,
    filename TEXT NOT NULL,
    file_hash TEXT NOT NULL UNIQUE,
    file_type TEXT NOT NULL,
    file_size INTEGER NOT NULL,
    uploaded_at TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'processing',
    chunk_count INTEGER NOT NULL DEFAULT 0,
    error TEXT
);
CREATE TABLE IF NOT EXISTS conversations (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    sources TEXT,
    latency_ms INTEGER,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_messages_conv ON messages(conversation_id);
CREATE TABLE IF NOT EXISTS feedback (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    message_id INTEGER NOT NULL REFERENCES messages(id) ON DELETE CASCADE,
    rating INTEGER NOT NULL CHECK (rating IN (-1, 1)),
    created_at TEXT NOT NULL
);
"""


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@contextmanager
def get_conn():
    """Open a connection; commit on success, roll back on error."""
    conn = sqlite3.connect(config.DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db() -> None:
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    with get_conn() as c:
        c.executescript(SCHEMA)


# ---------- documents ----------
def add_document(doc_id, filename, file_hash, file_type, file_size) -> None:
    with get_conn() as c:
        c.execute(
            "INSERT INTO documents (id, filename, file_hash, file_type, file_size, uploaded_at)"
            " VALUES (?, ?, ?, ?, ?, ?)",
            (doc_id, filename, file_hash, file_type, file_size, now()),
        )


def find_by_hash(file_hash):
    with get_conn() as c:
        row = c.execute("SELECT * FROM documents WHERE file_hash = ?", (file_hash,)).fetchone()
    return dict(row) if row else None


def get_document(doc_id):
    with get_conn() as c:
        row = c.execute("SELECT * FROM documents WHERE id = ?", (doc_id,)).fetchone()
    return dict(row) if row else None


def list_documents():
    with get_conn() as c:
        rows = c.execute("SELECT * FROM documents ORDER BY uploaded_at DESC").fetchall()
    return [dict(r) for r in rows]


def update_document(doc_id, **fields) -> None:
    allowed = {"status", "chunk_count", "error"}
    fields = {k: v for k, v in fields.items() if k in allowed}
    if not fields:
        return
    sets = ", ".join(f"{k} = ?" for k in fields)
    with get_conn() as c:
        c.execute(f"UPDATE documents SET {sets} WHERE id = ?", (*fields.values(), doc_id))


def delete_document(doc_id) -> None:
    with get_conn() as c:
        c.execute("DELETE FROM documents WHERE id = ?", (doc_id,))


# ---------- conversations ----------
def create_conversation(title="New chat") -> str:
    conv_id = uuid.uuid4().hex[:12]
    with get_conn() as c:
        c.execute(
            "INSERT INTO conversations (id, title, created_at) VALUES (?, ?, ?)",
            (conv_id, title[:80], now()),
        )
    return conv_id


def list_conversations():
    with get_conn() as c:
        rows = c.execute("SELECT * FROM conversations ORDER BY created_at DESC").fetchall()
    return [dict(r) for r in rows]


def get_conversation(conv_id):
    with get_conn() as c:
        row = c.execute("SELECT * FROM conversations WHERE id = ?", (conv_id,)).fetchone()
    if not row:
        return None
    conv = dict(row)
    conv["messages"] = get_messages(conv_id)
    return conv


def delete_conversation(conv_id) -> None:
    with get_conn() as c:
        c.execute("DELETE FROM conversations WHERE id = ?", (conv_id,))


# ---------- messages and feedback ----------
def add_message(conv_id, role, content, sources=None, latency_ms=None) -> int:
    with get_conn() as c:
        cur = c.execute(
            "INSERT INTO messages (conversation_id, role, content, sources, latency_ms, created_at)"
            " VALUES (?, ?, ?, ?, ?, ?)",
            (conv_id, role, content, json.dumps(sources) if sources is not None else None,
             latency_ms, now()),
        )
        return cur.lastrowid


def get_messages(conv_id):
    with get_conn() as c:
        rows = c.execute(
            "SELECT * FROM messages WHERE conversation_id = ? ORDER BY id", (conv_id,)
        ).fetchall()
    out = []
    for r in rows:
        m = dict(r)
        m["sources"] = json.loads(m["sources"]) if m["sources"] else []
        out.append(m)
    return out


def message_exists(message_id) -> bool:
    with get_conn() as c:
        return c.execute("SELECT 1 FROM messages WHERE id = ?", (message_id,)).fetchone() is not None


def add_feedback(message_id, rating) -> None:
    with get_conn() as c:
        c.execute(
            "INSERT INTO feedback (message_id, rating, created_at) VALUES (?, ?, ?)",
            (message_id, rating, now()),
        )


# ---------- analytics ----------
def stats() -> dict:
    with get_conn() as c:
        one = lambda q: c.execute(q).fetchone()[0]
        docs = one("SELECT COUNT(*) FROM documents")
        chunks = one("SELECT COALESCE(SUM(chunk_count), 0) FROM documents WHERE status = 'ready'")
        convs = one("SELECT COUNT(*) FROM conversations")
        questions = one("SELECT COUNT(*) FROM messages WHERE role = 'user'")
        avg_latency = one("SELECT AVG(latency_ms) FROM messages WHERE role = 'assistant' AND latency_ms IS NOT NULL")
        up = one("SELECT COUNT(*) FROM feedback WHERE rating = 1")
        down = one("SELECT COUNT(*) FROM feedback WHERE rating = -1")
        source_rows = c.execute(
            "SELECT sources FROM messages WHERE role = 'assistant' AND sources IS NOT NULL"
        ).fetchall()
    cited = Counter()
    for row in source_rows:
        for name in {s["filename"] for s in json.loads(row[0])}:
            cited[name] += 1
    return {
        "documents": docs,
        "chunks": chunks,
        "conversations": convs,
        "questions": questions,
        "avg_latency_ms": round(avg_latency) if avg_latency else None,
        "feedback_up": up,
        "feedback_down": down,
        "top_documents": [{"filename": n, "count": k} for n, k in cited.most_common(5)],
    }
