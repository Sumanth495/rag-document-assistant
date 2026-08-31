"""Persistence layer: document registry + chat history, backed by SQLite.

This is what makes the assistant a real multi-document research tool rather
than a single-session demo — uploaded documents and past conversations
survive a server restart, and questions can be scoped to a chosen subset of
uploaded papers instead of always searching the entire corpus.

SQLite (not an external DB) is enough here: single-user, low write volume,
zero extra infra to run — the right tool for a portfolio-scale deployment.
"""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

DB_PATH = Path("./data/app.db")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    filename TEXT NOT NULL UNIQUE,
    pages INTEGER NOT NULL,
    chunks INTEGER NOT NULL,
    uploaded_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS chat_messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    sources_json TEXT,
    created_at TEXT NOT NULL
);
"""


@contextmanager
def _connect():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db() -> None:
    with _connect() as conn:
        conn.executescript(_SCHEMA)


# ---------- Documents ----------

def add_document(filename: str, pages: int, chunks: int) -> None:
    with _connect() as conn:
        conn.execute(
            """INSERT INTO documents (filename, pages, chunks, uploaded_at)
               VALUES (?, ?, ?, ?)
               ON CONFLICT(filename) DO UPDATE SET
                 pages=excluded.pages, chunks=excluded.chunks, uploaded_at=excluded.uploaded_at""",
            (filename, pages, chunks, datetime.now(timezone.utc).isoformat()),
        )


def list_documents() -> list[dict]:
    with _connect() as conn:
        rows = conn.execute("SELECT * FROM documents ORDER BY uploaded_at DESC").fetchall()
        return [dict(r) for r in rows]


# ---------- Chat history ----------

def add_chat_message(role: str, content: str, sources: list[dict] | None = None) -> None:
    with _connect() as conn:
        conn.execute(
            "INSERT INTO chat_messages (role, content, sources_json, created_at) VALUES (?, ?, ?, ?)",
            (role, content, json.dumps(sources or []), datetime.now(timezone.utc).isoformat()),
        )


def get_chat_history(limit: int = 200) -> list[dict]:
    with _connect() as conn:
        rows = conn.execute(
            "SELECT * FROM chat_messages ORDER BY id ASC LIMIT ?", (limit,)
        ).fetchall()
        return [
            {
                "role": r["role"],
                "content": r["content"],
                "sources": json.loads(r["sources_json"] or "[]"),
                "created_at": r["created_at"],
            }
            for r in rows
        ]


def clear_chat_history() -> None:
    with _connect() as conn:
        conn.execute("DELETE FROM chat_messages")
