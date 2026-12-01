"""Local chat history in a SQLite file (Python standard library only).

What is stored per conversation:
- title, dataset file name, worksheet, and a dataset fingerprint (SHA-256 of the file
  content + worksheet), used to make sure a conversation is only continued on the
  exact same data;
- the question and answer texts, plus each answer's tool calls (tool names and
  arguments such as column names and filter values), so tables and charts can be
  recalculated when the matching dataset is loaded again;
- the analysis context used for follow-up questions.

What is NOT stored: uploaded files, table contents, chart data, or API keys.
"""

from __future__ import annotations

import json
import re
import sqlite3
import time
import uuid
from contextlib import closing
from pathlib import Path

MAX_TITLE = 60

_SCHEMA = """
CREATE TABLE IF NOT EXISTS conversations (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    dataset_name TEXT,
    sheet TEXT,
    fingerprint TEXT NOT NULL,
    memory TEXT,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    meta TEXT
);
CREATE INDEX IF NOT EXISTS idx_messages_conversation ON messages(conversation_id, id);
"""

# Only these message fields are saved (no tables, figures, or raw data).
_META_FIELDS = ("error", "unverified", "language", "tool_calls", "caution")


def make_title(question: str) -> str:
    """Short title from the first question: whitespace collapsed, cut at a word boundary."""
    text = re.sub(r"\s+", " ", question or "").strip().rstrip("?؟.!")
    if not text:
        return "New conversation"
    if len(text) <= MAX_TITLE:
        return text
    cut = text[:MAX_TITLE].rsplit(" ", 1)[0]
    return (cut or text[:MAX_TITLE]) + "…"


class ChatStore:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as db, db:
            db.executescript(_SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path, timeout=5)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys = ON")
        return db

    # -- conversations -------------------------------------------------------

    def create(self, title: str, dataset_name: str, sheet: str | None, fingerprint: str) -> str:
        conversation_id = uuid.uuid4().hex
        now = time.time()
        with closing(self._connect()) as db, db:
            db.execute(
                "INSERT INTO conversations (id, title, dataset_name, sheet, fingerprint, memory, "
                "created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (conversation_id, make_title(title), dataset_name, sheet, fingerprint, None, now, now),
            )
        return conversation_id

    def list(self, limit: int = 50) -> list[dict]:
        with closing(self._connect()) as db:
            rows = db.execute(
                "SELECT c.id, c.title, c.dataset_name, c.sheet, c.fingerprint, c.updated_at, "
                "COUNT(m.id) AS messages FROM conversations c "
                "LEFT JOIN messages m ON m.conversation_id = c.id "
                "GROUP BY c.id ORDER BY c.updated_at DESC LIMIT ?", (limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    def get(self, conversation_id: str) -> dict | None:
        with closing(self._connect()) as db:
            row = db.execute("SELECT * FROM conversations WHERE id = ?", (conversation_id,)).fetchone()
            if row is None:
                return None
            messages = db.execute(
                "SELECT role, content, meta FROM messages WHERE conversation_id = ? ORDER BY id",
                (conversation_id,),
            ).fetchall()
        conversation = dict(row)
        conversation["memory"] = json.loads(row["memory"]) if row["memory"] else None
        conversation["messages"] = [
            {"role": m["role"], "content": m["content"], **json.loads(m["meta"] or "{}")}
            for m in messages
        ]
        return conversation

    def rename(self, conversation_id: str, title: str) -> None:
        title = re.sub(r"\s+", " ", title or "").strip()
        if not title:
            raise ValueError("The title cannot be empty.")
        with closing(self._connect()) as db, db:
            db.execute("UPDATE conversations SET title = ? WHERE id = ?",
                       (title[:MAX_TITLE], conversation_id))

    def delete(self, conversation_id: str) -> None:
        with closing(self._connect()) as db, db:
            db.execute("DELETE FROM conversations WHERE id = ?", (conversation_id,))

    # -- messages and memory ---------------------------------------------------

    def add_messages(self, conversation_id: str, messages: list[dict], memory: dict | None) -> None:
        rows = [
            (conversation_id, m["role"], m["content"],
             json.dumps({k: m[k] for k in _META_FIELDS if m.get(k) is not None},
                        ensure_ascii=False, default=str))
            for m in messages
        ]
        with closing(self._connect()) as db, db:
            db.executemany(
                "INSERT INTO messages (conversation_id, role, content, meta) VALUES (?, ?, ?, ?)", rows)
            db.execute("UPDATE conversations SET memory = ?, updated_at = ? WHERE id = ?",
                       (json.dumps(memory, ensure_ascii=False, default=str) if memory else None,
                        time.time(), conversation_id))
