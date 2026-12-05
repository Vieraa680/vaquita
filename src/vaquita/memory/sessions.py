from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
from typing import Any, Protocol, runtime_checkable

from vaquita.core.providers import Message, ToolCall

DEFAULT_SESSIONS_DB_PATH = Path.home() / ".config" / "vaquita" / "sessions.db"


@dataclass(frozen=True)
class SessionSummary:
    session_id: str
    message_count: int
    updated_at: str


@runtime_checkable
class BaseSessionStore(Protocol):
    def load_messages(self, session_id: str) -> list[Message]: ...

    def save_messages(self, session_id: str, messages: Sequence[Message]) -> None: ...

    def list_sessions(self) -> list[SessionSummary]: ...

    def delete_session(self, session_id: str) -> bool: ...


def _serialize_messages(messages: Sequence[Message]) -> str:
    serialized: list[dict[str, Any]] = []
    for msg in messages:
        if msg.role == "system":
            continue
        serialized.append(
            {
                "role": msg.role,
                "content": msg.content,
                "name": msg.name,
                "tool_call_id": msg.tool_call_id,
                "tool_calls": [
                    {
                        "name": tc.name,
                        "arguments": tc.arguments,
                        "call_id": tc.call_id,
                    }
                    for tc in msg.tool_calls
                ],
            }
        )
    return json.dumps(serialized)


def _deserialize_messages(raw_json: str) -> list[Message]:
    try:
        items = json.loads(raw_json)
    except ValueError:
        return []
    if not isinstance(items, list):
        return []

    messages: list[Message] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        role = str(item.get("role", "")).strip()
        if not role or role == "system":
            continue
        raw_calls = item.get("tool_calls") or []
        tool_calls: list[ToolCall] = []
        if isinstance(raw_calls, list):
            for tc in raw_calls:
                if isinstance(tc, dict) and tc.get("name"):
                    args = tc.get("arguments")
                    tool_calls.append(
                        ToolCall(
                            name=str(tc["name"]),
                            arguments=args if isinstance(args, dict) else {},
                            call_id=str(tc["call_id"]) if tc.get("call_id") is not None else None,
                        )
                    )
        content = item.get("content")
        name = item.get("name")
        tool_call_id = item.get("tool_call_id")
        messages.append(
            Message(
                role=role,
                content=str(content) if content is not None else None,
                tool_calls=tool_calls,
                tool_call_id=str(tool_call_id) if tool_call_id is not None else None,
                name=str(name) if name is not None else None,
            )
        )
    return messages


class SQLiteSessionStore(BaseSessionStore):
    """SQLite-backed persistent conversation history store keyed by session_id."""

    def __init__(self, db_path: Path | str | None = None) -> None:
        self.db_path = Path(db_path) if db_path is not None else DEFAULT_SESSIONS_DB_PATH
        self._init_db()

    def _get_connection(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.db_path, timeout=5.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        return conn

    def _init_db(self) -> None:
        with self._get_connection() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    messages_json TEXT NOT NULL,
                    message_count INTEGER NOT NULL DEFAULT 0,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def load_messages(self, session_id: str) -> list[Message]:
        with self._get_connection() as conn:
            row = conn.execute(
                "SELECT messages_json FROM sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
        if row is None:
            return []
        return _deserialize_messages(str(row["messages_json"]))

    def save_messages(self, session_id: str, messages: Sequence[Message]) -> None:
        non_system = [m for m in messages if m.role != "system"]
        payload = _serialize_messages(non_system)
        now = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
        with self._get_connection() as conn:
            conn.execute(
                """
                INSERT INTO sessions (session_id, messages_json, message_count, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(session_id) DO UPDATE SET
                    messages_json = excluded.messages_json,
                    message_count = excluded.message_count,
                    updated_at = excluded.updated_at
                """,
                (session_id, payload, len(non_system), now),
            )
            conn.commit()

    def list_sessions(self) -> list[SessionSummary]:
        with self._get_connection() as conn:
            rows = conn.execute(
                """
                SELECT session_id, message_count, updated_at
                FROM sessions
                ORDER BY updated_at DESC
                """
            ).fetchall()
        return [
            SessionSummary(
                session_id=str(row["session_id"]),
                message_count=int(row["message_count"]),
                updated_at=str(row["updated_at"]),
            )
            for row in rows
        ]

    def delete_session(self, session_id: str) -> bool:
        with self._get_connection() as conn:
            cursor = conn.execute(
                "DELETE FROM sessions WHERE session_id = ?",
                (session_id,),
            )
            conn.commit()
            return cursor.rowcount > 0
