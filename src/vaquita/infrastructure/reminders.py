from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
import re
import sqlite3
import threading
from typing import Protocol, runtime_checkable
import uuid

from vaquita.core.notifications import BaseNotifier
from vaquita.logging_utils import get_logger

_LOGGER = get_logger(__name__)

DEFAULT_REMINDERS_DB_PATH = Path.home() / ".config" / "vaquita" / "reminders.db"
_RELATIVE_TIME_RE = re.compile(r"^\+?(\d+)\s*([smhd])$", re.IGNORECASE)
_CLOCK_TIME_RE = re.compile(r"^([01]?\d|2[0-3]):([0-5]\d)$")


@dataclass(frozen=True)
class Reminder:
    id: str
    message: str
    due_at: str
    status: str
    created_at: str


@runtime_checkable
class BaseReminderStore(Protocol):
    def add(self, message: str, due_at: str) -> Reminder: ...

    def list_reminders(self, status: str | None = "pending") -> list[Reminder]: ...

    def cancel(self, reminder_id: str) -> bool: ...

    def due_pending(self, now: datetime | None = None) -> list[Reminder]: ...

    def mark_done(self, reminder_id: str) -> bool: ...


def parse_due_at(raw_due: str, now: datetime | None = None) -> str:
    """Parse an ISO datetime, HH:MM clock time, or relative offset (+30s, +15m, +2h, +1d) into ISO-8601."""
    cleaned = raw_due.strip()
    if not cleaned:
        raise ValueError("due_at must not be empty.")

    base_now = now or datetime.now()
    rel_match = _RELATIVE_TIME_RE.match(cleaned)
    if rel_match:
        amount = int(rel_match.group(1))
        unit = rel_match.group(2).lower()
        deltas = {
            "s": timedelta(seconds=amount),
            "m": timedelta(minutes=amount),
            "h": timedelta(hours=amount),
            "d": timedelta(days=amount),
        }
        return (base_now + deltas[unit]).replace(microsecond=0).isoformat()

    clock_match = _CLOCK_TIME_RE.match(cleaned)
    if clock_match:
        hour = int(clock_match.group(1))
        minute = int(clock_match.group(2))
        candidate = base_now.replace(hour=hour, minute=minute, second=0, microsecond=0)
        if candidate <= base_now:
            candidate += timedelta(days=1)
        return candidate.isoformat()

    try:
        parsed = datetime.fromisoformat(cleaned)
    except ValueError as exc:
        raise ValueError(
            f"Invalid due_at '{raw_due}'. Use ISO format (YYYY-MM-DDTHH:MM), HH:MM, or +30s/+15m/+2h/+1d."
        ) from exc
    if parsed.tzinfo is not None:
        parsed = parsed.astimezone().replace(tzinfo=None)
    return parsed.replace(microsecond=0).isoformat()


class SQLiteReminderStore(BaseReminderStore):
    """SQLite-backed store for local reminders and timers."""

    def __init__(self, db_path: Path | str | None = None) -> None:
        self.db_path = Path(db_path) if db_path is not None else DEFAULT_REMINDERS_DB_PATH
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
                CREATE TABLE IF NOT EXISTS reminders (
                    id TEXT PRIMARY KEY,
                    message TEXT NOT NULL,
                    due_at TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending',
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_reminders_status_due ON reminders(status, due_at)"
            )
            conn.commit()

    @staticmethod
    def _row_to_reminder(row: sqlite3.Row) -> Reminder:
        return Reminder(
            id=str(row["id"]),
            message=str(row["message"]),
            due_at=str(row["due_at"]),
            status=str(row["status"]),
            created_at=str(row["created_at"]),
        )

    def add(self, message: str, due_at: str) -> Reminder:
        clean_msg = message.strip()
        if not clean_msg:
            raise ValueError("Reminder message must not be empty.")

        resolved_due = parse_due_at(due_at)
        reminder_id = uuid.uuid4().hex[:8]
        created_at = datetime.now().replace(microsecond=0).isoformat()

        with self._get_connection() as conn:
            conn.execute(
                """
                INSERT INTO reminders (id, message, due_at, status, created_at)
                VALUES (?, ?, ?, 'pending', ?)
                """,
                (reminder_id, clean_msg, resolved_due, created_at),
            )
            conn.commit()

        return Reminder(
            id=reminder_id,
            message=clean_msg,
            due_at=resolved_due,
            status="pending",
            created_at=created_at,
        )

    def list_reminders(self, status: str | None = "pending") -> list[Reminder]:
        with self._get_connection() as conn:
            if status is None:
                cursor = conn.execute(
                    "SELECT id, message, due_at, status, created_at FROM reminders ORDER BY due_at ASC"
                )
            else:
                cursor = conn.execute(
                    """
                    SELECT id, message, due_at, status, created_at
                    FROM reminders
                    WHERE status = ?
                    ORDER BY due_at ASC
                    """,
                    (status.strip().lower(),),
                )
            rows = cursor.fetchall()
        return [self._row_to_reminder(row) for row in rows]

    def cancel(self, reminder_id: str) -> bool:
        with self._get_connection() as conn:
            cursor = conn.execute(
                "UPDATE reminders SET status = 'cancelled' WHERE id = ? AND status = 'pending'",
                (reminder_id.strip(),),
            )
            conn.commit()
            return cursor.rowcount > 0

    def due_pending(self, now: datetime | None = None) -> list[Reminder]:
        cutoff = (now or datetime.now()).replace(microsecond=0).isoformat()
        with self._get_connection() as conn:
            cursor = conn.execute(
                """
                SELECT id, message, due_at, status, created_at
                FROM reminders
                WHERE status = 'pending' AND due_at <= ?
                ORDER BY due_at ASC
                """,
                (cutoff,),
            )
            rows = cursor.fetchall()
        return [self._row_to_reminder(row) for row in rows]

    def mark_done(self, reminder_id: str) -> bool:
        with self._get_connection() as conn:
            cursor = conn.execute(
                "UPDATE reminders SET status = 'done' WHERE id = ? AND status = 'pending'",
                (reminder_id.strip(),),
            )
            conn.commit()
            return cursor.rowcount > 0


class ReminderScheduler:
    """Periodic background checker that dispatches due reminders and marks them done."""

    def __init__(
        self,
        store: BaseReminderStore,
        notifier: BaseNotifier,
        poll_interval: float = 15.0,
    ) -> None:
        self._store = store
        self._notifier = notifier
        self._poll_interval = max(0.05, poll_interval)
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def check_once(self, now: datetime | None = None) -> list[Reminder]:
        due = self._store.due_pending(now=now)
        dispatched: list[Reminder] = []
        for reminder in due:
            self._notifier.notify("Vaquita - Recordatorio", reminder.message)
            if self._store.mark_done(reminder.id):
                dispatched.append(reminder)
        return dispatched

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                self.check_once()
            except (sqlite3.Error, OSError, ValueError) as exc:
                _LOGGER.warning("Reminder scheduler error: %s", exc)
            self._stop_event.wait(self._poll_interval)

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run_loop,
            name="vaquita-reminder-scheduler",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self._thread = None
