from typing import Any

from vaquita.core.providers import ToolDefinition
from vaquita.infrastructure.reminders import (
    DEFAULT_REMINDERS_DB_PATH,
    BaseReminderStore,
    Reminder,
    ReminderScheduler,
    SQLiteReminderStore,
    parse_due_at,
)
from vaquita.tools.base import BaseTool

__all__ = [
    "BaseReminderStore",
    "CancelReminderTool",
    "DEFAULT_REMINDERS_DB_PATH",
    "ListRemindersTool",
    "Reminder",
    "ReminderScheduler",
    "SQLiteReminderStore",
    "SetReminderTool",
    "parse_due_at",
]


class SetReminderTool(BaseTool):
    def __init__(self, store: BaseReminderStore) -> None:
        self._store = store

    @property
    def definition(self) -> ToolDefinition:
        return ToolDefinition(
            name="set_reminder",
            description="Create a local reminder, alarm, or timer (agenda) for a due time like '+15m', '+2h', or '2026-11-20T09:00'.",
            parameters={
                "type": "object",
                "properties": {
                    "message": {
                        "type": "string",
                        "description": "What to remind the user about.",
                    },
                    "due_at": {
                        "type": "string",
                        "description": "ISO datetime (YYYY-MM-DDTHH:MM), HH:MM, or relative offset (+30s, +15m, +2h, +1d).",
                    },
                },
                "required": ["message", "due_at"],
            },
        )

    def execute(self, **kwargs: Any) -> str:
        message = str(kwargs.get("message", "")).strip()
        due_at = str(kwargs.get("due_at", "")).strip()
        try:
            reminder = self._store.add(message=message, due_at=due_at)
        except ValueError as exc:
            return f"Error: {exc}"
        return f"Reminder saved [{reminder.id}] for {reminder.due_at}: {reminder.message}"


class ListRemindersTool(BaseTool):
    def __init__(self, store: BaseReminderStore) -> None:
        self._store = store

    @property
    def definition(self) -> ToolDefinition:
        return ToolDefinition(
            name="list_reminders",
            description="List pending or past local reminders and scheduled agenda events.",
            parameters={
                "type": "object",
                "properties": {
                    "status": {
                        "type": "string",
                        "description": "Filter by status: pending, done, cancelled, or all (default: pending).",
                    },
                },
            },
        )

    def execute(self, **kwargs: Any) -> str:
        raw_status = kwargs.get("status", "pending")
        status: str | None = str(raw_status).strip().lower() if raw_status is not None else "pending"
        if status == "all":
            status = None
        reminders = self._store.list_reminders(status=status)
        if not reminders:
            return "No reminders found."
        lines = [
            f"- [{r.id}] ({r.status}) {r.due_at}: {r.message}"
            for r in reminders
        ]
        return "\n".join(lines)


class CancelReminderTool(BaseTool):
    def __init__(self, store: BaseReminderStore) -> None:
        self._store = store

    @property
    def definition(self) -> ToolDefinition:
        return ToolDefinition(
            name="cancel_reminder",
            description="Cancel a pending reminder or alarm by its ID.",
            parameters={
                "type": "object",
                "properties": {
                    "reminder_id": {
                        "type": "string",
                        "description": "The ID of the reminder to cancel.",
                    },
                },
                "required": ["reminder_id"],
            },
        )

    def execute(self, **kwargs: Any) -> str:
        reminder_id = str(kwargs.get("reminder_id", "")).strip()
        if not reminder_id:
            return "Error: reminder_id must not be empty."
        if self._store.cancel(reminder_id):
            return f"Reminder '{reminder_id}' cancelled."
        return f"Reminder '{reminder_id}' not found or not pending."
