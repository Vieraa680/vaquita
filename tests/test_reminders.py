from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from vaquita.infrastructure.notifications import LinuxDesktopNotifier
from vaquita.tools.reminders import (
    CancelReminderTool,
    ListRemindersTool,
    ReminderScheduler,
    SQLiteReminderStore,
    SetReminderTool,
    parse_due_at,
)


def test_parse_due_at_handles_relative_clock_and_iso() -> None:
    base = datetime(2026, 11, 17, 10, 0, 0)
    assert parse_due_at("+30s", now=base) == (base + timedelta(seconds=30)).isoformat()
    assert parse_due_at("+15m", now=base) == (base + timedelta(minutes=15)).isoformat()
    assert parse_due_at("2h", now=base) == (base + timedelta(hours=2)).isoformat()
    assert parse_due_at("+2d", now=base) == (base + timedelta(days=2)).isoformat()
    assert parse_due_at("18:30", now=base) == "2026-11-17T18:30:00"
    assert parse_due_at("09:00", now=base) == "2026-11-18T09:00:00"
    assert parse_due_at("2026-11-18T09:30") == "2026-11-18T09:30:00"


def test_sqlite_reminder_store_crud_and_due(tmp_path: Path) -> None:
    store = SQLiteReminderStore(db_path=tmp_path / "reminders.db")

    r1 = store.add("Tomar agua", "2026-11-17T10:00:00")
    r2 = store.add("Reunion", "2026-11-17T18:00:00")

    pending = store.list_reminders(status="pending")
    assert [r.id for r in pending] == [r1.id, r2.id]

    due = store.due_pending(now=datetime(2026, 11, 17, 12, 0, 0))
    assert [r.id for r in due] == [r1.id]

    assert store.mark_done(r1.id) is True
    assert store.cancel(r2.id) is True
    assert store.cancel(r2.id) is False
    assert store.list_reminders(status="pending") == []
    assert len(store.list_reminders(status=None)) == 2


def test_reminder_tools_flow(tmp_path: Path) -> None:
    store = SQLiteReminderStore(db_path=tmp_path / "reminders.db")
    set_tool = SetReminderTool(store)
    list_tool = ListRemindersTool(store)
    cancel_tool = CancelReminderTool(store)

    bad = set_tool.execute(message="Test", due_at="manana")
    assert bad.startswith("Error:")

    ok = set_tool.execute(message="Revisar logs", due_at="2026-11-18T08:00")
    assert "Reminder saved" in ok
    listed = list_tool.execute()
    assert "Revisar logs" in listed

    reminder_id = store.list_reminders()[0].id
    assert f"Reminder '{reminder_id}' cancelled." == cancel_tool.execute(reminder_id=reminder_id)
    assert list_tool.execute() == "No reminders found."


def test_reminder_scheduler_dispatches_due_and_marks_done(tmp_path: Path) -> None:
    store = SQLiteReminderStore(db_path=tmp_path / "reminders.db")
    due_item = store.add("Sacar backup", "2026-11-17T09:00:00")
    future_item = store.add("Deploy", "2026-11-17T18:00:00")

    notifier = MagicMock()
    notifier.notify.return_value = True
    scheduler = ReminderScheduler(store=store, notifier=notifier)

    dispatched = scheduler.check_once(now=datetime(2026, 11, 17, 10, 0, 0))
    assert [r.id for r in dispatched] == [due_item.id]
    notifier.notify.assert_called_once_with("Vaquita - Recordatorio", "Sacar backup")

    assert [r.id for r in store.list_reminders(status="pending")] == [future_item.id]
    assert [r.id for r in store.list_reminders(status="done")] == [due_item.id]
    assert scheduler.check_once(now=datetime(2026, 11, 17, 10, 1, 0)) == []


def test_linux_desktop_notifier_uses_notify_send_and_falls_back(capsys: pytest.CaptureFixture[str]) -> None:
    notifier = LinuxDesktopNotifier()

    with (
        patch("vaquita.infrastructure.notifications.shutil.which", return_value="/usr/bin/notify-send"),
        patch("vaquita.infrastructure.notifications.subprocess.run") as mock_run,
    ):
        mock_run.return_value = MagicMock(returncode=0)
        assert notifier.notify("Titulo", "Mensaje") is True
        mock_run.assert_called_once()

    with patch("vaquita.infrastructure.notifications.shutil.which", return_value=None):
        assert notifier.notify("Titulo", "Fallback") is False
        assert "[reminder] Titulo: Fallback" in capsys.readouterr().err
