import shutil
import subprocess
import sys

from vaquita.core.notifications import BaseNotifier


class LinuxDesktopNotifier(BaseNotifier):
    """Desktop notifier backed by notify-send with stderr fallback."""

    def __init__(self, app_name: str = "Vaquita", timeout_seconds: float = 5.0) -> None:
        self.app_name = app_name
        self.timeout_seconds = timeout_seconds

    def notify(self, title: str, message: str) -> bool:
        binary = shutil.which("notify-send")
        if binary is not None:
            try:
                proc = subprocess.run(
                    [binary, "-a", self.app_name, title, message],
                    capture_output=True,
                    text=True,
                    timeout=self.timeout_seconds,
                    check=False,
                )
                if proc.returncode == 0:
                    return True
            except (OSError, subprocess.TimeoutExpired):
                pass

        print(f"[reminder] {title}: {message}", file=sys.stderr)
        return False
