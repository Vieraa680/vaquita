from pathlib import Path
import shutil
import subprocess
import sys

DEFAULT_SYSTEMD_USER_DIR = Path.home() / ".config" / "systemd" / "user"
SERVICE_FILENAME = "vaquita.service"


class SystemdServiceError(Exception):
    """Raised when installing or enabling the systemd user service fails."""


def resolve_exec_start(
    host: str = "127.0.0.1",
    port: int = 8765,
    executable: str | None = None,
) -> str:
    if executable:
        base_cmd = executable.strip()
    else:
        found = shutil.which("vaquita")
        base_cmd = found if found else f"{sys.executable} -m vaquita.interface.cli"
    return f"{base_cmd} --serve --host {host} --port {port}"


def render_user_service(
    host: str = "127.0.0.1",
    port: int = 8765,
    executable: str | None = None,
) -> str:
    exec_start = resolve_exec_start(host=host, port=port, executable=executable)
    return (
        "[Unit]\n"
        "Description=Vaquita Local Assistant Daemon\n"
        "After=graphical-session.target\n"
        "\n"
        "[Service]\n"
        f"ExecStart={exec_start}\n"
        "Restart=on-failure\n"
        "RestartSec=3\n"
        "\n"
        "[Install]\n"
        "WantedBy=default.target\n"
    )


def _run_systemctl(args: list[str], timeout_seconds: float) -> None:
    binary = shutil.which("systemctl")
    if binary is None:
        raise SystemdServiceError("'systemctl' is not available on this system.")

    try:
        proc = subprocess.run(
            [binary, *args],
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise SystemdServiceError(f"systemctl timed out: {' '.join(args)}") from exc
    except OSError as exc:
        raise SystemdServiceError(f"Failed to run systemctl: {exc}") from exc

    if proc.returncode != 0:
        detail = proc.stderr.strip() or proc.stdout.strip() or f"exit code {proc.returncode}"
        raise SystemdServiceError(f"systemctl {' '.join(args)} failed: {detail}")


def install_user_service(
    host: str = "127.0.0.1",
    port: int = 8765,
    service_dir: Path | None = None,
    executable: str | None = None,
    enable: bool = True,
    timeout_seconds: float = 10.0,
) -> Path:
    target_dir = service_dir if service_dir is not None else DEFAULT_SYSTEMD_USER_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    unit_path = target_dir / SERVICE_FILENAME
    unit_path.write_text(
        render_user_service(host=host, port=port, executable=executable),
        encoding="utf-8",
    )

    if enable:
        _run_systemctl(["--user", "daemon-reload"], timeout_seconds=timeout_seconds)
        _run_systemctl(
            ["--user", "enable", "--now", SERVICE_FILENAME],
            timeout_seconds=timeout_seconds,
        )

    return unit_path
