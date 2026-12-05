from pathlib import Path
import shutil
import subprocess
import sys

DEFAULT_SYSTEMD_USER_DIR = Path.home() / ".config" / "systemd" / "user"
SERVICE_FILENAME = "vaquita.service"


class SystemdServiceError(Exception):
    """Raised when installing, enabling, or removing the systemd user service fails."""


def resolve_exec_start(
    host: str = "127.0.0.1",
    port: int = 8765,
    executable: str | None = None,
    *,
    listen: bool = False,
    speak: bool = False,
) -> str:
    if executable:
        base_cmd = executable.strip()
    else:
        found = shutil.which("vaquita")
        base_cmd = found if found else f"{sys.executable} -m vaquita.interface.cli"
    parts = [base_cmd, "--serve", "--host", host, "--port", str(port)]
    if listen:
        parts.append("--listen")
    if speak:
        parts.append("--speak")
    return " ".join(parts)


def render_user_service(
    host: str = "127.0.0.1",
    port: int = 8765,
    executable: str | None = None,
    *,
    listen: bool = False,
    speak: bool = False,
) -> str:
    exec_start = resolve_exec_start(
        host=host,
        port=port,
        executable=executable,
        listen=listen,
        speak=speak,
    )
    return (
        "[Unit]\n"
        "Description=Vaquita Local Assistant Daemon\n"
        "After=graphical-session.target\n"
        "PartOf=graphical-session.target\n"
        "\n"
        "[Service]\n"
        "EnvironmentFile=-%h/.config/vaquita/.env\n"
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
    listen: bool = False,
    speak: bool = False,
) -> Path:
    target_dir = service_dir if service_dir is not None else DEFAULT_SYSTEMD_USER_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    unit_path = target_dir / SERVICE_FILENAME
    unit_path.write_text(
        render_user_service(
            host=host,
            port=port,
            executable=executable,
            listen=listen,
            speak=speak,
        ),
        encoding="utf-8",
    )

    if enable:
        _run_systemctl(["--user", "daemon-reload"], timeout_seconds=timeout_seconds)
        _run_systemctl(
            ["--user", "enable", "--now", SERVICE_FILENAME],
            timeout_seconds=timeout_seconds,
        )

    return unit_path


def uninstall_user_service(
    service_dir: Path | None = None,
    disable: bool = True,
    timeout_seconds: float = 10.0,
) -> bool:
    target_dir = service_dir if service_dir is not None else DEFAULT_SYSTEMD_USER_DIR
    unit_path = target_dir / SERVICE_FILENAME
    existed = unit_path.is_file()

    if disable:
        try:
            _run_systemctl(
                ["--user", "disable", "--now", SERVICE_FILENAME],
                timeout_seconds=timeout_seconds,
            )
        except SystemdServiceError:
            if existed:
                raise

    if existed:
        unit_path.unlink(missing_ok=True)

    if disable:
        _run_systemctl(["--user", "daemon-reload"], timeout_seconds=timeout_seconds)

    return existed
