from collections.abc import Sequence
import os
from pathlib import Path
import re
import secrets

from vaquita.infrastructure.fs import atomic_write_text

_LOCAL_ORIGIN_RE = re.compile(
    r"^https?://(?:localhost|127\.0\.0\.1|tauri\.localhost)(?::\d+)?$"
)
_DEFAULT_ALLOWED_ORIGINS = frozenset({"tauri://localhost", "https://tauri.localhost"})
DEFAULT_DAEMON_TOKEN_PATH = Path.home() / ".config" / "vaquita" / "daemon.token"


def read_daemon_token(token_path: Path | None = None) -> str | None:
    env_token = os.getenv("VAQUITA_DAEMON_TOKEN", "").strip()
    if env_token:
        return env_token
    path = token_path if token_path is not None else DEFAULT_DAEMON_TOKEN_PATH
    try:
        if path.is_file():
            token = path.read_text(encoding="utf-8").strip()
            if token:
                return token
    except OSError:
        return None
    return None


def ensure_daemon_token(token_path: Path | None = None) -> str:
    existing = read_daemon_token(token_path=token_path)
    if existing:
        return existing

    path = token_path if token_path is not None else DEFAULT_DAEMON_TOKEN_PATH
    token = secrets.token_urlsafe(32)
    atomic_write_text(path, token + "\n", mode=0o600)
    return token


def parse_allowed_origins(allowed_origins: Sequence[str] | None = None) -> frozenset[str]:
    origins = set(_DEFAULT_ALLOWED_ORIGINS)
    env_origins = os.getenv("VAQUITA_ALLOWED_ORIGINS", "")
    for item in env_origins.split(","):
        cleaned = item.strip()
        if cleaned:
            origins.add(cleaned)
    if allowed_origins:
        for item in allowed_origins:
            cleaned = item.strip()
            if cleaned:
                origins.add(cleaned)
    return frozenset(origins)


def is_origin_allowed(origin: str, extra_origins: frozenset[str]) -> bool:
    if origin in extra_origins:
        return True
    return bool(_LOCAL_ORIGIN_RE.match(origin))
