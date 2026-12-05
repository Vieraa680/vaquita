import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
from typing import Any
import urllib.error
import urllib.parse
import urllib.request

from vaquita.infrastructure.spotify import DEFAULT_SPOTIFY_TOKEN_PATH, SpotifyTokenStore
from vaquita.infrastructure.voice import LocalSpeechSynthesizer
from vaquita.infrastructure.vosk_wake import DEFAULT_MODELS_DIR, DEFAULT_VOSK_MODEL_NAME
from vaquita.interface.server import DEFAULT_DAEMON_TOKEN_PATH, read_daemon_token
from vaquita.version import get_package_version


def _daemon_request(
    host: str,
    port: int,
    path: str,
    *,
    method: str = "GET",
    auth: bool = False,
    timeout: float = 2.0,
) -> tuple[int, dict[str, Any]]:
    url = f"http://{host}:{port}{path}"
    headers: dict[str, str] = {}
    if auth:
        token = read_daemon_token()
        if token:
            headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
            parsed = json.loads(raw) if raw else {}
            return int(resp.status), parsed if isinstance(parsed, dict) else {}
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            parsed = json.loads(raw) if raw else {}
        except ValueError:
            parsed = {"error": raw.strip() or f"HTTP {exc.code}"}
        return int(exc.code), parsed if isinstance(parsed, dict) else {}


def _format_uptime(seconds: float) -> str:
    total = max(0, int(seconds))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours}h {minutes}m {secs}s"
    if minutes > 0:
        return f"{minutes}m {secs}s"
    return f"{secs}s"


def run_status(host: str, port: int) -> int:
    try:
        status, data = _daemon_request(host, port, "/api/health")
    except (urllib.error.URLError, OSError, ValueError) as exc:
        print(f"Vaquita daemon unreachable at http://{host}:{port} ({exc})", file=sys.stderr)
        return 1

    if status != 200 or data.get("status") != "ok":
        print(f"Vaquita daemon unhealthy (HTTP {status}): {data.get('error', data)}", file=sys.stderr)
        return 1

    raw_telemetry = data.get("telemetry")
    telemetry: dict[str, Any] = raw_telemetry if isinstance(raw_telemetry, dict) else {}
    uptime_s = float(data.get("uptime_seconds", 0.0))
    print(f"Daemon:    running (http://{host}:{port})")
    print(f"Version:   {data.get('version', 'unknown')}")
    print(f"Provider:  {data.get('provider', 'unspecified')}")
    print(f"Auth:      {'enabled' if data.get('auth_required') else 'disabled'}")
    print(f"Uptime:    {_format_uptime(uptime_s)}")
    print(
        "Telemetry: "
        f"{telemetry.get('requests', 0)} requests | "
        f"{telemetry.get('total_tokens', 0)} tokens "
        f"(in={telemetry.get('prompt_tokens', 0)}, out={telemetry.get('completion_tokens', 0)})"
    )
    return 0


def run_sessions_list(host: str, port: int) -> int:
    try:
        status, data = _daemon_request(host, port, "/api/sessions", auth=True)
    except (urllib.error.URLError, OSError, ValueError) as exc:
        print(f"Vaquita daemon unreachable at http://{host}:{port} ({exc})", file=sys.stderr)
        return 1

    if status != 200:
        print(f"Error listing sessions (HTTP {status}): {data.get('error', data)}", file=sys.stderr)
        return 1

    sessions = data.get("sessions")
    if not isinstance(sessions, list) or not sessions:
        print("No sessions found.")
        return 0

    for item in sessions:
        if not isinstance(item, dict):
            continue
        sid = item.get("session_id", "")
        count = item.get("message_count", 0)
        updated = item.get("updated_at") or "-"
        print(f"- {sid} ({count} messages, updated: {updated})")
    return 0


def run_session_delete(host: str, port: int, session_id: str) -> int:
    clean_id = session_id.strip()
    if not clean_id:
        print("Error: session ID must not be empty.", file=sys.stderr)
        return 1

    encoded = urllib.parse.quote(clean_id, safe="")
    try:
        status, data = _daemon_request(
            host,
            port,
            f"/api/sessions/{encoded}",
            method="DELETE",
            auth=True,
        )
    except (urllib.error.URLError, OSError, ValueError) as exc:
        print(f"Vaquita daemon unreachable at http://{host}:{port} ({exc})", file=sys.stderr)
        return 1

    if status != 200:
        print(f"Error deleting session '{clean_id}' (HTTP {status}): {data.get('error', data)}", file=sys.stderr)
        return 1

    print(f"Session '{data.get('session_id', clean_id)}' deleted.")
    return 0


def _check_provider_key(provider: str) -> tuple[bool, str]:
    if provider == "llamacpp":
        url = os.getenv("LLAMACPP_BASE_URL", "http://127.0.0.1:8080/v1")
        return True, f"local endpoint ({url})"
    if provider == "groq":
        present = bool(os.getenv("GROQ_API_KEY") or os.getenv("OPENAI_API_KEY"))
        return present, "GROQ_API_KEY set" if present else "GROQ_API_KEY missing"
    if provider == "nvidia":
        present = bool(os.getenv("NVIDIA_API_KEY") or os.getenv("OPENAI_API_KEY"))
        return present, "NVIDIA_API_KEY set" if present else "NVIDIA_API_KEY missing"
    if provider == "openai_compat":
        present = bool(os.getenv("OPENAI_API_KEY"))
        return present, "OPENAI_API_KEY set" if present else "OPENAI_API_KEY missing"
    return False, f"unknown provider '{provider}'"


def _find_any(binaries: tuple[str, ...]) -> str | None:
    for name in binaries:
        if shutil.which(name):
            return name
    return None


def run_doctor(host: str, port: int) -> int:
    provider = (os.getenv("VAQUITA_PROVIDER") or "groq").strip().lower()
    fallback = (os.getenv("VAQUITA_FALLBACK_PROVIDER") or "").strip().lower()
    provider_ok, provider_detail = _check_provider_key(provider)

    print(f"Vaquita Doctor (v{get_package_version()})")
    print(f"[{'OK' if provider_ok else 'WARN'}] Provider: {provider} ({provider_detail})")
    if fallback:
        fb_ok, fb_detail = _check_provider_key(fallback)
        print(f"[{'OK' if fb_ok else 'WARN'}] Fallback: {fallback} ({fb_detail})")

    env_paths = [Path.cwd() / ".env", Path.home() / ".config" / "vaquita" / ".env"]
    found_envs = [str(p) for p in env_paths if p.is_file()]
    print(f"[{'OK' if found_envs else 'INFO'}] Env files: {', '.join(found_envs) if found_envs else 'none found'}")

    token_present = read_daemon_token() is not None
    print(
        f"[{'OK' if token_present else 'INFO'}] Daemon token: "
        f"{'configured' if token_present else f'not yet generated ({DEFAULT_DAEMON_TOKEN_PATH})'}"
    )

    try:
        status, health = _daemon_request(host, port, "/api/health", timeout=0.5)
        if status == 200 and health.get("status") == "ok":
            print(f"[OK] Daemon: running v{health.get('version', '?')} at http://{host}:{port}")
        else:
            print(f"[WARN] Daemon: unexpected response HTTP {status} at http://{host}:{port}")
    except (urllib.error.URLError, OSError, ValueError):
        print(f"[INFO] Daemon: not running at http://{host}:{port}")

    capture_bin = _find_any(("ffmpeg", "arecord"))
    vosk_installed = importlib.util.find_spec("vosk") is not None
    vosk_model = DEFAULT_MODELS_DIR / DEFAULT_VOSK_MODEL_NAME
    tts_ready = LocalSpeechSynthesizer.is_available()
    print(f"[{'OK' if capture_bin else 'INFO'}] Audio capture: {capture_bin or 'missing (ffmpeg or arecord)'}")
    print(
        f"[{'OK' if vosk_installed else 'INFO'}] Offline Vosk: "
        f"{'installed' if vosk_installed else 'not installed'}"
        f"{' (model cached)' if vosk_model.is_dir() else ''}"
    )
    print(f"[{'OK' if tts_ready else 'INFO'}] Offline TTS: {'available' if tts_ready else 'missing (piper or espeak-ng)'}")

    tool_groups: list[tuple[str, tuple[str, ...]]] = [
        ("Ripgrep (search_files)", ("rg",)),
        ("Media playback", ("playerctl",)),
        ("Audio volume", ("wpctl", "pactl")),
        ("Screen brightness", ("brightnessctl",)),
        ("Clipboard", ("wl-copy", "xclip", "xsel")),
        ("Desktop open", ("xdg-open",)),
        ("Notifications", ("notify-send",)),
        ("Android TV bridge", ("adb",)),
        ("Desktop HUD binary", ("vaquita-desktop",)),
    ]
    for label, bins in tool_groups:
        found = _find_any(bins)
        print(f"[{'OK' if found else 'INFO'}] {label}: {found or f'missing ({', '.join(bins)})'}")

    spotify_client = bool(os.getenv("SPOTIFY_CLIENT_ID", "").strip())
    spotify_tokens = SpotifyTokenStore(DEFAULT_SPOTIFY_TOKEN_PATH).load()
    if spotify_client and spotify_tokens is not None:
        print("[OK] Spotify Connect: authorized")
    elif spotify_client:
        print("[INFO] Spotify Connect: SPOTIFY_CLIENT_ID set (run 'vaquita --spotify-login')")
    else:
        print("[INFO] Spotify Connect: not configured (set SPOTIFY_CLIENT_ID)")

    tv_host = os.getenv("VAQUITA_ANDROID_TV_HOST", "").strip()
    if tv_host:
        print(f"[OK] Android TV host: {tv_host}")
    else:
        print("[INFO] Android TV host: not configured (set VAQUITA_ANDROID_TV_HOST)")

    return 0 if provider_ok else 1
