from collections.abc import Callable
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import urllib.error
import urllib.request

from vaquita.core.voice import BaseSpeechSynthesizer, SpeechSynthesisError
from vaquita.interface.server import read_daemon_token


def maybe_speak(text: str, synthesizer: BaseSpeechSynthesizer | None) -> None:
    if synthesizer is None or not text.strip():
        return
    try:
        synthesizer.speak(text)
    except SpeechSynthesisError as exc:
        print(f"[tts] Error: {exc}", file=sys.stderr)


def trigger_hud(action: str = "toggle") -> bool:
    ipc_base = os.getenv("VAQUITA_HUD_IPC_URL", "http://127.0.0.1:8766").rstrip("/")
    headers: dict[str, str] = {}
    auth_token = read_daemon_token()
    if auth_token:
        headers["Authorization"] = f"Bearer {auth_token}"
    try:
        req = urllib.request.Request(
            f"{ipc_base}/{action}",
            data=action.encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=0.8):
            return True
    except (urllib.error.URLError, OSError):
        on_path = shutil.which("vaquita-desktop")
        if on_path:
            subprocess.Popen([on_path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return True

        root = Path(__file__).resolve().parents[3]
        for rel in (
            "desktop/src-tauri/target/release/vaquita-desktop",
            "desktop/src-tauri/target/debug/vaquita-desktop",
        ):
            binary = root / rel
            if binary.exists():
                subprocess.Popen([str(binary)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                return True
        return False


def post_daemon_confirm(
    base_url: str,
    token: str,
    approved: bool,
    auth_token: str | None = None,
) -> None:
    headers = {"Content-Type": "application/json"}
    if auth_token:
        headers["Authorization"] = f"Bearer {auth_token}"
    confirm_req = urllib.request.Request(
        f"{base_url}/api/confirm",
        data=json.dumps({"token": token, "approved": approved}).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(confirm_req, timeout=5.0):
            return
    except (urllib.error.URLError, OSError):
        return


def try_daemon_stream(
    host: str,
    port: int,
    prompt: str,
    *,
    confirm_fn: Callable[[str], bool],
    requested_provider: str | None = None,
    synthesizer: BaseSpeechSynthesizer | None = None,
    auto_approve: bool = False,
    session_id: str | None = None,
) -> int | None:
    base_url = f"http://{host}:{port}"
    try:
        with urllib.request.urlopen(f"{base_url}/api/health", timeout=0.15) as health_resp:
            if health_resp.status != 200:
                return None
            health = json.loads(health_resp.read().decode("utf-8"))
    except (urllib.error.URLError, OSError, ValueError):
        return None

    if not isinstance(health, dict) or health.get("status") != "ok":
        return None

    daemon_provider = health.get("provider")
    if (
        requested_provider is not None
        and isinstance(daemon_provider, str)
        and daemon_provider.lower() != requested_provider.lower()
    ):
        return None

    auth_token = read_daemon_token() if health.get("auth_required") else None
    if health.get("auth_required") and not auth_token:
        return None

    stream_body: dict[str, object] = {"prompt": prompt}
    if session_id:
        stream_body["session_id"] = session_id
    else:
        stream_body["ephemeral"] = True

    req_headers = {"Content-Type": "application/json"}
    if auth_token:
        req_headers["Authorization"] = f"Bearer {auth_token}"

    req = urllib.request.Request(
        f"{base_url}/api/chat/stream",
        data=json.dumps(stream_body).encode("utf-8"),
        headers=req_headers,
        method="POST",
    )
    streamed = False
    connected = False
    current_event = "message"
    try:
        with urllib.request.urlopen(req, timeout=60.0) as resp:
            connected = True
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
                if line.startswith("event:"):
                    current_event = line[6:].strip()
                    continue
                if not line.startswith("data:"):
                    continue
                payload = json.loads(line[5:].strip())
                if current_event == "token":
                    token = str(payload.get("token", ""))
                    if token:
                        streamed = True
                        print(token, end="", flush=True)
                elif current_event == "tool_call":
                    tool_name = str(payload.get("name", "tool"))
                    args_obj = payload.get("arguments")
                    cmd = args_obj.get("command", "") if isinstance(args_obj, dict) else ""
                    detail = cmd if cmd else args_obj
                    print(f"[{tool_name}] {detail}")
                elif current_event == "confirm_required":
                    confirm_token = str(payload.get("token", ""))
                    command = str(payload.get("command", ""))
                    approved = True if auto_approve else confirm_fn(command)
                    if confirm_token:
                        post_daemon_confirm(base_url, confirm_token, approved, auth_token=auth_token)
                elif current_event == "done":
                    final_text = str(payload.get("response", ""))
                    if streamed:
                        print()
                    elif final_text:
                        print(final_text)
                    maybe_speak(final_text, synthesizer)
                    return 0
                elif current_event == "error":
                    if streamed:
                        print()
                    print(f"Error: {payload.get('error', 'Unknown daemon error')}", file=sys.stderr)
                    return 1
    except (urllib.error.URLError, OSError, ValueError) as exc:
        if connected:
            if streamed:
                print()
            print(f"Error: daemon stream interrupted ({exc})", file=sys.stderr)
            return 1
        return None

    if connected:
        if streamed:
            print()
            return 0
        print("Error: daemon stream ended unexpectedly.", file=sys.stderr)
        return 1
    return None
