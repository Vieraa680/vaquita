import base64
from collections import OrderedDict
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
import hmac
from http import HTTPStatus
import http.server
import json
import os
from pathlib import Path
import re
import secrets
import tempfile
import threading
import time
from typing import Any
import urllib.parse
import uuid

from vaquita.core.agent import VaquitaAgent
from vaquita.core.notifications import BaseNotifier
from vaquita.core.providers import ProviderError, TokenUsage, ToolCall
from vaquita.core.router import IntentRoute, TeachableIntentRouter
from vaquita.core.voice import (
    BaseAudioRecorder,
    BaseAudioTranscriber,
    VoiceError,
)
from vaquita.factory import create_audio_recorder, create_notifier, create_transcriber
from vaquita.infrastructure.reminders import BaseReminderStore, ReminderScheduler
from vaquita.memory.base import BaseProfileStore
from vaquita.memory.sessions import BaseSessionStore
from vaquita.version import get_package_version as get_package_version

_MAX_JSON_BODY_BYTES = 1 * 1024 * 1024
_MAX_VOICE_BODY_BYTES = 10 * 1024 * 1024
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
    path.parent.mkdir(parents=True, exist_ok=True)
    token = secrets.token_urlsafe(32)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp:
            tmp_path = Path(tmp.name)
            tmp.write(token + "\n")
        os.chmod(tmp_path, 0o600)
        tmp_path.replace(path)
    except Exception:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise
    return token


def _format_intent_data(route: IntentRoute | None) -> dict[str, Any]:
    return {
        "label": route.intent if route else "unknown",
        "confidence": route.confidence if route else 0.0,
        "is_confident": route.is_confident if route else False,
    }


def _extract_turn_telemetry(agent: VaquitaAgent) -> tuple[TokenUsage, float]:
    raw_usage = getattr(agent, "last_turn_usage", None)
    usage = raw_usage if isinstance(raw_usage, TokenUsage) else TokenUsage()
    raw_latency = getattr(agent, "last_turn_latency_ms", 0.0)
    latency_ms = float(raw_latency) if isinstance(raw_latency, (int, float)) else 0.0
    return usage, latency_ms


def _format_usage_dict(usage: TokenUsage) -> dict[str, int]:
    return {
        "prompt_tokens": usage.prompt_tokens,
        "completion_tokens": usage.completion_tokens,
        "total_tokens": usage.total_tokens,
    }


def _parse_allowed_origins(allowed_origins: Sequence[str] | None = None) -> frozenset[str]:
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


def _is_origin_allowed(origin: str, extra_origins: frozenset[str]) -> bool:
    if origin in extra_origins:
        return True
    return bool(_LOCAL_ORIGIN_RE.match(origin))


class ServerError(Exception):
    """Raised when the local server fails to bind or initialize."""


@dataclass
class _PendingConfirmation:
    command: str
    event: threading.Event
    approved: bool = False


class ConfirmationBroker:
    """Thread-safe broker bridging tool confirmation requests with SSE/HTTP clients."""

    def __init__(self, timeout_seconds: float = 30.0) -> None:
        self.timeout_seconds = max(0.1, timeout_seconds)
        self._lock = threading.Lock()
        self._pending: dict[str, _PendingConfirmation] = {}
        self._local = threading.local()

    @contextmanager
    def bind_emitter(
        self,
        emitter: Callable[[str, str, float], None],
    ) -> Iterator[None]:
        previous = getattr(self._local, "emitter", None)
        self._local.emitter = emitter
        try:
            yield
        finally:
            self._local.emitter = previous

    def request_confirmation(self, command: str) -> bool:
        emitter: Callable[[str, str, float], None] | None = getattr(self._local, "emitter", None)
        if emitter is None:
            return False

        token = uuid.uuid4().hex[:12]
        pending = _PendingConfirmation(command=command, event=threading.Event())
        with self._lock:
            self._pending[token] = pending

        try:
            emitter(token, command, self.timeout_seconds)
            pending.event.wait(timeout=self.timeout_seconds)
            return pending.approved
        finally:
            with self._lock:
                self._pending.pop(token, None)

    def resolve(self, token: str, approved: bool) -> bool:
        with self._lock:
            pending = self._pending.get(token)
            if pending is None:
                return False
            pending.approved = approved
            pending.event.set()
            return True


def _normalize_session_id(raw: Any) -> str:
    if raw is None:
        return "default"
    cleaned = str(raw).strip()[:64]
    return cleaned or "default"


def _close_resource(resource: object | None, seen: set[int] | None = None) -> None:
    if resource is None:
        return
    if seen is not None:
        rid = id(resource)
        if rid in seen:
            return
        seen.add(rid)
    close_fn = getattr(resource, "close", None)
    if callable(close_fn):
        close_fn()


def _close_agent_provider(agent: object | None, seen: set[int] | None = None) -> None:
    if agent is None:
        return
    _close_resource(getattr(agent, "provider", None), seen=seen)


class VaquitaHTTPServer(http.server.ThreadingHTTPServer):
    """Custom HTTP server holding references to session agents and stores."""

    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        request_handler_class: type[http.server.BaseHTTPRequestHandler],
        agent_factory: Callable[[], VaquitaAgent],
        profile_store: BaseProfileStore | None = None,
        transcriber: BaseAudioTranscriber | None = None,
        recorder: BaseAudioRecorder | None = None,
        provider_name: str | None = None,
        allowed_origins: Sequence[str] | None = None,
        reminder_store: BaseReminderStore | None = None,
        confirmation_broker: ConfirmationBroker | None = None,
        max_sessions: int = 16,
        auth_token: str | None = None,
        session_store: BaseSessionStore | None = None,
    ) -> None:
        super().__init__(server_address, request_handler_class)
        self.started_version = get_package_version()
        self.started_at = time.monotonic()
        self.agent_factory = agent_factory
        self.session_store = session_store
        self.agent = agent_factory()
        self._hydrate_agent(self.agent, "default")
        self.agent_lock = threading.Lock()
        self._ephemeral_agent: VaquitaAgent | None = None
        self._ephemeral_lock = threading.Lock()
        self._sessions_lock = threading.Lock()
        self._max_sessions = max(1, max_sessions)
        self._sessions: OrderedDict[str, tuple[VaquitaAgent, threading.Lock]] = OrderedDict(
            {"default": (self.agent, self.agent_lock)}
        )
        self._telemetry_lock = threading.Lock()
        self._total_requests = 0
        self._cumulative_usage = TokenUsage()
        self.profile_store = profile_store
        self.transcriber = transcriber or create_transcriber()
        self.recorder = recorder or create_audio_recorder()
        self._recorder_lock = threading.Lock()
        self.provider_name = provider_name
        self.allowed_origins = _parse_allowed_origins(allowed_origins)
        self.reminder_store = reminder_store
        self.confirmation_broker = confirmation_broker or ConfirmationBroker()
        self.auth_token = auth_token.strip() if auth_token and auth_token.strip() else None

    def _hydrate_agent(self, agent: VaquitaAgent, session_id: str) -> None:
        if self.session_store is None or not hasattr(agent, "restore_history"):
            return
        saved = self.session_store.load_messages(session_id)
        if saved:
            agent.restore_history(saved)

    def persist_session(self, session_id: str, agent: VaquitaAgent) -> None:
        if self.session_store is None:
            return
        history = getattr(agent, "history", None)
        if isinstance(history, list):
            self.session_store.save_messages(session_id, history)

    def delete_session(self, session_id: str) -> bool:
        key = _normalize_session_id(session_id)
        removed_mem = False
        with self._sessions_lock:
            if key == "default":
                with self.agent_lock:
                    self.agent.reset()
                removed_mem = True
            elif key in self._sessions:
                agent, lock = self._sessions.pop(key)
                with lock:
                    agent.reset()
                    _close_agent_provider(agent)
                removed_mem = True
        removed_db = self.session_store.delete_session(key) if self.session_store is not None else False
        return removed_mem or removed_db

    def list_sessions_data(self) -> list[dict[str, Any]]:
        sessions: dict[str, dict[str, Any]] = {}
        if self.session_store is not None:
            for item in self.session_store.list_sessions():
                sessions[item.session_id] = {
                    "session_id": item.session_id,
                    "message_count": item.message_count,
                    "updated_at": item.updated_at,
                }
        with self._sessions_lock:
            for key, (agent, _lock) in self._sessions.items():
                if key not in sessions:
                    history = getattr(agent, "history", None)
                    count = (
                        sum(1 for m in history if getattr(m, "role", None) != "system")
                        if isinstance(history, list)
                        else 0
                    )
                    sessions[key] = {
                        "session_id": key,
                        "message_count": count,
                        "updated_at": "",
                    }
        return list(sessions.values())

    def get_session_messages_data(self, session_id: str) -> list[dict[str, Any]]:
        key = _normalize_session_id(session_id)
        with self._sessions_lock:
            entry = self._sessions.get(key)
        if entry is not None:
            agent, lock = entry
            with lock:
                history = getattr(agent, "history", None)
                messages = list(history) if isinstance(history, list) else []
        elif self.session_store is not None:
            messages = self.session_store.load_messages(key)
        else:
            messages = []

        return [
            {"role": m.role, "content": m.content or ""}
            for m in messages
            if m.role in ("user", "model", "assistant")
            and m.content
            and not getattr(m, "tool_calls", None)
        ]

    def record_telemetry(self, usage: TokenUsage) -> None:
        with self._telemetry_lock:
            self._total_requests += 1
            self._cumulative_usage = self._cumulative_usage + usage

    def telemetry_snapshot(self) -> dict[str, int]:
        with self._telemetry_lock:
            return {
                "requests": self._total_requests,
                "prompt_tokens": self._cumulative_usage.prompt_tokens,
                "completion_tokens": self._cumulative_usage.completion_tokens,
                "total_tokens": self._cumulative_usage.total_tokens,
            }

    def get_ephemeral_session(self) -> tuple[VaquitaAgent, threading.Lock]:
        with self._sessions_lock:
            if self._ephemeral_agent is None:
                self._ephemeral_agent = self.agent_factory()
            return self._ephemeral_agent, self._ephemeral_lock

    def get_session(self, session_id: str) -> tuple[VaquitaAgent, threading.Lock]:
        key = _normalize_session_id(session_id)
        with self._sessions_lock:
            if key in self._sessions:
                self._sessions.move_to_end(key)
                return self._sessions[key]

            agent = self.agent_factory()
            self._hydrate_agent(agent, key)
            entry = (agent, threading.Lock())
            self._sessions[key] = entry
            while len(self._sessions) > self._max_sessions:
                evict_key = next((k for k in self._sessions if k != "default"), None)
                if evict_key is None:
                    break
                evicted = self._sessions.pop(evict_key, None)
                if evicted is not None:
                    evicted_agent, evicted_lock = evicted
                    with evicted_lock:
                        _close_agent_provider(evicted_agent)
            return entry

    def close_resources(self) -> None:
        seen: set[int] = set()
        with self._sessions_lock:
            cached = list(self._sessions.values())
            ephemeral = self._ephemeral_agent
        for agent, _lock in cached:
            _close_agent_provider(agent, seen=seen)
        _close_agent_provider(ephemeral, seen=seen)
        _close_resource(self.transcriber, seen=seen)


class VaquitaRequestHandler(http.server.BaseHTTPRequestHandler):
    """REST JSON request handler for local Vaquita daemon IPC."""

    server: VaquitaHTTPServer

    def _allowed_origin(self) -> str | None:
        origin = self.headers.get("Origin")
        if origin is None:
            return None
        if _is_origin_allowed(origin, self.server.allowed_origins):
            return origin
        return None

    def _validate_origin(self) -> bool:
        origin = self.headers.get("Origin")
        if origin is not None and not _is_origin_allowed(origin, self.server.allowed_origins):
            self._send_json(
                {"error": "Origin not allowed."},
                status=HTTPStatus.FORBIDDEN,
                include_cors=False,
            )
            return False
        return True

    def _validate_auth(self) -> bool:
        expected = self.server.auth_token
        if not expected:
            return True
        auth_header = self.headers.get("Authorization", "")
        if auth_header.startswith("Bearer "):
            provided = auth_header[7:].strip()
            if hmac.compare_digest(provided, expected):
                return True
        self._send_json(
            {"error": "Unauthorized: missing or invalid bearer token."},
            status=HTTPStatus.UNAUTHORIZED,
        )
        return False

    def _send_cors_headers(self) -> None:
        origin = self._allowed_origin()
        if origin is not None:
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Vary", "Origin")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")

    def _send_json(
        self,
        data: dict[str, Any],
        status: HTTPStatus = HTTPStatus.OK,
        include_cors: bool = True,
    ) -> None:
        payload = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        if include_cors:
            self._send_cors_headers()
        self.end_headers()
        self.wfile.write(payload)

    def do_OPTIONS(self) -> None:
        if not self._validate_origin():
            return
        self.send_response(HTTPStatus.NO_CONTENT)
        self._send_cors_headers()
        self.end_headers()

    def do_GET(self) -> None:
        if not self._validate_origin():
            return

        parsed = urllib.parse.urlsplit(self.path)

        if parsed.path == "/api/health":
            payload: dict[str, Any] = {
                "status": "ok",
                "version": self.server.started_version,
                "uptime_seconds": round(max(0.0, time.monotonic() - self.server.started_at), 1),
                "auth_required": self.server.auth_token is not None,
                "telemetry": self.server.telemetry_snapshot(),
            }
            if self.server.provider_name is not None:
                payload["provider"] = self.server.provider_name
            self._send_json(payload)
            return

        if not self._validate_auth():
            return

        if parsed.path == "/api/sessions":
            self._send_json({"sessions": self.server.list_sessions_data()})
            return

        if parsed.path.startswith("/api/sessions/"):
            raw_sid = urllib.parse.unquote(parsed.path[len("/api/sessions/"):]).strip()
            if not raw_sid:
                self._send_json({"error": "Session ID must not be empty."}, status=HTTPStatus.BAD_REQUEST)
                return
            self._send_json(
                {
                    "session_id": _normalize_session_id(raw_sid),
                    "messages": self.server.get_session_messages_data(raw_sid),
                }
            )
            return

        if parsed.path == "/api/profile":
            store = self.server.profile_store
            facts = store.all_facts() if store else {}
            context = store.format_context() if store else ""
            self._send_json({"profile_context": context, "facts": facts})
            return

        if parsed.path == "/api/reminders":
            reminder_store = self.server.reminder_store
            if reminder_store is None:
                self._send_json({"reminders": []})
                return
            query = urllib.parse.parse_qs(parsed.query)
            raw_status = query.get("status", ["pending"])[0].strip().lower()
            status_filter: str | None = None if raw_status == "all" else (raw_status or "pending")
            reminders = reminder_store.list_reminders(status=status_filter)
            self._send_json(
                {
                    "reminders": [
                        {
                            "id": r.id,
                            "message": r.message,
                            "due_at": r.due_at,
                            "status": r.status,
                            "created_at": r.created_at,
                        }
                        for r in reminders
                    ]
                }
            )
            return

        self._send_json(
            {"error": f"Endpoint '{parsed.path}' not found."},
            status=HTTPStatus.NOT_FOUND,
        )

    def _read_json_body(self, max_bytes: int, *, allow_empty: bool = False) -> dict[str, Any] | None:
        content_length_header = self.headers.get("Content-Length")
        if not content_length_header:
            if allow_empty:
                return {}
            self._send_json(
                {"error": "Missing Content-Length header."},
                status=HTTPStatus.BAD_REQUEST,
            )
            return None

        try:
            length = int(content_length_header)
        except ValueError:
            self._send_json(
                {"error": "Invalid Content-Length header."},
                status=HTTPStatus.BAD_REQUEST,
            )
            return None

        if length < 0:
            self._send_json(
                {"error": "Invalid Content-Length header."},
                status=HTTPStatus.BAD_REQUEST,
            )
            return None

        if length > max_bytes:
            self._send_json(
                {"error": "Payload exceeds maximum allowed size."},
                status=HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
            )
            return None

        if length == 0 and allow_empty:
            return {}

        try:
            raw_body = self.rfile.read(length).decode("utf-8")
            body = json.loads(raw_body)
        except (UnicodeDecodeError, ValueError, json.JSONDecodeError):
            self._send_json(
                {"error": "Invalid JSON body."},
                status=HTTPStatus.BAD_REQUEST,
            )
            return None

        if not isinstance(body, dict):
            self._send_json(
                {"error": "JSON body must be an object."},
                status=HTTPStatus.BAD_REQUEST,
            )
            return None
        return body

    def do_DELETE(self) -> None:
        if not self._validate_origin():
            return
        if not self._validate_auth():
            return

        parsed = urllib.parse.urlsplit(self.path)
        if parsed.path.startswith("/api/sessions/"):
            raw_sid = urllib.parse.unquote(parsed.path[len("/api/sessions/"):]).strip()
            if not raw_sid:
                self._send_json({"error": "Session ID must not be empty."}, status=HTTPStatus.BAD_REQUEST)
                return
            deleted = self.server.delete_session(raw_sid)
            if not deleted:
                self._send_json({"error": f"Session '{raw_sid}' not found."}, status=HTTPStatus.NOT_FOUND)
                return
            self._send_json({"status": "ok", "session_id": _normalize_session_id(raw_sid)})
            return

        self._send_json(
            {"error": f"Endpoint '{parsed.path}' not found."},
            status=HTTPStatus.NOT_FOUND,
        )

    def do_POST(self) -> None:
        if not self._validate_origin():
            return
        if not self._validate_auth():
            return

        if self.path not in (
            "/api/chat",
            "/api/chat/stream",
            "/api/voice",
            "/api/reset",
            "/api/teach",
            "/api/confirm",
        ):
            self._send_json(
                {"error": f"Endpoint '{self.path}' not found."},
                status=HTTPStatus.NOT_FOUND,
            )
            return

        max_bytes = _MAX_VOICE_BODY_BYTES if self.path == "/api/voice" else _MAX_JSON_BODY_BYTES
        body = self._read_json_body(max_bytes, allow_empty=(self.path == "/api/reset"))
        if body is None:
            return

        if self.path == "/api/reset":
            self._handle_reset(body)
            return

        if self.path == "/api/confirm":
            self._handle_confirm(body)
            return

        if self.path == "/api/teach":
            self._handle_teach(body)
            return

        if self.path == "/api/voice":
            self._handle_voice(body)
            return

        if self.path == "/api/chat/stream":
            self._handle_chat_stream(body)
            return

        self._handle_chat(body)

    def _send_sse_event(self, event: str, data: dict[str, Any]) -> None:
        chunk = f"event: {event}\ndata: {json.dumps(data)}\n\n".encode("utf-8")
        self.wfile.write(chunk)
        self.wfile.flush()

    def _handle_reset(self, body: dict[str, Any]) -> None:
        session_id = _normalize_session_id(body.get("session_id"))
        agent, lock = self.server.get_session(session_id)
        with lock:
            agent.reset()
            if self.server.session_store is not None:
                self.server.session_store.delete_session(session_id)
        self._send_json({"status": "ok", "session_id": session_id})

    def _handle_confirm(self, body: dict[str, Any]) -> None:
        token = str(body.get("token", "")).strip()
        if not token:
            self._send_json(
                {"error": "'token' field is required."},
                status=HTTPStatus.BAD_REQUEST,
            )
            return
        approved = bool(body.get("approved", False))
        if not self.server.confirmation_broker.resolve(token, approved):
            self._send_json(
                {"error": f"Confirmation token '{token}' not found or expired."},
                status=HTTPStatus.NOT_FOUND,
            )
            return
        self._send_json({"status": "ok", "token": token, "approved": approved})

    def _handle_teach(self, body: dict[str, Any]) -> None:
        intent = str(body.get("intent", "")).strip()
        text = str(body.get("text", "")).strip()
        if not intent or not text:
            self._send_json(
                {"error": "'intent' and 'text' fields are required."},
                status=HTTPStatus.BAD_REQUEST,
            )
            return

        router = getattr(self.server.agent, "router", None)
        if not isinstance(router, TeachableIntentRouter):
            self._send_json(
                {"error": "Active router does not support continuous learning."},
                status=HTTPStatus.NOT_IMPLEMENTED,
            )
            return

        router.add_samples([(text, intent)], retrain=True)
        self._send_json({"status": "ok", "intent": intent, "text": text})

    def _handle_chat_stream(self, body: dict[str, Any]) -> None:
        prompt = str(body.get("prompt", "")).strip()
        if not prompt:
            self._send_json(
                {"error": "'prompt' field cannot be empty."},
                status=HTTPStatus.BAD_REQUEST,
            )
            return

        ephemeral = bool(body.get("ephemeral", False))
        session_id = "ephemeral" if ephemeral else _normalize_session_id(body.get("session_id"))
        if ephemeral:
            agent, lock = self.server.get_ephemeral_session()
        else:
            agent, lock = self.server.get_session(session_id)

        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self._send_cors_headers()
        self.end_headers()

        def on_token(token: str) -> None:
            self._send_sse_event("token", {"token": token})

        def on_tool_call(call: ToolCall) -> None:
            self._send_sse_event(
                "tool_call",
                {"name": call.name, "arguments": call.arguments},
            )

        def on_confirm_request(token: str, command: str, timeout_s: float) -> None:
            self._send_sse_event(
                "confirm_required",
                {"token": token, "command": command, "timeout": timeout_s},
            )

        try:
            with lock, self.server.confirmation_broker.bind_emitter(on_confirm_request):
                if ephemeral:
                    agent.reset()
                listener_ctx = (
                    agent.tool_listener(on_tool_call)
                    if hasattr(agent, "tool_listener")
                    else nullcontext()
                )
                with listener_ctx:
                    response_text = agent.run_stream(prompt, on_token=on_token)
                route = agent.last_route
                usage, latency_ms = _extract_turn_telemetry(agent)
                if ephemeral:
                    agent.reset()
                else:
                    self.server.persist_session(session_id, agent)
            self.server.record_telemetry(usage)
            self._send_sse_event(
                "done",
                {
                    "response": response_text,
                    "intent": _format_intent_data(route),
                    "session_id": session_id,
                    "usage": _format_usage_dict(usage),
                    "latency_ms": latency_ms,
                },
            )
        except (BrokenPipeError, ConnectionResetError):
            return
        except Exception as exc:
            try:
                self._send_sse_event("error", {"error": str(exc)})
            except (BrokenPipeError, ConnectionResetError):
                return

    def _handle_chat(self, body: dict[str, Any]) -> None:
        prompt = str(body.get("prompt", "")).strip()
        if not prompt:
            self._send_json(
                {"error": "'prompt' field cannot be empty."},
                status=HTTPStatus.BAD_REQUEST,
            )
            return

        ephemeral = bool(body.get("ephemeral", False))
        session_id = "ephemeral" if ephemeral else _normalize_session_id(body.get("session_id"))
        if ephemeral:
            agent, lock = self.server.get_ephemeral_session()
        else:
            agent, lock = self.server.get_session(session_id)

        try:
            with lock:
                if ephemeral:
                    agent.reset()
                response_text = agent.run(prompt)
                route = agent.last_route
                usage, latency_ms = _extract_turn_telemetry(agent)
                if ephemeral:
                    agent.reset()
                else:
                    self.server.persist_session(session_id, agent)
            self.server.record_telemetry(usage)
            self._send_json(
                {
                    "response": response_text,
                    "intent": _format_intent_data(route),
                    "session_id": session_id,
                    "usage": _format_usage_dict(usage),
                    "latency_ms": latency_ms,
                }
            )
        except ProviderError as exc:
            self._send_json(
                {"error": str(exc)},
                status=HTTPStatus.BAD_GATEWAY,
            )
        except Exception as exc:
            self._send_json(
                {"error": f"Internal agent error: {exc}"},
                status=HTTPStatus.INTERNAL_SERVER_ERROR,
            )

    def _handle_voice(self, body: dict[str, Any]) -> None:
        if self.server.transcriber is None:
            self._send_json(
                {"error": "Voice transcriber is not configured. Set GROQ_API_KEY or install a local Vosk model."},
                status=HTTPStatus.SERVICE_UNAVAILABLE,
            )
            return

        session_id = _normalize_session_id(body.get("session_id"))
        agent, lock = self.server.get_session(session_id)

        try:
            if "audio_base64" in body:
                audio_bytes = base64.b64decode(str(body["audio_base64"]))
            else:
                record_seconds = float(body.get("record_seconds", 4.0))
                with self.server._recorder_lock:
                    audio_bytes = self.server.recorder.record(duration_seconds=record_seconds)

            transcribed_prompt = self.server.transcriber.transcribe(audio_bytes)
            if not transcribed_prompt.strip():
                self._send_json(
                    {
                        "transcribed_prompt": "",
                        "response": "No se detectó comando de voz ni audio inteligible.",
                        "intent": None,
                        "session_id": session_id,
                    }
                )
                return

            with lock:
                response_text = agent.run(transcribed_prompt)
                route = agent.last_route
                usage, latency_ms = _extract_turn_telemetry(agent)
                self.server.persist_session(session_id, agent)
            self.server.record_telemetry(usage)
            self._send_json(
                {
                    "transcribed_prompt": transcribed_prompt,
                    "response": response_text,
                    "intent": _format_intent_data(route),
                    "session_id": session_id,
                    "usage": _format_usage_dict(usage),
                    "latency_ms": latency_ms,
                }
            )
        except VoiceError as exc:
            self._send_json(
                {"error": str(exc)},
                status=HTTPStatus.BAD_REQUEST,
            )
        except ProviderError as exc:
            self._send_json(
                {"error": str(exc)},
                status=HTTPStatus.BAD_GATEWAY,
            )
        except Exception as exc:
            self._send_json(
                {"error": f"Internal voice processing error: {exc}"},
                status=HTTPStatus.INTERNAL_SERVER_ERROR,
            )

    def log_message(self, format: str, *args: Any) -> None:
        # Suppress noisy standard HTTP access log
        pass


class VaquitaServer:
    """Manager for running the local HTTP IPC daemon."""

    def __init__(
        self,
        agent_factory: Callable[[], VaquitaAgent],
        profile_store: BaseProfileStore | None = None,
        host: str = "127.0.0.1",
        port: int = 8765,
        transcriber: BaseAudioTranscriber | None = None,
        recorder: BaseAudioRecorder | None = None,
        provider_name: str | None = None,
        allowed_origins: Sequence[str] | None = None,
        reminder_store: BaseReminderStore | None = None,
        notifier: BaseNotifier | None = None,
        reminder_poll_seconds: float = 15.0,
        confirmation_broker: ConfirmationBroker | None = None,
        max_sessions: int = 16,
        auth_token: str | None = None,
        session_store: BaseSessionStore | None = None,
    ) -> None:
        self.host = host
        self.port = port
        self.agent_factory = agent_factory
        self.profile_store = profile_store
        self.transcriber = transcriber
        self.recorder = recorder
        self.provider_name = provider_name
        self.allowed_origins = allowed_origins
        self.reminder_store = reminder_store
        self.notifier = notifier
        self.reminder_poll_seconds = reminder_poll_seconds
        self.confirmation_broker = confirmation_broker or ConfirmationBroker()
        self.max_sessions = max_sessions
        self.auth_token = auth_token
        self.session_store = session_store
        self._httpd: VaquitaHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self._scheduler: ReminderScheduler | None = None

    def prepare(self) -> None:
        if self._httpd is not None:
            return
        try:
            self._httpd = VaquitaHTTPServer(
                (self.host, self.port),
                VaquitaRequestHandler,
                agent_factory=self.agent_factory,
                profile_store=self.profile_store,
                transcriber=self.transcriber,
                recorder=self.recorder,
                provider_name=self.provider_name,
                allowed_origins=self.allowed_origins,
                reminder_store=self.reminder_store,
                confirmation_broker=self.confirmation_broker,
                max_sessions=self.max_sessions,
                auth_token=self.auth_token,
                session_store=self.session_store,
            )
            self.port = self._httpd.server_address[1]
            if self.reminder_store is not None:
                resolved_notifier = self.notifier or create_notifier()
                self._scheduler = ReminderScheduler(
                    store=self.reminder_store,
                    notifier=resolved_notifier,
                    poll_interval=self.reminder_poll_seconds,
                )
        except OSError as exc:
            if exc.errno == 98 or "address already in use" in str(exc).lower():
                raise ServerError(
                    f"El puerto {self.port} ya está en uso por otra instancia de Vaquita o proceso.\n"
                    f"Detené el proceso existente (ej. 'kill $(lsof -t -i :{self.port})') o especificá otro puerto con '--port'."
                ) from exc
            raise ServerError(f"Error al iniciar servidor HTTP en {self.host}:{self.port}: {exc}") from exc

    def start_background(self) -> None:
        self.prepare()
        if self._httpd is None:
            return
        if self._scheduler is not None:
            self._scheduler.start()
        self._thread = threading.Thread(
            target=self._httpd.serve_forever,
            daemon=True,
        )
        self._thread.start()

    def serve_forever(self) -> None:
        self.prepare()
        if self._httpd is None:
            return
        if self._scheduler is not None:
            self._scheduler.start()
        print(f"Vaquita daemon running on http://{self.host}:{self.port} (Ctrl+C to stop)")
        try:
            self._httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nShutting down Vaquita daemon...")
        finally:
            self.stop()

    def execute_prompt(self, prompt: str, session_id: str = "default") -> str:
        if self._httpd is None:
            raise ServerError("Server is not prepared.")
        key = _normalize_session_id(session_id)
        agent, lock = self._httpd.get_session(key)
        with lock:
            reply = agent.run(prompt)
            usage, _ = _extract_turn_telemetry(agent)
            self._httpd.persist_session(key, agent)
        self._httpd.record_telemetry(usage)
        return reply

    def stop(self) -> None:
        if self._scheduler is not None:
            self._scheduler.stop()
            self._scheduler = None
        if self._httpd is not None:
            if self._thread is not None and self._thread.is_alive():
                self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd.close_resources()
            self._httpd = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
