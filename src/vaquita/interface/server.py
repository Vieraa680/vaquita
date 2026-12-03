import base64
from collections import OrderedDict
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from http import HTTPStatus
import http.server
import importlib.metadata
import json
import os
import re
import threading
import time
from typing import Any
import urllib.parse
import uuid

from vaquita.core.agent import VaquitaAgent
from vaquita.core.notifications import BaseNotifier
from vaquita.core.providers import ProviderError, ToolCall
from vaquita.core.voice import (
    BaseAudioRecorder,
    BaseAudioTranscriber,
    VoiceError,
)
from vaquita.factory import create_audio_recorder, create_notifier, create_transcriber
from vaquita.memory.base import BaseProfileStore
from vaquita.neural.router import NeuralIntentRouter
from vaquita.tools.reminders import BaseReminderStore, ReminderScheduler

_MAX_JSON_BODY_BYTES = 1 * 1024 * 1024
_MAX_VOICE_BODY_BYTES = 10 * 1024 * 1024
_LOCAL_ORIGIN_RE = re.compile(
    r"^https?://(?:localhost|127\.0\.0\.1|tauri\.localhost)(?::\d+)?$"
)
_DEFAULT_ALLOWED_ORIGINS = frozenset({"tauri://localhost", "https://tauri.localhost"})


def get_package_version() -> str:
    try:
        return importlib.metadata.version("vaquita")
    except importlib.metadata.PackageNotFoundError:
        return "0.5.1"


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
    ) -> None:
        super().__init__(server_address, request_handler_class)
        self.started_version = get_package_version()
        self.started_at = time.monotonic()
        self.agent_factory = agent_factory
        self.agent = agent_factory()
        self.agent_lock = threading.Lock()
        self._ephemeral_agent: VaquitaAgent | None = None
        self._ephemeral_lock = threading.Lock()
        self._sessions_lock = threading.Lock()
        self._max_sessions = max(1, max_sessions)
        self._sessions: OrderedDict[str, tuple[VaquitaAgent, threading.Lock]] = OrderedDict(
            {"default": (self.agent, self.agent_lock)}
        )
        self.profile_store = profile_store
        self.transcriber = transcriber or create_transcriber()
        self.recorder = recorder or create_audio_recorder()
        self.provider_name = provider_name
        self.allowed_origins = _parse_allowed_origins(allowed_origins)
        self.reminder_store = reminder_store
        self.confirmation_broker = confirmation_broker or ConfirmationBroker()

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

            entry = (self.agent_factory(), threading.Lock())
            self._sessions[key] = entry
            while len(self._sessions) > self._max_sessions:
                evict_key = next((k for k in self._sessions if k != "default"), None)
                if evict_key is None:
                    break
                self._sessions.pop(evict_key, None)
            return entry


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

    def _send_cors_headers(self) -> None:
        origin = self._allowed_origin()
        if origin is not None:
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Vary", "Origin")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")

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
            }
            if self.server.provider_name is not None:
                payload["provider"] = self.server.provider_name
            self._send_json(payload)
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

    def do_POST(self) -> None:
        if not self._validate_origin():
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
        if not isinstance(router, NeuralIntentRouter):
            self._send_json(
                {"error": "Active router does not support continuous learning."},
                status=HTTPStatus.NOT_IMPLEMENTED,
            )
            return

        with self.server.agent_lock:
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
                if ephemeral:
                    agent.reset()
            intent_data = {
                "label": route.intent if route else "unknown",
                "confidence": route.confidence if route else 0.0,
                "is_confident": route.is_confident if route else False,
            }
            self._send_sse_event(
                "done",
                {"response": response_text, "intent": intent_data, "session_id": session_id},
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
                if ephemeral:
                    agent.reset()
            intent_data = {
                "label": route.intent if route else "unknown",
                "confidence": route.confidence if route else 0.0,
                "is_confident": route.is_confident if route else False,
            }
            self._send_json(
                {
                    "response": response_text,
                    "intent": intent_data,
                    "session_id": session_id,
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
            intent_data = {
                "label": route.intent if route else "unknown",
                "confidence": route.confidence if route else 0.0,
                "is_confident": route.is_confident if route else False,
            }
            self._send_json(
                {
                    "transcribed_prompt": transcribed_prompt,
                    "response": response_text,
                    "intent": intent_data,
                    "session_id": session_id,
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

    def stop(self) -> None:
        if self._scheduler is not None:
            self._scheduler.stop()
            self._scheduler = None
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
