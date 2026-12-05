import base64
from contextlib import nullcontext
import hmac
from http import HTTPStatus
import http.server
import json
import time
from typing import TYPE_CHECKING, Any
import urllib.parse

from vaquita.core.providers import ProviderError, ToolCall
from vaquita.core.router import TeachableIntentRouter
from vaquita.core.voice import VoiceError
from vaquita.interface.server.auth import is_origin_allowed
from vaquita.interface.server.telemetry import (
    extract_turn_telemetry,
    format_intent_data,
    format_usage_dict,
    normalize_session_id,
)
from vaquita.logging_utils import get_logger

if TYPE_CHECKING:
    from vaquita.interface.server import VaquitaHTTPServer

_LOGGER = get_logger(__name__)
_MAX_JSON_BODY_BYTES = 1 * 1024 * 1024
_MAX_VOICE_BODY_BYTES = 10 * 1024 * 1024

_POST_ENDPOINTS = frozenset(
    {
        "/api/chat",
        "/api/chat/stream",
        "/api/voice",
        "/api/voice/stream",
        "/api/reset",
        "/api/teach",
        "/api/confirm",
    }
)


class VaquitaRequestHandler(http.server.BaseHTTPRequestHandler):
    """REST JSON and SSE request handler for local Vaquita daemon IPC."""

    server: "VaquitaHTTPServer"

    def _allowed_origin(self) -> str | None:
        origin = self.headers.get("Origin")
        if origin is None:
            return None
        if is_origin_allowed(origin, self.server.allowed_origins):
            return origin
        return None

    def _validate_origin(self) -> bool:
        origin = self.headers.get("Origin")
        if origin is not None and not is_origin_allowed(origin, self.server.allowed_origins):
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

    def _begin_sse(self) -> None:
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self._send_cors_headers()
        self.end_headers()

    def _send_sse_event(self, event: str, data: dict[str, Any]) -> None:
        chunk = f"event: {event}\ndata: {json.dumps(data)}\n\n".encode("utf-8")
        self.wfile.write(chunk)
        self.wfile.flush()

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
            raw_sid = urllib.parse.unquote(parsed.path[len("/api/sessions/") :]).strip()
            if not raw_sid:
                self._send_json({"error": "Session ID must not be empty."}, status=HTTPStatus.BAD_REQUEST)
                return
            self._send_json(
                {
                    "session_id": normalize_session_id(raw_sid),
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
            raw_sid = urllib.parse.unquote(parsed.path[len("/api/sessions/") :]).strip()
            if not raw_sid:
                self._send_json({"error": "Session ID must not be empty."}, status=HTTPStatus.BAD_REQUEST)
                return
            deleted = self.server.delete_session(raw_sid)
            if not deleted:
                self._send_json({"error": f"Session '{raw_sid}' not found."}, status=HTTPStatus.NOT_FOUND)
                return
            self._send_json({"status": "ok", "session_id": normalize_session_id(raw_sid)})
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

        if self.path not in _POST_ENDPOINTS:
            self._send_json(
                {"error": f"Endpoint '{self.path}' not found."},
                status=HTTPStatus.NOT_FOUND,
            )
            return

        is_voice = self.path in ("/api/voice", "/api/voice/stream")
        max_bytes = _MAX_VOICE_BODY_BYTES if is_voice else _MAX_JSON_BODY_BYTES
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

        if self.path == "/api/voice/stream":
            self._handle_voice_stream(body)
            return

        if self.path == "/api/chat/stream":
            self._handle_chat_stream(body)
            return

        self._handle_chat(body)

    def _capture_and_transcribe(self, body: dict[str, Any]) -> str:
        transcriber = self.server.transcriber
        assert transcriber is not None
        if "audio_base64" in body:
            audio_bytes = base64.b64decode(str(body["audio_base64"]))
        else:
            record_seconds = float(body.get("record_seconds", 4.0))
            with self.server._recorder_lock:
                audio_bytes = self.server.recorder.record(duration_seconds=record_seconds)
        return transcriber.transcribe(audio_bytes).strip()

    def _stream_agent_turn(
        self,
        prompt: str,
        session_id: str,
        *,
        ephemeral: bool = False,
        extra_done: dict[str, Any] | None = None,
    ) -> None:
        if ephemeral:
            agent, lock = self.server.get_ephemeral_session()
        else:
            agent, lock = self.server.get_session(session_id)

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
            usage, latency_ms = extract_turn_telemetry(agent)
            if ephemeral:
                agent.reset()
            else:
                self.server.persist_session(session_id, agent)

        self.server.record_telemetry(usage)
        done_payload: dict[str, Any] = {
            "response": response_text,
            "intent": format_intent_data(route),
            "session_id": session_id,
            "usage": format_usage_dict(usage),
            "latency_ms": latency_ms,
        }
        if extra_done:
            done_payload.update(extra_done)
        self._send_sse_event("done", done_payload)

    def _handle_reset(self, body: dict[str, Any]) -> None:
        session_id = normalize_session_id(body.get("session_id"))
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
        session_id = "ephemeral" if ephemeral else normalize_session_id(body.get("session_id"))
        self._begin_sse()
        try:
            self._stream_agent_turn(prompt, session_id, ephemeral=ephemeral)
        except (BrokenPipeError, ConnectionResetError):
            return
        except Exception as exc:
            try:
                self._send_sse_event("error", {"error": str(exc)})
            except (BrokenPipeError, ConnectionResetError):
                return

    def _handle_voice_stream(self, body: dict[str, Any]) -> None:
        if self.server.transcriber is None:
            self._send_json(
                {"error": "Voice transcriber is not configured. Set GROQ_API_KEY or install a local Vosk model."},
                status=HTTPStatus.SERVICE_UNAVAILABLE,
            )
            return

        session_id = normalize_session_id(body.get("session_id"))
        self._begin_sse()
        try:
            transcribed_prompt = self._capture_and_transcribe(body)
            self._send_sse_event(
                "transcribed",
                {"transcribed_prompt": transcribed_prompt, "session_id": session_id},
            )
            if not transcribed_prompt:
                self._send_sse_event(
                    "done",
                    {
                        "transcribed_prompt": "",
                        "response": "No se detectó comando de voz ni audio inteligible.",
                        "intent": None,
                        "session_id": session_id,
                    },
                )
                return

            self._stream_agent_turn(
                transcribed_prompt,
                session_id,
                ephemeral=False,
                extra_done={"transcribed_prompt": transcribed_prompt},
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
        session_id = "ephemeral" if ephemeral else normalize_session_id(body.get("session_id"))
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
                usage, latency_ms = extract_turn_telemetry(agent)
                if ephemeral:
                    agent.reset()
                else:
                    self.server.persist_session(session_id, agent)
            self.server.record_telemetry(usage)
            self._send_json(
                {
                    "response": response_text,
                    "intent": format_intent_data(route),
                    "session_id": session_id,
                    "usage": format_usage_dict(usage),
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

        session_id = normalize_session_id(body.get("session_id"))
        agent, lock = self.server.get_session(session_id)

        try:
            transcribed_prompt = self._capture_and_transcribe(body)
            if not transcribed_prompt:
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
                usage, latency_ms = extract_turn_telemetry(agent)
                self.server.persist_session(session_id, agent)
            self.server.record_telemetry(usage)
            self._send_json(
                {
                    "transcribed_prompt": transcribed_prompt,
                    "response": response_text,
                    "intent": format_intent_data(route),
                    "session_id": session_id,
                    "usage": format_usage_dict(usage),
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
        _LOGGER.debug("%s - %s", self.address_string(), format % args)
