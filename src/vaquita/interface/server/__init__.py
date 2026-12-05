from collections import OrderedDict
from collections.abc import Callable, Sequence
import http.server
import threading
import time
from typing import Any

from vaquita.core.agent import VaquitaAgent
from vaquita.core.notifications import BaseNotifier
from vaquita.core.providers import TokenUsage
from vaquita.core.voice import BaseAudioRecorder, BaseAudioTranscriber
from vaquita.factory import create_audio_recorder, create_notifier, create_transcriber
from vaquita.infrastructure.reminders import BaseReminderStore, ReminderScheduler
from vaquita.interface.server.auth import (
    DEFAULT_DAEMON_TOKEN_PATH as DEFAULT_DAEMON_TOKEN_PATH,
    ensure_daemon_token as ensure_daemon_token,
    parse_allowed_origins,
    read_daemon_token as read_daemon_token,
)
from vaquita.interface.server.confirmations import (
    ConfirmationBroker as ConfirmationBroker,
)
from vaquita.interface.server.handlers import (
    VaquitaRequestHandler as VaquitaRequestHandler,
)
from vaquita.interface.server.telemetry import (
    close_agent_provider,
    close_resource,
    extract_turn_telemetry,
    normalize_session_id,
)
from vaquita.memory.base import BaseProfileStore
from vaquita.memory.sessions import BaseSessionStore
from vaquita.version import get_package_version as get_package_version


class ServerError(Exception):
    """Raised when the local server fails to bind or initialize."""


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
        self.allowed_origins = parse_allowed_origins(allowed_origins)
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
        key = normalize_session_id(session_id)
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
                    close_agent_provider(agent)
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
        key = normalize_session_id(session_id)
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
        key = normalize_session_id(session_id)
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
                        close_agent_provider(evicted_agent)
            return entry

    def close_resources(self) -> None:
        seen: set[int] = set()
        with self._sessions_lock:
            cached = list(self._sessions.values())
            ephemeral = self._ephemeral_agent
        for agent, _lock in cached:
            close_agent_provider(agent, seen=seen)
        close_agent_provider(ephemeral, seen=seen)
        close_resource(self.transcriber, seen=seen)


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
        poll_interval: float = 0.2,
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
        self.poll_interval = max(0.02, poll_interval)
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
            kwargs={"poll_interval": self.poll_interval},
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
            self._httpd.serve_forever(poll_interval=self.poll_interval)
        except KeyboardInterrupt:
            print("\nShutting down Vaquita daemon...")
        finally:
            self.stop()

    def execute_prompt(self, prompt: str, session_id: str = "default") -> str:
        if self._httpd is None:
            raise ServerError("Server is not prepared.")
        key = normalize_session_id(session_id)
        agent, lock = self._httpd.get_session(key)
        with lock:
            reply = agent.run(prompt)
            usage, _ = extract_turn_telemetry(agent)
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


__all__ = [
    "ConfirmationBroker",
    "DEFAULT_DAEMON_TOKEN_PATH",
    "ServerError",
    "VaquitaHTTPServer",
    "VaquitaRequestHandler",
    "VaquitaServer",
    "ensure_daemon_token",
    "get_package_version",
    "read_daemon_token",
]
