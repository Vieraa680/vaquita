from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import threading
import time
from typing import Any
from unittest.mock import MagicMock, patch
import urllib.error
import urllib.request

import pytest

from vaquita.core.agent import VaquitaAgent
from vaquita.core.providers import LLMResponse, ToolCall, ToolDefinition
from vaquita.core.router import IntentRoute
from vaquita.interface.server import ConfirmationBroker, VaquitaServer, get_package_version
from vaquita.memory import UserProfileStore
from vaquita.neural.router import NeuralIntentRouter
from vaquita.tools.base import BaseTool


def _request_json(
    url: str,
    method: str = "GET",
    data: dict[str, Any] | None = None,
) -> tuple[int, dict[str, Any]]:
    payload = json.dumps(data).encode("utf-8") if data is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=payload, headers=headers, method=method)

    try:
        with urllib.request.urlopen(req) as response:
            status = response.status
            body = json.loads(response.read().decode("utf-8")) if response.length != 0 else {}
            return status, body
    except urllib.error.HTTPError as exc:
        body = json.loads(exc.read().decode("utf-8")) if exc.length != 0 else {}
        return exc.code, body


def test_server_health_and_options_endpoints() -> None:
    mock_agent = MagicMock(spec=VaquitaAgent)
    server = VaquitaServer(agent_factory=lambda: mock_agent, port=0)
    server.start_background()

    try:
        base_url = f"http://127.0.0.1:{server.port}"

        # GET /api/health
        status, body = _request_json(f"{base_url}/api/health")
        assert status == 200
        assert body["status"] == "ok"
        assert body["version"] == get_package_version()
        assert isinstance(body["uptime_seconds"], (int, float))
        assert body["uptime_seconds"] >= 0.0

        # OPTIONS /api/chat (allowed local origin CORS preflight)
        req = urllib.request.Request(
            f"{base_url}/api/chat",
            headers={"Origin": "http://localhost:1420"},
            method="OPTIONS",
        )
        with urllib.request.urlopen(req) as resp:
            assert resp.status == 204
            assert resp.headers.get("Access-Control-Allow-Origin") == "http://localhost:1420"

        # Untrusted external origin is rejected
        bad_req = urllib.request.Request(
            f"{base_url}/api/health",
            headers={"Origin": "https://evil.example"},
            method="GET",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(bad_req)
        assert exc_info.value.code == 403
    finally:
        server.stop()


def test_server_profile_endpoint() -> None:
    mock_agent = MagicMock(spec=VaquitaAgent)
    profile_store = UserProfileStore(path=None)
    profile_store.set_fact("editor", "nvim", section="preferences")

    server = VaquitaServer(
        agent_factory=lambda: mock_agent,
        profile_store=profile_store,
        port=0,
    )
    server.start_background()

    try:
        base_url = f"http://127.0.0.1:{server.port}"
        status, body = _request_json(f"{base_url}/api/profile")
        assert status == 200
        assert "editor: nvim" in str(body["profile_context"])
        assert body["facts"]["preferences"]["editor"] == "nvim"
    finally:
        server.stop()


def test_server_chat_endpoint_success_and_validations() -> None:
    mock_agent = MagicMock(spec=VaquitaAgent)
    mock_agent.run.return_value = "Espacio disponible: 150GB"
    mock_agent.last_route = IntentRoute(
        intent="terminal",
        confidence=0.97,
        is_confident=True,
    )

    server = VaquitaServer(agent_factory=lambda: mock_agent, port=0)
    server.start_background()

    try:
        base_url = f"http://127.0.0.1:{server.port}"

        # Successful chat
        status, body = _request_json(
            f"{base_url}/api/chat",
            method="POST",
            data={"prompt": "revisa el disco"},
        )
        assert status == 200
        assert body["response"] == "Espacio disponible: 150GB"
        assert body["intent"]["label"] == "terminal"
        assert body["intent"]["confidence"] == 0.97
        assert body["intent"]["is_confident"] is True

        # Validation: empty prompt
        status_empty, body_empty = _request_json(
            f"{base_url}/api/chat",
            method="POST",
            data={"prompt": ""},
        )
        assert status_empty == 400
        assert "empty" in str(body_empty["error"])

        # Not found endpoint
        status_404, _ = _request_json(f"{base_url}/api/unknown")
        assert status_404 == 404
    finally:
        server.stop()


def test_server_prepare_port_conflict() -> None:
    from vaquita.interface.server import ServerError

    mock_agent = MagicMock(spec=VaquitaAgent)
    server = VaquitaServer(agent_factory=lambda: mock_agent, port=8765)

    with patch("vaquita.interface.server.VaquitaHTTPServer", side_effect=OSError(98, "Address already in use")):
        with pytest.raises(ServerError, match="ya está en uso"):
            server.prepare()


def test_server_chat_stream_endpoint() -> None:
    mock_agent = MagicMock(spec=VaquitaAgent)

    def fake_run_stream(prompt: str, on_token: Any = None) -> str:
        if on_token is not None:
            on_token("Hola ")
            on_token("albers")
        return "Hola albers"

    mock_agent.run_stream.side_effect = fake_run_stream
    mock_agent.last_route = IntentRoute(intent="chat", confidence=0.9, is_confident=True)

    server = VaquitaServer(agent_factory=lambda: mock_agent, port=0)
    server.start_background()

    try:
        url = f"http://127.0.0.1:{server.port}/api/chat/stream"
        req = urllib.request.Request(
            url,
            data=json.dumps({"prompt": "hola"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req) as resp:
            assert resp.status == 200
            body = resp.read().decode("utf-8")
            assert "event: token" in body
            assert '"token": "Hola "' in body
            assert "event: done" in body
            assert '"response": "Hola albers"' in body
    finally:
        server.stop()


def test_server_health_includes_provider_name() -> None:
    mock_agent = MagicMock(spec=VaquitaAgent)
    server = VaquitaServer(
        agent_factory=lambda: mock_agent,
        port=0,
        provider_name="llamacpp",
    )
    server.start_background()
    try:
        status, body = _request_json(f"http://127.0.0.1:{server.port}/api/health")
        assert status == 200
        assert body["status"] == "ok"
        assert body["provider"] == "llamacpp"
    finally:
        server.stop()


def test_server_rejects_oversized_payload() -> None:
    mock_agent = MagicMock(spec=VaquitaAgent)
    server = VaquitaServer(agent_factory=lambda: mock_agent, port=0)
    server.start_background()
    try:
        oversized = {"prompt": "a" * (1024 * 1024 + 64)}
        status, body = _request_json(
            f"http://127.0.0.1:{server.port}/api/chat",
            method="POST",
            data=oversized,
        )
        assert status == 413
        assert "maximum allowed size" in str(body["error"])
    finally:
        server.stop()


def test_server_reset_and_teach_endpoints() -> None:
    mock_router = MagicMock(spec=NeuralIntentRouter)
    mock_agent = MagicMock(spec=VaquitaAgent)
    mock_agent.router = mock_router

    server = VaquitaServer(agent_factory=lambda: mock_agent, port=0)
    server.start_background()
    try:
        base_url = f"http://127.0.0.1:{server.port}"
        req = urllib.request.Request(f"{base_url}/api/reset", data=b"", method="POST")
        with urllib.request.urlopen(req) as resp:
            assert resp.status == 200
            assert json.loads(resp.read().decode("utf-8"))["status"] == "ok"
        mock_agent.reset.assert_called_once()

        status, body = _request_json(
            f"{base_url}/api/teach",
            method="POST",
            data={"intent": "sys_ram", "text": "como anda la ram"},
        )
        assert status == 200
        assert body["intent"] == "sys_ram"
        mock_router.add_samples.assert_called_once_with(
            [("como anda la ram", "sys_ram")],
            retrain=True,
        )

        mock_agent.router = None
        status_no_router, _ = _request_json(
            f"{base_url}/api/teach",
            method="POST",
            data={"intent": "sys_ram", "text": "otra frase"},
        )
        assert status_no_router == 501
    finally:
        server.stop()


def test_server_chat_stream_emits_tool_call_events() -> None:
    class EchoTool(BaseTool):
        @property
        def definition(self) -> ToolDefinition:
            return ToolDefinition(
                name="echo_tool",
                description="Echo test tool",
                parameters={"type": "object"},
            )

        def execute(self, **kwargs: Any) -> str:
            return "echoed"

    mock_provider = MagicMock()
    mock_provider.generate.side_effect = [
        LLMResponse(text=None, tool_calls=[ToolCall(name="echo_tool", arguments={"msg": "hi"})]),
        LLMResponse(text="Listo"),
    ]
    agent = VaquitaAgent(provider=mock_provider, tools=[EchoTool()])

    server = VaquitaServer(agent_factory=lambda: agent, port=0)
    server.start_background()
    try:
        url = f"http://127.0.0.1:{server.port}/api/chat/stream"
        req = urllib.request.Request(
            url,
            data=json.dumps({"prompt": "run echo"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req) as resp:
            body = resp.read().decode("utf-8")
        assert "event: tool_call" in body
        assert '"name": "echo_tool"' in body
        assert "event: done" in body
        assert '"response": "Listo"' in body
    finally:
        server.stop()


def test_server_serializes_concurrent_agent_calls() -> None:
    active = 0
    max_concurrent = 0
    counter_lock = threading.Lock()

    def fake_run(prompt: str) -> str:
        nonlocal active, max_concurrent
        with counter_lock:
            active += 1
            max_concurrent = max(max_concurrent, active)
        time.sleep(0.03)
        with counter_lock:
            active -= 1
        return f"ok:{prompt}"

    mock_agent = MagicMock(spec=VaquitaAgent)
    mock_agent.run.side_effect = fake_run
    mock_agent.last_route = None

    server = VaquitaServer(agent_factory=lambda: mock_agent, port=0)
    server.start_background()
    try:
        url = f"http://127.0.0.1:{server.port}/api/chat"
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = [
                pool.submit(_request_json, url, "POST", {"prompt": f"q{i}"})
                for i in range(4)
            ]
            results = [f.result() for f in futures]
        assert all(status == 200 for status, _ in results)
        assert max_concurrent == 1
    finally:
        server.stop()


def test_server_reminders_endpoint_and_background_scheduler(tmp_path: Path) -> None:
    from vaquita.tools.reminders import SQLiteReminderStore

    store = SQLiteReminderStore(db_path=tmp_path / "reminders.db")
    due = store.add("Revisar PR", "2020-01-01T00:00:00")
    future = store.add("Futuro", "2099-01-01T00:00:00")

    notified_event = threading.Event()
    notified_messages: list[str] = []

    class FakeNotifier:
        def notify(self, title: str, message: str) -> bool:
            notified_messages.append(f"{title}: {message}")
            notified_event.set()
            return True

    mock_agent = MagicMock(spec=VaquitaAgent)
    server = VaquitaServer(
        agent_factory=lambda: mock_agent,
        port=0,
        reminder_store=store,
        notifier=FakeNotifier(),
        reminder_poll_seconds=0.05,
    )
    server.start_background()
    try:
        assert notified_event.wait(timeout=2.0)
        assert notified_messages == ["Vaquita - Recordatorio: Revisar PR"]

        base_url = f"http://127.0.0.1:{server.port}"
        status, body = _request_json(f"{base_url}/api/reminders")
        assert status == 200
        assert [r["id"] for r in body["reminders"]] == [future.id]

        status_all, body_all = _request_json(f"{base_url}/api/reminders?status=all")
        assert status_all == 200
        statuses = {r["id"]: r["status"] for r in body_all["reminders"]}
        assert statuses == {due.id: "done", future.id: "pending"}
    finally:
        server.stop()


def test_server_isolates_sessions_and_resets_independently() -> None:
    def make_agent() -> VaquitaAgent:
        provider = MagicMock()
        provider.generate.side_effect = lambda msgs, tools=None: LLMResponse(
            text=f"turns={sum(1 for m in msgs if m.role == 'user')}"
        )
        return VaquitaAgent(provider=provider)

    server = VaquitaServer(agent_factory=make_agent, port=0)
    server.start_background()
    try:
        base_url = f"http://127.0.0.1:{server.port}"
        _, r1 = _request_json(f"{base_url}/api/chat", method="POST", data={"prompt": "a", "session_id": "hud"})
        _, r2 = _request_json(f"{base_url}/api/chat", method="POST", data={"prompt": "b", "session_id": "hud"})
        _, r3 = _request_json(f"{base_url}/api/chat", method="POST", data={"prompt": "c", "session_id": "cli"})

        assert r1["response"] == "turns=1"
        assert r2["response"] == "turns=2"
        assert r3["response"] == "turns=1"

        status_reset, _ = _request_json(
            f"{base_url}/api/reset",
            method="POST",
            data={"session_id": "hud"},
        )
        assert status_reset == 200

        _, r4 = _request_json(f"{base_url}/api/chat", method="POST", data={"prompt": "d", "session_id": "hud"})
        _, r5 = _request_json(f"{base_url}/api/chat", method="POST", data={"prompt": "e", "session_id": "cli"})
        assert r4["response"] == "turns=1"
        assert r5["response"] == "turns=2"
    finally:
        server.stop()


def test_server_sse_interactive_confirmation_approve_and_reject() -> None:
    broker = ConfirmationBroker(timeout_seconds=5.0)

    class GuardedTool(BaseTool):
        @property
        def definition(self) -> ToolDefinition:
            return ToolDefinition(
                name="guarded",
                description="Mutating test tool",
                parameters={"type": "object"},
            )

        def execute(self, **kwargs: Any) -> str:
            cmd = str(kwargs.get("command", ""))
            if not broker.request_confirmation(cmd):
                return f"Cancelled: {cmd}"
            return f"Executed: {cmd}"

    def make_agent() -> VaquitaAgent:
        provider = MagicMock()
        provider.generate.side_effect = [
            LLMResponse(tool_calls=[ToolCall(name="guarded", arguments={"command": "rm /tmp/a"})]),
            LLMResponse(text="Done approved"),
            LLMResponse(tool_calls=[ToolCall(name="guarded", arguments={"command": "rm /tmp/b"})]),
            LLMResponse(text="Done cancelled"),
        ]
        return VaquitaAgent(provider=provider, tools=[GuardedTool()])

    server = VaquitaServer(
        agent_factory=make_agent,
        port=0,
        confirmation_broker=broker,
    )
    server.start_background()
    try:
        base_url = f"http://127.0.0.1:{server.port}"

        def run_stream_and_decide(prompt: str, approve: bool) -> tuple[list[str], str]:
            req = urllib.request.Request(
                f"{base_url}/api/chat/stream",
                data=json.dumps({"prompt": prompt, "session_id": "hud"}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            seen_events: list[str] = []
            final_text = ""
            current_event = "message"
            with urllib.request.urlopen(req, timeout=5.0) as resp:
                for raw_line in resp:
                    line = raw_line.decode("utf-8").rstrip("\r\n")
                    if line.startswith("event:"):
                        current_event = line[6:].strip()
                        seen_events.append(current_event)
                    elif line.startswith("data:"):
                        payload = json.loads(line[5:].strip())
                        if current_event == "confirm_required":
                            status, _ = _request_json(
                                f"{base_url}/api/confirm",
                                method="POST",
                                data={"token": payload["token"], "approved": approve},
                            )
                            assert status == 200
                        elif current_event == "done":
                            final_text = str(payload["response"])
            return seen_events, final_text

        events_ok, text_ok = run_stream_and_decide("borra a", approve=True)
        assert "confirm_required" in events_ok
        assert text_ok == "Done approved"

        events_no, text_no = run_stream_and_decide("borra b", approve=False)
        assert "confirm_required" in events_no
        assert text_no == "Done cancelled"

        status_missing, _ = _request_json(
            f"{base_url}/api/confirm",
            method="POST",
            data={"token": "expired_token", "approved": True},
        )
        assert status_missing == 404
    finally:
        server.stop()


def test_server_ephemeral_chat_does_not_accumulate_history() -> None:
    def make_agent() -> VaquitaAgent:
        provider = MagicMock()
        provider.generate.side_effect = lambda msgs, tools=None: LLMResponse(
            text=f"turns={sum(1 for m in msgs if m.role == 'user')}"
        )
        return VaquitaAgent(provider=provider)

    server = VaquitaServer(agent_factory=make_agent, port=0)
    server.start_background()
    try:
        base_url = f"http://127.0.0.1:{server.port}"
        _, r1 = _request_json(
            f"{base_url}/api/chat",
            method="POST",
            data={"prompt": "first", "ephemeral": True},
        )
        _, r2 = _request_json(
            f"{base_url}/api/chat",
            method="POST",
            data={"prompt": "second", "ephemeral": True},
        )
        assert r1["response"] == "turns=1"
        assert r2["response"] == "turns=1"
    finally:
        server.stop()


def test_server_health_caches_started_version() -> None:
    mock_agent = MagicMock(spec=VaquitaAgent)
    with patch("vaquita.interface.server.get_package_version", return_value="0.5.1-boot"):
        server = VaquitaServer(agent_factory=lambda: mock_agent, port=0)
        server.start_background()
    try:
        with patch("vaquita.interface.server.get_package_version", return_value="9.9.9-disk"):
            status, body = _request_json(f"http://127.0.0.1:{server.port}/api/health")
        assert status == 200
        assert body["version"] == "0.5.1-boot"
    finally:
        server.stop()
