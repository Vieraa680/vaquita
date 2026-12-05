import base64
import json
from pathlib import Path
import sqlite3
import stat
from subprocess import CompletedProcess
import threading
from typing import Any
from unittest.mock import MagicMock, patch
import urllib.request

import pytest

from vaquita.core.agent import VaquitaAgent
from vaquita.core.providers import (
    LLMResponse,
    StreamingLLMProvider,
    TokenUsage,
    ToolCall,
    ToolDefinition,
)
from vaquita.core.router import IntentRoute
from vaquita.core.tool_selector import DefaultToolSelector
from vaquita.core.voice import BaseAudioRecorder, BaseAudioTranscriber
from vaquita.infrastructure.fast_path import LocalFastPath
from vaquita.infrastructure.fs import atomic_write_text
from vaquita.infrastructure.reminders import SQLiteReminderStore
from vaquita.infrastructure.systemd import (
    install_user_service,
    render_user_service,
    uninstall_user_service,
)
from vaquita.interface.cli import main as cli_main
from vaquita.interface.server import ConfirmationBroker, VaquitaServer
from vaquita.memory import EpisodicMemoryStore, SQLiteSessionStore
from vaquita.tools.base import BaseTool


def test_atomic_write_text_modes_and_cleanup(tmp_path: Path) -> None:
    secret_file = tmp_path / "secret.txt"
    atomic_write_text(secret_file, "token\n", mode=0o600)
    assert secret_file.read_text(encoding="utf-8") == "token\n"
    assert stat.S_IMODE(secret_file.stat().st_mode) == 0o600

    script_file = tmp_path / "run.sh"
    script_file.write_text("#!/bin/sh\necho 1\n", encoding="utf-8")
    script_file.chmod(0o755)
    atomic_write_text(script_file, "#!/bin/sh\necho 2\n", preserve_mode=True)
    assert stat.S_IMODE(script_file.stat().st_mode) == 0o755
    assert list(tmp_path.glob("*.tmp")) == []


def test_sqlite_stores_enable_wal_mode(tmp_path: Path) -> None:
    stores_paths = [
        (EpisodicMemoryStore(db_path=tmp_path / "memory.db"), tmp_path / "memory.db"),
        (SQLiteSessionStore(db_path=tmp_path / "sessions.db"), tmp_path / "sessions.db"),
        (SQLiteReminderStore(db_path=tmp_path / "reminders.db"), tmp_path / "reminders.db"),
    ]
    for _store, db_path in stores_paths:
        with sqlite3.connect(db_path) as conn:
            mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
            assert str(mode).lower() == "wal"


def test_fast_path_skips_explanatory_queries_for_all_sys_intents() -> None:
    fp = LocalFastPath()
    assert fp.try_handle(
        "explicame como funciona la memoria ram",
        IntentRoute(intent="sys_ram", confidence=0.92, is_confident=True),
    ) is None
    assert fp.try_handle(
        "para que sirve el uptime en linux",
        IntentRoute(intent="sys_uptime", confidence=0.90, is_confident=True),
    ) is None
    assert fp.try_handle(
        "como libero espacio en disco",
        IntentRoute(intent="sys_disk", confidence=0.88, is_confident=True),
    ) is None
    assert fp.try_handle(
        "que es la temperatura del cpu",
        IntentRoute(intent="sys_temp", confidence=0.88, is_confident=True),
    ) is None


def test_tool_selector_prunes_generic_description_words_on_charla() -> None:
    selector = DefaultToolSelector()
    tools = [
        ToolDefinition(
            name="bash",
            description="Execute a bash command on the Linux host system and retrieve its output.",
            parameters={"type": "object"},
        ),
        ToolDefinition(
            name="read_file",
            description="Read a text file from disk.",
            parameters={"type": "object"},
        ),
    ]
    charla_route = IntentRoute(intent="charla", confidence=0.90, is_confident=True)
    assert selector.select("explicame que es linux y como funciona el sistema local", charla_route, tools) is None
    assert selector.select("lee el archivo README", charla_route, tools) is not None


def test_voice_stream_sse_supports_transcribed_tokens_and_interactive_confirm() -> None:
    broker = ConfirmationBroker(timeout_seconds=5.0)

    class MutatingTool(BaseTool):
        @property
        def definition(self) -> ToolDefinition:
            return ToolDefinition(name="demo_mut", description="Mutate", parameters={"type": "object"})

        def execute(self, **kwargs: Any) -> str:
            ok = broker.request_confirmation("demo_mut run")
            return "approved" if ok else "denied"

    class StreamingConfirmProvider(StreamingLLMProvider):
        def __init__(self) -> None:
            self.calls = 0

        def generate(self, messages: list[Any], tools: list[ToolDefinition] | None = None) -> LLMResponse:
            return self.generate_stream(messages, tools=tools, on_token=None)

        def generate_stream(
            self,
            messages: list[Any],
            tools: list[ToolDefinition] | None = None,
            on_token: Any = None,
        ) -> LLMResponse:
            self.calls += 1
            if self.calls == 1:
                return LLMResponse(
                    tool_calls=[ToolCall(name="demo_mut", arguments={}, call_id="c1")],
                    usage=TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
                )
            if on_token is not None:
                on_token("Hecho ")
                on_token("por voz.")
            return LLMResponse(
                text="Hecho por voz.",
                usage=TokenUsage(prompt_tokens=12, completion_tokens=6, total_tokens=18),
            )

    class DummyRecorder(BaseAudioRecorder):
        def record(self, duration_seconds: float = 4.0) -> bytes:
            return b"wav"

    class StaticTranscriber(BaseAudioTranscriber):
        def transcribe(self, audio_bytes: bytes, mime_type: str = "audio/wav") -> str:
            return "ejecuta demo"

    server = VaquitaServer(
        agent_factory=lambda: VaquitaAgent(provider=StreamingConfirmProvider(), tools=[MutatingTool()]),
        host="127.0.0.1",
        port=0,
        recorder=DummyRecorder(),
        transcriber=StaticTranscriber(),
        confirmation_broker=broker,
        auth_token="voice_tok",
        poll_interval=0.05,
    )
    server.start_background()
    try:
        base_url = f"http://127.0.0.1:{server.port}"
        payload = json.dumps(
            {"audio_base64": base64.b64encode(b"fake").decode("ascii"), "session_id": "hud"}
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{base_url}/api/voice/stream",
            data=payload,
            headers={"Content-Type": "application/json", "Authorization": "Bearer voice_tok"},
            method="POST",
        )

        events: list[tuple[str, dict[str, Any]]] = []
        current_event = "message"
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8").strip()
                if line.startswith("event:"):
                    current_event = line[6:].strip()
                elif line.startswith("data:"):
                    data = json.loads(line[5:].strip())
                    events.append((current_event, data))
                    if current_event == "confirm_required":
                        confirm_token = data["token"]

                        def approve(tok: str = confirm_token) -> None:
                            creq = urllib.request.Request(
                                f"{base_url}/api/confirm",
                                data=json.dumps({"token": tok, "approved": True}).encode("utf-8"),
                                headers={"Content-Type": "application/json", "Authorization": "Bearer voice_tok"},
                                method="POST",
                            )
                            with urllib.request.urlopen(creq, timeout=3.0):
                                pass

                        threading.Thread(target=approve, daemon=True).start()

        event_names = [name for name, _ in events]
        assert "transcribed" in event_names
        assert "tool_call" in event_names
        assert "confirm_required" in event_names
        assert "token" in event_names
        assert event_names[-1] == "done"

        done_data = events[-1][1]
        assert done_data["transcribed_prompt"] == "ejecuta demo"
        assert done_data["response"] == "Hecho por voz."
        assert done_data["usage"]["total_tokens"] == 33
    finally:
        server.stop()


def test_cli_status_sessions_delete_and_doctor(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    session_store = SQLiteSessionStore(db_path=tmp_path / "sessions.db")

    def make_agent() -> VaquitaAgent:
        provider = MagicMock()
        provider.generate.return_value = LLMResponse(
            text="pong",
            usage=TokenUsage(prompt_tokens=4, completion_tokens=2, total_tokens=6),
        )
        return VaquitaAgent(provider=provider, tools=[])

    server = VaquitaServer(
        agent_factory=make_agent,
        host="127.0.0.1",
        port=0,
        provider_name="llamacpp",
        auth_token="ops_tok",
        session_store=session_store,
        poll_interval=0.05,
    )
    server.start_background()
    try:
        server.execute_prompt("ping", session_id="work")

        with patch.dict("os.environ", {"VAQUITA_DAEMON_TOKEN": "ops_tok", "VAQUITA_PROVIDER": "llamacpp"}):
            assert cli_main(["--status", "--host", "127.0.0.1", "--port", str(server.port)]) == 0
            status_out = capsys.readouterr().out
            assert "running" in status_out
            assert "llamacpp" in status_out
            assert "1 requests" in status_out

            assert cli_main(["--sessions", "--host", "127.0.0.1", "--port", str(server.port)]) == 0
            sessions_out = capsys.readouterr().out
            assert "work" in sessions_out

            assert (
                cli_main(["--delete-session", "work", "--host", "127.0.0.1", "--port", str(server.port)])
                == 0
            )
            del_out = capsys.readouterr().out
            assert "deleted" in del_out

            assert cli_main(["--doctor", "--host", "127.0.0.1", "--port", str(server.port)]) == 0
            doc_out = capsys.readouterr().out
            assert "Vaquita Doctor" in doc_out
            assert "llamacpp" in doc_out
            assert "running" in doc_out
    finally:
        server.stop()


def test_systemd_env_file_listen_speak_and_uninstall(tmp_path: Path) -> None:
    unit = render_user_service(
        host="127.0.0.1",
        port=8765,
        executable="/usr/local/bin/vaquita",
        listen=True,
        speak=True,
    )
    assert "EnvironmentFile=-%h/.config/vaquita/.env" in unit
    assert "PartOf=graphical-session.target" in unit
    assert "ExecStart=/usr/local/bin/vaquita --serve --host 127.0.0.1 --port 8765 --listen --speak" in unit

    with (
        patch("vaquita.infrastructure.systemd.shutil.which", return_value="/usr/bin/systemctl"),
        patch(
            "vaquita.infrastructure.systemd.subprocess.run",
            return_value=CompletedProcess([], 0, stdout="", stderr=""),
        ) as mock_run,
    ):
        installed = install_user_service(
            service_dir=tmp_path,
            executable="/usr/local/bin/vaquita",
            enable=True,
            listen=True,
        )
        assert installed.is_file()
        assert uninstall_user_service(service_dir=tmp_path, disable=True) is True
        assert not installed.exists()
        assert mock_run.call_args_list[-2].args[0] == [
            "/usr/bin/systemctl",
            "--user",
            "disable",
            "--now",
            "vaquita.service",
        ]
        assert mock_run.call_args_list[-1].args[0] == ["/usr/bin/systemctl", "--user", "daemon-reload"]
