from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import io
import json
import os
from pathlib import Path
import stat
import subprocess
from typing import Any
from unittest.mock import MagicMock, patch
import urllib.error
import urllib.request
import zipfile

import pytest

from vaquita.core.agent import VaquitaAgent
from vaquita.core.providers import (
    LLMResponse,
    Message,
    ProviderError,
    TokenUsage,
    ToolCall,
    ToolDefinition,
)
from vaquita.core.router import IntentRoute
from vaquita.core.voice import WakeWordModelError
from vaquita.infrastructure.fast_path import _read_cpu_temp
from vaquita.infrastructure.openai_compat import OpenAICompatibleProvider
from vaquita.infrastructure.reminders import parse_due_at
from vaquita.infrastructure.voice import LocalAudioRecorder
from vaquita.infrastructure.vosk_wake import ensure_vosk_model
from vaquita.interface.cli import main as cli_main
from vaquita.interface.daemon_client import try_daemon_stream
from vaquita.interface.server import VaquitaServer, ensure_daemon_token
from vaquita.memory import SQLiteSessionStore, UserProfileStore
from vaquita.neural.router import NeuralIntentRouter
from vaquita.tools.base import BaseTool
from vaquita.tools.bash import BashTool, is_destructive_command, is_mutating_command
from vaquita.tools.files import EditFileTool, SearchFilesTool, WriteFileTool


def _http_json(
    url: str,
    method: str = "GET",
    data: dict[str, Any] | None = None,
    token: str | None = None,
) -> tuple[int, dict[str, Any]]:
    payload = json.dumps(data).encode("utf-8") if data is not None else None
    headers: dict[str, str] = {}
    if data is not None:
        headers["Content-Type"] = "application/json"
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, data=payload, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req) as resp:
            raw = resp.read().decode("utf-8")
            return resp.status, json.loads(raw) if raw else {}
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8")
        return exc.code, json.loads(raw) if raw else {}


def test_user_profile_store_concurrent_writes_and_external_reload(tmp_path: Path) -> None:
    profile_path = tmp_path / "profile.json"
    store = UserProfileStore(path=profile_path)

    def writer(idx: int) -> None:
        store.set_fact(f"key_{idx}", f"val_{idx}", section="facts")
        assert store.format_context() != ""

    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(writer, i) for i in range(24)]
        for f in futures:
            f.result()

    for i in range(24):
        assert store.get_fact(f"key_{i}") == f"val_{i}"

    # Simulate external process modifying profile.json
    external_data = json.loads(profile_path.read_text(encoding="utf-8"))
    external_data["preferences"]["shell"] = "fish"
    profile_path.write_text(json.dumps(external_data), encoding="utf-8")
    os.utime(profile_path, ns=(profile_path.stat().st_atime_ns, profile_path.stat().st_mtime_ns + 5_000_000))

    assert store.get_fact("shell") == "fish"


def test_neural_router_thread_safe_teach_and_route(tmp_path: Path) -> None:
    router = NeuralIntentRouter.from_path_or_seed(
        model_path=tmp_path / "intent.json",
        dataset_path=tmp_path / "dataset.json",
        auto_train=True,
    )

    def reader(idx: int) -> IntentRoute:
        return router.route(f"estado de la ram {idx}")

    def teacher(idx: int) -> None:
        router.add_samples([(f"frase de memoria {idx}", "sys_ram")], retrain=True, epochs=15)

    with ThreadPoolExecutor(max_workers=4) as pool:
        futs: list[Any] = []
        for i in range(4):
            futs.append(pool.submit(reader, i))
            if i < 2:
                futs.append(pool.submit(teacher, i))
        for fut in futs:
            fut.result()

    assert (tmp_path / "intent.json").is_file()
    assert (tmp_path / "dataset.json").is_file()


def test_agent_rolls_back_history_on_provider_error_and_uses_live_date() -> None:
    class EchoTool(BaseTool):
        @property
        def definition(self) -> ToolDefinition:
            return ToolDefinition(name="echo", description="echo", parameters={"type": "object"})

        def execute(self, **kwargs: Any) -> str:
            return "tool output"

    current_day = ["2026-12-03"]
    provider = MagicMock()
    provider.generate.side_effect = [
        LLMResponse(text="First ok", usage=TokenUsage(10, 5, 15)),
        LLMResponse(tool_calls=[ToolCall(name="echo", arguments={})]),
        ProviderError("upstream 503"),
        LLMResponse(text="Recovered next day", usage=TokenUsage(12, 6, 18)),
    ]

    agent = VaquitaAgent(
        provider=provider,
        tools=[EchoTool()],
        date_provider=lambda: current_day[0],
    )

    assert agent.run("turn one") == "First ok"
    assert agent.last_turn_usage == TokenUsage(10, 5, 15)
    assert agent.last_turn_latency_ms >= 0.0
    history_after_turn_one = list(agent.history)

    with pytest.raises(ProviderError, match="503"):
        agent.run("failing turn")

    # History must be cleanly restored with no orphan user or tool_calls messages
    assert agent.history == history_after_turn_one

    current_day[0] = "2026-12-04"
    assert agent.run("turn after midnight") == "Recovered next day"
    sent_msgs = provider.generate.call_args.args[0]
    assert any("Current Date: 2026-12-04" in (m.content or "") for m in sent_msgs)


def test_agent_routes_core_query_when_trailing_filler_present() -> None:
    provider = MagicMock()
    provider.generate.return_value = LLMResponse(text="RAM ok")
    router = MagicMock()
    router.route.side_effect = [
        IntentRoute(intent="charla", confidence=0.72, is_confident=True),
        IntentRoute(intent="sys_ram", confidence=0.91, is_confident=True),
    ]

    agent = VaquitaAgent(provider=provider, router=router)
    agent.run("decime la ram, gracias!")

    assert agent.last_route is not None
    assert agent.last_route.intent == "sys_ram"
    assert router.route.call_args_list[1].args[0] == "decime la ram"


def test_daemon_bearer_auth_and_cli_auto_token(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    token_file = tmp_path / "daemon.token"
    with patch.dict("os.environ", {}, clear=False):
        os.environ.pop("VAQUITA_DAEMON_TOKEN", None)
        token = ensure_daemon_token(token_path=token_file)
    assert token_file.is_file()
    assert stat.S_IMODE(token_file.stat().st_mode) == 0o600

    provider = MagicMock()
    provider.generate.return_value = LLMResponse(
        text="Autorizado",
        usage=TokenUsage(prompt_tokens=20, completion_tokens=8, total_tokens=28),
    )
    server = VaquitaServer(
        agent_factory=lambda: VaquitaAgent(provider=provider),
        port=0,
        auth_token=token,
    )
    server.start_background()
    try:
        base_url = f"http://127.0.0.1:{server.port}"
        status_h, health = _http_json(f"{base_url}/api/health")
        assert status_h == 200
        assert health["auth_required"] is True

        status_unauth, _ = _http_json(f"{base_url}/api/chat", method="POST", data={"prompt": "hola"})
        assert status_unauth == 401

        status_bad, _ = _http_json(
            f"{base_url}/api/chat",
            method="POST",
            data={"prompt": "hola"},
            token="wrong-token",
        )
        assert status_bad == 401

        status_ok, body_ok = _http_json(
            f"{base_url}/api/chat",
            method="POST",
            data={"prompt": "hola"},
            token=token,
        )
        assert status_ok == 200
        assert body_ok["response"] == "Autorizado"
        assert body_ok["usage"]["total_tokens"] == 28

        _, health_after = _http_json(f"{base_url}/api/health")
        assert health_after["telemetry"]["requests"] == 1
        assert health_after["telemetry"]["total_tokens"] == 28

        with patch.dict("os.environ", {"VAQUITA_DAEMON_TOKEN": token}):
            with patch("vaquita.interface.cli.build_agent") as mock_build:
                code = cli_main(["--port", str(server.port), "hola"])
            assert code == 0
            mock_build.assert_not_called()
            assert "Autorizado" in capsys.readouterr().out
    finally:
        server.stop()


def test_daemon_stream_interruption_does_not_fallback_to_duplicate_execution(
    capsys: pytest.CaptureFixture[str],
) -> None:
    health_resp = MagicMock()
    health_resp.status = 200
    health_resp.read.return_value = json.dumps({"status": "ok"}).encode("utf-8")
    health_resp.__enter__.return_value = health_resp

    class BrokenStreamResponse:
        def __enter__(self) -> "BrokenStreamResponse":
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def __iter__(self) -> Any:
            yield b"event: token\n"
            yield b'data: {"token": "Parcial"}\n'
            raise OSError("connection reset by peer")

    with patch(
        "vaquita.interface.daemon_client.urllib.request.urlopen",
        side_effect=[health_resp, BrokenStreamResponse()],
    ):
        exit_code = try_daemon_stream(
            host="127.0.0.1",
            port=8765,
            prompt="haz algo",
            confirm_fn=lambda _: False,
        )

    assert exit_code == 1
    captured = capsys.readouterr()
    assert "Parcial" in captured.out
    assert "daemon stream interrupted" in captured.err


def test_bash_guardrails_distinguish_safe_tmp_subdir_and_readonly_pkg_cmds() -> None:
    assert not is_destructive_command("rm -rf /tmp/vaquita_safe_subdir")
    assert is_mutating_command("rm -rf /tmp/vaquita_safe_subdir")

    assert is_destructive_command("rm -rf /tmp")
    assert is_destructive_command("rm -rf /tmp/*")
    assert is_destructive_command('bash -c "rm -rf /"')
    assert is_destructive_command("find / -delete")

    assert not is_mutating_command("pacman -Qi python")
    assert not is_mutating_command("pip list")
    assert not is_mutating_command("cargo check")
    assert not is_mutating_command('echo "2 > 1"')
    assert is_mutating_command("pacman -S vim")
    assert is_mutating_command("pip install pytest")
    assert is_mutating_command("echo data > out.txt")

    confirm = MagicMock(return_value=False)
    tool = BashTool(confirm_fn=confirm)
    res = tool.execute(command="rm -rf /tmp/vaquita_safe_subdir")
    assert "Execution cancelled by user" in res
    confirm.assert_called_once()


def test_file_tools_preserve_mode_protect_sensitive_dotfiles_and_support_fallback_search(
    tmp_path: Path,
) -> None:
    script = tmp_path / "run.sh"
    script.write_text("#!/bin/sh\necho old\n", encoding="utf-8")
    os.chmod(script, 0o755)

    edit_tool = EditFileTool(confirm_fn=lambda _: True)
    res = edit_tool.execute(path=str(script), old_text="echo old", new_text="echo new")
    assert "Edited" in res
    assert stat.S_IMODE(script.stat().st_mode) == 0o755

    write_tool = WriteFileTool(confirm_fn=lambda _: True)
    assert "Execution blocked" in write_tool.execute(
        path=str(Path.home() / ".ssh" / "authorized_keys"),
        content="bad",
        overwrite=True,
    )
    assert "Execution blocked" in edit_tool.execute(
        path=str(Path.home() / ".config" / "vaquita" / ".env"),
        old_text="a",
        new_text="b",
    )

    search_tool = SearchFilesTool()
    with patch("vaquita.tools.files.find_binary", return_value=None):
        found = search_tool.execute(pattern="echo new", directory=str(tmp_path))
        assert "run.sh:2: echo new" in found


def test_arecord_uses_mono_s16le_and_vosk_blocks_zip_slip(tmp_path: Path) -> None:
    recorder = LocalAudioRecorder(sample_rate=16000)
    captured_cmd: list[str] = []

    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        captured_cmd.extend(cmd)
        Path(cmd[-1]).write_bytes(b"RIFFWAVE")
        return subprocess.CompletedProcess(cmd, 0, stdout=b"", stderr=b"")

    with (
        patch("shutil.which", side_effect=lambda b: "/usr/bin/arecord" if b == "arecord" else None),
        patch("subprocess.run", side_effect=fake_run),
    ):
        recorder.record(duration_seconds=1.0)

    assert "-f" in captured_cmd and "S16_LE" in captured_cmd
    assert "-c" in captured_cmd and "1" in captured_cmd

    evil_zip = io.BytesIO()
    with zipfile.ZipFile(evil_zip, "w") as zf:
        zf.writestr("../escape.txt", "pwned")
    evil_zip.seek(0)

    fake_resp = MagicMock()
    fake_resp.read.side_effect = [evil_zip.getvalue(), b""]
    fake_resp.__enter__.return_value = fake_resp

    with patch("vaquita.infrastructure.vosk_wake.urllib.request.urlopen", return_value=fake_resp):
        with pytest.raises(WakeWordModelError, match="unsafe archive path"):
            ensure_vosk_model(models_dir=tmp_path / "models", model_name="demo")


def test_parse_due_at_normalizes_timezone_aware_iso() -> None:
    utc_dt = datetime(2026, 11, 17, 15, 0, 0, tzinfo=timezone.utc)
    expected_local = utc_dt.astimezone().replace(tzinfo=None, microsecond=0).isoformat()
    assert parse_due_at("2026-11-17T15:00:00+00:00") == expected_local


def test_cpu_temp_falls_back_to_hwmon(tmp_path: Path) -> None:
    hwmon_dev = tmp_path / "hwmon0"
    hwmon_dev.mkdir()
    (hwmon_dev / "name").write_text("k10temp\n", encoding="utf-8")
    (hwmon_dev / "temp1_input").write_text("54250\n", encoding="utf-8")

    real_path = Path

    def fake_path(raw: str) -> Path:
        if raw == "/sys/class/thermal":
            return tmp_path / "missing_thermal"
        if raw == "/sys/class/hwmon":
            return tmp_path
        return real_path(raw)

    with patch("vaquita.infrastructure.fast_path.Path", side_effect=fake_path):
        summary = _read_cpu_temp()

    assert summary == "Temperatura CPU (k10temp): 54.2°C."


def test_persistent_sessions_survive_server_restart_and_rest_api(tmp_path: Path) -> None:
    db_path = tmp_path / "sessions.db"

    def make_agent() -> VaquitaAgent:
        provider = MagicMock()
        provider.generate.side_effect = lambda msgs, tools=None: LLMResponse(
            text=f"user_turns={sum(1 for m in msgs if m.role == 'user')}"
        )
        return VaquitaAgent(provider=provider)

    store1 = SQLiteSessionStore(db_path=db_path)
    server1 = VaquitaServer(agent_factory=make_agent, port=0, session_store=store1)
    server1.start_background()
    try:
        base1 = f"http://127.0.0.1:{server1.port}"
        st, r1 = _http_json(f"{base1}/api/chat", method="POST", data={"prompt": "hola", "session_id": "dev"})
        assert st == 200
        assert r1["response"] == "user_turns=1"
    finally:
        server1.stop()

    # Restart server with fresh store pointing to the same SQLite DB
    store2 = SQLiteSessionStore(db_path=db_path)
    server2 = VaquitaServer(agent_factory=make_agent, port=0, session_store=store2)
    server2.start_background()
    try:
        base2 = f"http://127.0.0.1:{server2.port}"
        st_list, sessions_body = _http_json(f"{base2}/api/sessions")
        assert st_list == 200
        assert any(s["session_id"] == "dev" for s in sessions_body["sessions"])

        st_msgs, msgs_body = _http_json(f"{base2}/api/sessions/dev")
        assert st_msgs == 200
        assert len(msgs_body["messages"]) == 2

        st2, r2 = _http_json(f"{base2}/api/chat", method="POST", data={"prompt": "sigue", "session_id": "dev"})
        assert st2 == 200
        assert r2["response"] == "user_turns=2"

        st_del, _ = _http_json(f"{base2}/api/sessions/dev", method="DELETE")
        assert st_del == 200

        st3, r3 = _http_json(f"{base2}/api/chat", method="POST", data={"prompt": "nuevo", "session_id": "dev"})
        assert st3 == 200
        assert r3["response"] == "user_turns=1"
    finally:
        server2.stop()


def test_openai_compat_parses_usage_on_generate_and_stream() -> None:
    provider = OpenAICompatibleProvider(api_key="key")
    resp = MagicMock(status_code=200)
    resp.json.return_value = {
        "choices": [{"message": {"role": "assistant", "content": "ok"}}],
        "usage": {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18},
    }
    with patch.object(provider._session, "post", return_value=resp):
        out = provider.generate([Message(role="user", content="hi")])
    assert out.usage == TokenUsage(11, 7, 18)

    stream_resp = MagicMock(status_code=200)
    stream_resp.iter_lines.return_value = [
        b'data: {"choices":[{"delta":{"content":"hi"}}]}',
        b'data: {"choices":[],"usage":{"prompt_tokens":5,"completion_tokens":3,"total_tokens":8}}',
        b"data: [DONE]",
    ]
    with patch.object(provider._session, "post", return_value=stream_resp):
        out_stream = provider.generate_stream([Message(role="user", content="hi")])
    assert out_stream.text == "hi"
    assert out_stream.usage == TokenUsage(5, 3, 8)
