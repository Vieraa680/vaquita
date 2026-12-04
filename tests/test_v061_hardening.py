from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sqlite3
import subprocess
import threading
import time
from typing import Any
from unittest.mock import MagicMock, patch
import urllib.request

from vaquita.core.agent import VaquitaAgent
from vaquita.core.providers import (
    FallbackProvider,
    LLMResponse,
    Message,
    ToolCall,
    ToolDefinition,
)
from vaquita.core.voice import BaseAudioRecorder, BaseAudioTranscriber
from vaquita.infrastructure.openai_compat import OpenAICompatibleProvider
from vaquita.infrastructure.voice import GroqAudioTranscriber
from vaquita.interface.daemon_client import trigger_hud
from vaquita.interface.server import VaquitaServer
from vaquita.tools.base import BaseTool
from vaquita.tools.bash import BashTool, is_destructive_command, is_mutating_command
from vaquita.tools.files import ReadFileTool, SearchFilesTool


def test_bash_blocks_multiline_subshell_xargs_and_recursive_rm_without_force() -> None:
    tool = BashTool()

    assert is_destructive_command("echo ok\nrm -rf /")
    assert is_destructive_command("echo ok\nshutdown -h now")
    assert is_destructive_command("echo $(rm -rf /etc)")
    assert is_destructive_command("echo `rm -rf /`")
    assert is_destructive_command("rm -r /etc")
    assert is_destructive_command("rm -r ~/")
    assert is_destructive_command("find /tmp | xargs rm -rf")
    assert "Execution blocked" in tool.execute(command="echo hi\nrm -rf /")

    assert not is_destructive_command('echo "line1\nrm -rf /"')
    assert not is_destructive_command("echo '$(rm -rf /)'")


def test_bash_detects_extended_mutating_git_multiline_subshell_and_xargs() -> None:
    assert is_mutating_command("git push origin main")
    assert is_mutating_command("git commit -m 'msg'")
    assert is_mutating_command("git rebase main")
    assert is_mutating_command("git merge feature")
    assert is_mutating_command("git stash drop")
    assert is_mutating_command("git branch -D old-branch")
    assert is_mutating_command("echo ok\nrm temp.txt")
    assert is_mutating_command("echo $(rm temp.txt)")
    assert is_mutating_command("find . -name '*.tmp' | xargs rm")

    assert not is_mutating_command("git status")
    assert not is_mutating_command("git branch -a")
    assert not is_mutating_command("git log -n 5")


def test_read_and_search_file_tools_block_sensitive_secret_paths(tmp_path: Path) -> None:
    fake_home = tmp_path / "home"
    ssh_dir = fake_home / ".ssh"
    ssh_dir.mkdir(parents=True)
    key_file = ssh_dir / "id_ed25519"
    key_file.write_text("PRIVATE-KEY-SECRET\n", encoding="utf-8")

    vaquita_cfg = fake_home / ".config" / "vaquita"
    vaquita_cfg.mkdir(parents=True)
    env_file = vaquita_cfg / ".env"
    env_file.write_text("GROQ_API_KEY=gsk_secret_123\n", encoding="utf-8")
    token_file = vaquita_cfg / "daemon.token"
    token_file.write_text("secret_daemon_token\n", encoding="utf-8")

    safe_file = fake_home / "notes.txt"
    safe_file.write_text("public note with SECRET keyword\n", encoding="utf-8")

    read_tool = ReadFileTool()
    search_tool = SearchFilesTool()

    with patch("vaquita.tools.files.Path.home", return_value=fake_home):
        assert "Execution blocked" in read_tool.execute(path=str(key_file))
        assert "Execution blocked" in read_tool.execute(path=str(env_file))
        assert "Execution blocked" in read_tool.execute(path=str(token_file))
        assert "Execution blocked" in read_tool.execute(path="/proc/self/environ")
        assert "public note" in read_tool.execute(path=str(safe_file))

        assert "Execution blocked" in search_tool.execute(pattern="SECRET", directory=str(ssh_dir))

        res_rg = search_tool.execute(pattern="SECRET", directory=str(fake_home))
        assert "notes.txt" in res_rg
        assert "id_ed25519" not in res_rg
        assert "daemon.token" not in res_rg
        assert "gsk_secret_123" not in res_rg

        with patch("vaquita.tools.files.find_binary", return_value=None):
            res_py = search_tool.execute(pattern="SECRET", directory=str(fake_home))
            assert "notes.txt" in res_py
            assert "id_ed25519" not in res_py
            assert "daemon.token" not in res_py
            assert "gsk_secret_123" not in res_py


def test_openai_provider_preserves_malformed_tool_arg_error_and_stream_options_fallback() -> None:
    provider = OpenAICompatibleProvider(api_key="test-key", sleep_fn=lambda _: None)

    bad_args_resp = MagicMock()
    bad_args_resp.status_code = 200
    bad_args_resp.json.return_value = {
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_bad",
                            "type": "function",
                            "function": {"name": "bash", "arguments": "{invalid json"},
                        }
                    ],
                }
            }
        ]
    }
    with patch.object(provider._session, "post", return_value=bad_args_resp):
        resp = provider.generate([Message(role="user", content="run")])
        assert len(resp.tool_calls) == 1
        assert resp.tool_calls[0].parse_error is not None
        assert "Malformed JSON" in resp.tool_calls[0].parse_error

    err_400 = MagicMock()
    err_400.status_code = 400
    err_400.text = '{"error": {"message": "Unknown field: stream_options"}}'
    err_400.json.return_value = {"error": {"message": "Unknown field: stream_options"}}

    ok_stream = MagicMock()
    ok_stream.status_code = 200
    ok_stream.iter_lines.return_value = [
        b'data: {"choices": [{"delta": {"content": "hola"}}]}',
        b"data: [DONE]",
    ]

    with patch.object(provider._session, "post", side_effect=[err_400, ok_stream]) as mock_post:
        streamed = provider.generate_stream([Message(role="user", content="hi")])
        assert streamed.text == "hola"
        assert mock_post.call_count == 2
        first_payload = mock_post.call_args_list[0].kwargs["json"]
        second_payload = mock_post.call_args_list[1].kwargs["json"]
        assert "stream_options" in first_payload
        assert "stream_options" not in second_payload


def test_agent_handles_tool_parse_error_and_sqlite_or_timeout_exceptions() -> None:
    class FailingTool(BaseTool):
        def __init__(self, exc: Exception) -> None:
            self._exc = exc
            self.called = False

        @property
        def definition(self) -> ToolDefinition:
            return ToolDefinition(name="flaky", description="Flaky tool", parameters={"type": "object"})

        def execute(self, **kwargs: Any) -> str:
            self.called = True
            raise self._exc

    responses = [
        LLMResponse(
            tool_calls=[
                ToolCall(name="flaky", arguments={}, call_id="c1", parse_error="Malformed JSON"),
                ToolCall(name="flaky", arguments={}, call_id="c2"),
            ]
        ),
        LLMResponse(text="Recovered cleanly"),
    ]
    provider = MagicMock()
    provider.generate.side_effect = responses

    tool = FailingTool(sqlite3.OperationalError("database is locked"))
    agent = VaquitaAgent(provider=provider, tools=[tool])
    reply = agent.run("do thing")

    assert reply == "Recovered cleanly"
    tool_msgs = [m for m in agent.history if m.role == "tool"]
    assert len(tool_msgs) == 2
    assert "Invalid arguments" in (tool_msgs[0].content or "")
    assert "database is locked" in (tool_msgs[1].content or "")

    timeout_provider = MagicMock()
    timeout_provider.generate.side_effect = [
        LLMResponse(tool_calls=[ToolCall(name="flaky", arguments={}, call_id="c3")]),
        LLMResponse(text="Handled timeout"),
    ]
    timeout_tool = FailingTool(subprocess.TimeoutExpired(cmd=["sleep"], timeout=5.0))
    timeout_agent = VaquitaAgent(provider=timeout_provider, tools=[timeout_tool])
    assert timeout_agent.run("slow") == "Handled timeout"


def test_groq_transcriber_retries_transient_429_and_closes_session() -> None:
    err_429 = MagicMock()
    err_429.status_code = 429
    err_429.text = "rate limited"

    ok_200 = MagicMock()
    ok_200.status_code = 200
    ok_200.json.return_value = {"text": "listo"}

    transcriber = GroqAudioTranscriber(api_key="test-key", max_retries=2, sleep_fn=lambda _: None)
    with patch.object(transcriber._session, "post", side_effect=[err_429, ok_200]) as mock_post:
        assert transcriber.transcribe(b"wav_data") == "listo"
        assert mock_post.call_count == 2
        err_429.close.assert_called_once()
        ok_200.close.assert_called_once()

    with patch.object(transcriber._session, "close") as mock_close:
        transcriber.close()
        mock_close.assert_called_once()


def test_fallback_provider_close_closes_both_providers() -> None:
    primary = MagicMock()
    fallback = MagicMock()
    composite = FallbackProvider(primary=primary, fallback=fallback)
    composite.close()
    primary.close.assert_called_once()
    fallback.close.assert_called_once()


def test_server_closes_evicted_deleted_and_stopped_providers_and_filters_tool_call_messages() -> None:
    created_providers: list[MagicMock] = []

    def make_agent() -> VaquitaAgent:
        provider = MagicMock()
        provider.generate.return_value = LLMResponse(text="ok")
        created_providers.append(provider)
        agent = VaquitaAgent(provider=provider, tools=[])
        return agent

    server = VaquitaServer(
        agent_factory=make_agent,
        host="127.0.0.1",
        port=0,
        max_sessions=2,
    )
    server.prepare()
    assert server._httpd is not None
    try:
        agent_a, _ = server._httpd.get_session("alpha")
        agent_a.restore_history(
            [
                Message(role="user", content="check"),
                Message(
                    role="model",
                    content="Let me check...",
                    tool_calls=[ToolCall(name="bash", arguments={"command": "ls"}, call_id="c1")],
                ),
                Message(role="tool", name="bash", content="file.txt", tool_call_id="c1"),
                Message(role="model", content="Found file.txt."),
            ]
        )
        msgs = server._httpd.get_session_messages_data("alpha")
        assert msgs == [
            {"role": "user", "content": "check"},
            {"role": "model", "content": "Found file.txt."},
        ]

        # Creating "beta" evicts "alpha" (max_sessions=2: default + 1 other)
        server._httpd.get_session("beta")
        created_providers[1].close.assert_called_once()

        assert server._httpd.delete_session("beta") is True
        created_providers[2].close.assert_called_once()
    finally:
        server.stop()

    created_providers[0].close.assert_called_once()


def test_server_serializes_concurrent_voice_recording() -> None:
    active_recordings = 0
    max_concurrent = 0
    guard = threading.Lock()

    class SlowRecorder(BaseAudioRecorder):
        def record(self, duration_seconds: float = 4.0) -> bytes:
            nonlocal active_recordings, max_concurrent
            with guard:
                active_recordings += 1
                max_concurrent = max(max_concurrent, active_recordings)
            time.sleep(0.05)
            with guard:
                active_recordings -= 1
            return b"wav"

    class StaticTranscriber(BaseAudioTranscriber):
        def transcribe(self, audio_bytes: bytes, mime_type: str = "audio/wav") -> str:
            return "hola"

    def make_agent() -> VaquitaAgent:
        provider = MagicMock()
        provider.generate.return_value = LLMResponse(text="ok")
        return VaquitaAgent(provider=provider, tools=[])

    server = VaquitaServer(
        agent_factory=make_agent,
        host="127.0.0.1",
        port=0,
        recorder=SlowRecorder(),
        transcriber=StaticTranscriber(),
    )
    server.start_background()
    try:
        url = f"http://127.0.0.1:{server.port}/api/voice"

        def call_voice(sid: str) -> int:
            req = urllib.request.Request(
                url,
                data=json.dumps({"record_seconds": 0.1, "session_id": sid}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req) as resp:
                return int(resp.status)

        with ThreadPoolExecutor(max_workers=3) as pool:
            statuses = list(pool.map(call_voice, ["s1", "s2", "s3"]))

        assert statuses == [200, 200, 200]
        assert max_concurrent == 1
    finally:
        server.stop()


def test_trigger_hud_sends_bearer_token_and_respects_env_url() -> None:
    captured_requests: list[urllib.request.Request] = []

    class DummyResp:
        def __enter__(self) -> "DummyResp":
            return self

        def __exit__(self, *args: object) -> None:
            return None

    def fake_urlopen(req: urllib.request.Request, timeout: float = 0.8) -> DummyResp:
        captured_requests.append(req)
        return DummyResp()

    with (
        patch.dict("os.environ", {"VAQUITA_HUD_IPC_URL": "http://127.0.0.1:9876", "VAQUITA_DAEMON_TOKEN": "hud_tok"}),
        patch("urllib.request.urlopen", side_effect=fake_urlopen),
    ):
        assert trigger_hud("show") is True

    assert len(captured_requests) == 1
    assert captured_requests[0].full_url == "http://127.0.0.1:9876/show"
    assert captured_requests[0].get_header("Authorization") == "Bearer hud_tok"
