from collections.abc import Iterator
from unittest.mock import MagicMock, patch
import pytest

from vaquita.core.providers import ProviderAuthError, ProviderError, ToolCall
from vaquita.core.router import IntentRoute
from vaquita.interface import cli as cli_module
from vaquita.interface.cli import (
    _confirm_command,
    _log_intent,
    _log_tool_call,
    build_agent,
    load_configuration,
    main,
)


@pytest.fixture(autouse=True)
def _isolate_default_daemon_port() -> Iterator[None]:
    """Prevent standalone CLI unit tests from talking to a live daemon on port 8765."""
    real_try = cli_module._try_daemon_stream

    def guarded_try(
        host: str,
        port: int,
        prompt: str,
        requested_provider: str | None = None,
        synthesizer: object = None,
        auto_approve: bool = False,
        session_id: str | None = None,
    ) -> int | None:
        if port == 8765:
            return None
        return real_try(
            host=host,
            port=port,
            prompt=prompt,
            requested_provider=requested_provider,
            synthesizer=synthesizer,  # type: ignore[arg-type]
            auto_approve=auto_approve,
            session_id=session_id,
        )

    with patch("vaquita.interface.cli._try_daemon_stream", side_effect=guarded_try):
        yield


def test_log_tool_call(capsys: pytest.CaptureFixture[str]) -> None:
    call = ToolCall(name="bash", arguments={"command": "uptime"})
    _log_tool_call(call)
    captured = capsys.readouterr()
    assert "[bash] uptime" in captured.out


def test_log_intent(capsys: pytest.CaptureFixture[str]) -> None:
    confident = IntentRoute(intent="terminal", confidence=0.95, is_confident=True)
    _log_intent(confident)
    assert "[router] terminal (95%)" in capsys.readouterr().out

    unknown = IntentRoute(intent="unknown", confidence=0.4, is_confident=False)
    _log_intent(unknown)
    assert capsys.readouterr().out == ""


def test_main_missing_api_key(capsys: pytest.CaptureFixture[str]) -> None:
    with patch("vaquita.interface.cli.build_agent", side_effect=ProviderAuthError("Key is missing")):
        code = main(["test prompt"])
        assert code == 1
        captured = capsys.readouterr()
        assert "Key is missing" in captured.err


def test_main_provider_flag(capsys: pytest.CaptureFixture[str]) -> None:
    mock_agent = MagicMock()
    mock_agent.run.return_value = "Fast response"

    with patch("vaquita.interface.cli.build_agent", return_value=mock_agent) as mock_builder:
        code = main(["--provider", "groq", "test prompt"])
        assert code == 0
        mock_builder.assert_called_once_with(
            provider_name="groq",
            auto_approve=False,
            enable_router=True,
            enable_memory=True,
        )
        assert "Fast response" in capsys.readouterr().out


def test_main_yes_flag() -> None:
    mock_agent = MagicMock()
    mock_agent.run.return_value = "Done"

    with patch("vaquita.interface.cli.build_agent", return_value=mock_agent) as mock_builder:
        code = main(["-y", "do action"])
        assert code == 0
        mock_builder.assert_called_once_with(
            provider_name=None,
            auto_approve=True,
            enable_router=True,
            enable_memory=True,
        )


def test_main_no_router_flag() -> None:
    mock_agent = MagicMock()
    mock_agent.run.return_value = "Done"

    with patch("vaquita.interface.cli.build_agent", return_value=mock_agent) as mock_builder:
        code = main(["--no-router", "do action"])
        assert code == 0
        mock_builder.assert_called_once_with(
            provider_name=None,
            auto_approve=False,
            enable_router=False,
            enable_memory=True,
        )


def test_main_no_memory_flag() -> None:
    mock_agent = MagicMock()
    mock_agent.run.return_value = "Done"

    with patch("vaquita.interface.cli.build_agent", return_value=mock_agent) as mock_builder:
        code = main(["--no-memory", "do action"])
        assert code == 0
        mock_builder.assert_called_once_with(
            provider_name=None,
            auto_approve=False,
            enable_router=True,
            enable_memory=False,
        )


def test_confirm_command_input() -> None:
    with patch("builtins.input", side_effect=["y", "si", "sí", "n", ""]):
        assert _confirm_command("rm a")
        assert _confirm_command("rm b")
        assert _confirm_command("rm c")
        assert not _confirm_command("rm d")
        assert not _confirm_command("rm e")


def test_confirm_command_interrupt() -> None:
    with patch("builtins.input", side_effect=KeyboardInterrupt):
        assert not _confirm_command("rm f")


def test_main_direct_prompt_success(capsys: pytest.CaptureFixture[str]) -> None:
    mock_agent = MagicMock()
    mock_agent.run.return_value = "System is operational"

    with patch("vaquita.interface.cli.build_agent", return_value=mock_agent):
        code = main(["check", "system"])
        assert code == 0
        mock_agent.run.assert_called_once_with("check system")
        captured = capsys.readouterr()
        assert "System is operational" in captured.out


def test_main_direct_prompt_with_flags(capsys: pytest.CaptureFixture[str]) -> None:
    mock_agent = MagicMock()
    mock_agent.run.return_value = "Files listed"

    with patch("vaquita.interface.cli.build_agent", return_value=mock_agent):
        code = main(["ls", "-la", "/tmp"])
        assert code == 0
        mock_agent.run.assert_called_once_with("ls -la /tmp")
        captured = capsys.readouterr()
        assert "Files listed" in captured.out


def test_main_direct_prompt_provider_error(capsys: pytest.CaptureFixture[str]) -> None:
    mock_agent = MagicMock()
    mock_agent.run.side_effect = ProviderError("API failure")

    with patch("vaquita.interface.cli.build_agent", return_value=mock_agent):
        code = main(["fail"])
        assert code == 1
        captured = capsys.readouterr()
        assert "Error: API failure" in captured.err


def test_build_agent_groq_missing_key() -> None:
    with patch.dict("os.environ", {}, clear=True):
        with pytest.raises(ProviderAuthError, match="GROQ_API_KEY"):
            build_agent("groq")


def test_build_agent_unknown_provider() -> None:
    with pytest.raises(ValueError, match="Unknown provider 'unsupported'"):
        build_agent("unsupported")


def test_main_interactive_exit(capsys: pytest.CaptureFixture[str]) -> None:
    mock_agent = MagicMock()

    with (
        patch("vaquita.interface.cli.build_agent", return_value=mock_agent),
        patch("builtins.input", side_effect=["exit"]),
    ):
        code = main([])
        assert code == 0
        captured = capsys.readouterr()
        assert "Vaquita - Terminal Assistant" in captured.out
        mock_agent.run.assert_not_called()


def test_main_interactive_query_flow(capsys: pytest.CaptureFixture[str]) -> None:
    mock_agent = MagicMock()
    mock_agent.run.return_value = "All good"

    with (
        patch("vaquita.interface.cli.build_agent", return_value=mock_agent),
        patch("builtins.input", side_effect=["status", "exit"]),
    ):
        code = main([])
        assert code == 0
        mock_agent.run.assert_called_once_with("status")
        captured = capsys.readouterr()
        assert "All good" in captured.out


def test_main_interactive_clear_command(capsys: pytest.CaptureFixture[str]) -> None:
    mock_agent = MagicMock()

    with (
        patch("vaquita.interface.cli.build_agent", return_value=mock_agent),
        patch("builtins.input", side_effect=["clear", "exit"]),
    ):
        code = main([])
        assert code == 0
        mock_agent.reset.assert_called_once()
        captured = capsys.readouterr()
        assert "Session history cleared." in captured.out


def test_load_configuration_calls() -> None:
    with patch("vaquita.interface.cli.load_dotenv") as mock_load:
        load_configuration()
        assert mock_load.call_count >= 1


def test_main_serve_port_in_use(capsys: pytest.CaptureFixture[str]) -> None:
    from vaquita.interface.server import ServerError

    with patch("vaquita.interface.server.VaquitaServer.prepare", side_effect=ServerError("El puerto 8765 ya está en uso")):
        code = main(["--serve"])
        assert code == 1
        captured = capsys.readouterr()
        assert "El puerto 8765 ya está en uso" in captured.err


def test_main_uses_running_daemon_stream(capsys: pytest.CaptureFixture[str]) -> None:
    from vaquita.core.agent import VaquitaAgent
    from vaquita.interface.server import VaquitaServer

    mock_agent = MagicMock(spec=VaquitaAgent)

    def fake_run_stream(prompt: str, on_token: object = None) -> str:
        if callable(on_token):
            on_token("Hola ")
            on_token("rápido")
        return "Hola rápido"

    mock_agent.run_stream.side_effect = fake_run_stream
    mock_agent.last_route = None

    server = VaquitaServer(
        agent_factory=lambda: mock_agent,
        port=0,
        provider_name="llamacpp",
    )
    server.start_background()
    try:
        with patch("vaquita.interface.cli.build_agent") as mock_builder:
            code = main(["--port", str(server.port), "--provider", "llamacpp", "hola"])
            assert code == 0
            mock_builder.assert_not_called()
        captured = capsys.readouterr()
        assert "Hola rápido" in captured.out
    finally:
        server.stop()


def test_main_falls_back_on_provider_mismatch_or_no_daemon(
    capsys: pytest.CaptureFixture[str],
) -> None:
    from vaquita.core.agent import VaquitaAgent
    from vaquita.interface.server import VaquitaServer

    daemon_agent = MagicMock(spec=VaquitaAgent)
    server = VaquitaServer(
        agent_factory=lambda: daemon_agent,
        port=0,
        provider_name="llamacpp",
    )
    server.start_background()

    local_agent = MagicMock()
    local_agent.run.return_value = "Local groq reply"
    try:
        with patch("vaquita.interface.cli.build_agent", return_value=local_agent) as mock_builder:
            code = main(["--port", str(server.port), "--provider", "groq", "hola"])
            assert code == 0
            mock_builder.assert_called_once()
        captured = capsys.readouterr()
        assert "Local groq reply" in captured.out

        with patch("vaquita.interface.cli.build_agent", return_value=local_agent) as mock_builder:
            code = main(["--port", str(server.port), "--no-daemon", "hola"])
            assert code == 0
            mock_builder.assert_called_once()
    finally:
        server.stop()


def test_main_teach_flag_adds_sample_and_retrains(capsys: pytest.CaptureFixture[str]) -> None:
    from vaquita.neural.router import NeuralIntentRouter

    mock_router = MagicMock(spec=NeuralIntentRouter)
    with patch("vaquita.factory.create_router", return_value=mock_router):
        code = main(["--teach", "sys_ram", "tirame la posta de la memoria"])

    assert code == 0
    mock_router.add_samples.assert_called_once_with(
        [("tirame la posta de la memoria", "sys_ram")],
        retrain=True,
    )
    captured = capsys.readouterr()
    assert "Aprendido: 'tirame la posta de la memoria' -> sys_ram" in captured.out


def test_main_version_flag(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc_info:
        main(["--version"])
    assert exc_info.value.code == 0
    assert "vaquita " in capsys.readouterr().out


def test_daemon_rejects_mutating_command_without_stdin_prompt(capsys: pytest.CaptureFixture[str]) -> None:
    from vaquita.interface.cli import _reject_mutating_in_daemon

    with patch("builtins.input", side_effect=AssertionError("input() must not be called in daemon mode")):
        assert _reject_mutating_in_daemon("rm -f /tmp/demo") is False
    assert "Blocked mutating command" in capsys.readouterr().err


def test_main_daemon_stream_prints_tool_call_events(capsys: pytest.CaptureFixture[str]) -> None:
    from vaquita.core.agent import VaquitaAgent
    from vaquita.core.providers import LLMResponse, ToolCall
    from vaquita.interface.server import VaquitaServer
    from vaquita.tools.base import BaseTool
    from vaquita.core.providers import ToolDefinition

    class DummyTool(BaseTool):
        @property
        def definition(self) -> ToolDefinition:
            return ToolDefinition(name="bash", description="bash", parameters={"type": "object"})

        def execute(self, **kwargs: object) -> str:
            return "up 1 day"

    mock_provider = MagicMock()
    mock_provider.generate.side_effect = [
        LLMResponse(text=None, tool_calls=[ToolCall(name="bash", arguments={"command": "uptime"})]),
        LLMResponse(text="Uptime OK"),
    ]
    agent = VaquitaAgent(provider=mock_provider, tools=[DummyTool()])

    server = VaquitaServer(agent_factory=lambda: agent, port=0)
    server.start_background()
    try:
        code = main(["--port", str(server.port), "estado"])
        assert code == 0
        out = capsys.readouterr().out
        assert "[bash] uptime" in out
        assert "Uptime OK" in out
    finally:
        server.stop()


def test_main_speak_flag_invokes_synthesizer(capsys: pytest.CaptureFixture[str]) -> None:
    mock_agent = MagicMock()
    mock_agent.run.return_value = "Respuesta hablada"
    mock_synth = MagicMock()

    with (
        patch("vaquita.interface.cli.build_agent", return_value=mock_agent),
        patch("vaquita.factory.create_synthesizer", return_value=mock_synth),
    ):
        code = main(["--no-daemon", "--speak", "hola"])
        assert code == 0
        mock_synth.speak.assert_called_once_with("Respuesta hablada")
        assert "Respuesta hablada" in capsys.readouterr().out


def test_main_daemon_stream_handles_confirm_required(capsys: pytest.CaptureFixture[str]) -> None:
    from vaquita.core.agent import VaquitaAgent
    from vaquita.core.providers import LLMResponse, ToolCall, ToolDefinition
    from vaquita.interface.server import ConfirmationBroker, VaquitaServer
    from vaquita.tools.base import BaseTool

    broker = ConfirmationBroker(timeout_seconds=5.0)
    executed_cmds: list[str] = []

    class GuardedTool(BaseTool):
        @property
        def definition(self) -> ToolDefinition:
            return ToolDefinition(name="bash", description="bash", parameters={"type": "object"})

        def execute(self, **kwargs: object) -> str:
            cmd = str(kwargs.get("command", ""))
            if not broker.request_confirmation(cmd):
                return "cancelled"
            executed_cmds.append(cmd)
            return "deleted"

    def make_agent() -> VaquitaAgent:
        provider = MagicMock()
        provider.generate.side_effect = [
            LLMResponse(tool_calls=[ToolCall(name="bash", arguments={"command": "rm /tmp/x"})]),
            LLMResponse(text="Hecho"),
        ]
        return VaquitaAgent(provider=provider, tools=[GuardedTool()])

    server = VaquitaServer(
        agent_factory=make_agent,
        port=0,
        confirmation_broker=broker,
    )
    server.start_background()
    try:
        with patch("vaquita.interface.cli._confirm_command", return_value=True) as mock_confirm:
            code = main(["--port", str(server.port), "borra x"])
        assert code == 0
        mock_confirm.assert_called_once_with("rm /tmp/x")
        assert executed_cmds == ["rm /tmp/x"]
        assert "Hecho" in capsys.readouterr().out
    finally:
        server.stop()


def test_main_install_service_flag(capsys: pytest.CaptureFixture[str], tmp_path: object) -> None:
    from pathlib import Path
    from vaquita.infrastructure.systemd import SystemdServiceError

    unit = Path(str(tmp_path)) / "vaquita.service"
    with patch("vaquita.infrastructure.systemd.install_user_service", return_value=unit) as mock_install:
        code = main(["--install-service", "--port", "8899"])
    assert code == 0
    mock_install.assert_called_once_with(host="127.0.0.1", port=8899, listen=False, speak=False)
    assert "Installed and enabled" in capsys.readouterr().out

    with patch(
        "vaquita.infrastructure.systemd.install_user_service",
        side_effect=SystemdServiceError("no systemd"),
    ):
        err_code = main(["--install-service"])
    assert err_code == 1
    assert "no systemd" in capsys.readouterr().err


def test_main_cli_oneshot_is_ephemeral_by_default_and_persists_with_session(
    capsys: pytest.CaptureFixture[str],
) -> None:
    from vaquita.core.agent import VaquitaAgent
    from vaquita.core.providers import LLMResponse
    from vaquita.interface.server import VaquitaServer

    def make_agent() -> VaquitaAgent:
        provider = MagicMock()
        provider.generate.side_effect = lambda msgs, tools=None: LLMResponse(
            text=f"turns={sum(1 for m in msgs if m.role == 'user')}"
        )
        return VaquitaAgent(provider=provider)

    server = VaquitaServer(agent_factory=make_agent, port=0)
    server.start_background()
    try:
        assert main(["--port", str(server.port), "uno"]) == 0
        assert "turns=1" in capsys.readouterr().out

        assert main(["--port", str(server.port), "dos"]) == 0
        assert "turns=1" in capsys.readouterr().out

        assert main(["--port", str(server.port), "--session", "dev", "tres"]) == 0
        assert "turns=1" in capsys.readouterr().out

        assert main(["--port", str(server.port), "--session", "dev", "cuatro"]) == 0
        assert "turns=2" in capsys.readouterr().out
    finally:
        server.stop()
