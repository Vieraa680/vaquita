from pathlib import Path
from unittest.mock import MagicMock, patch
import pytest

from vaquita.core.providers import BaseLLMProvider, ProviderAuthError
from vaquita.core.router import BaseIntentRouter
from vaquita.factory import (
    create_agent,
    create_episodic_memory,
    create_profile_store,
    create_provider,
    create_router,
)
from vaquita.memory import BaseMemory, BaseProfileStore
from vaquita.infrastructure.openai_compat import OpenAICompatibleProvider


def test_create_provider_groq() -> None:
    with patch.dict("os.environ", {"GROQ_API_KEY": "dummy_groq_key"}):
        provider = create_provider("groq")
        assert isinstance(provider, OpenAICompatibleProvider)
        assert provider.model == "qwen/qwen3.8-27b"


def test_create_provider_nvidia() -> None:
    with patch.dict("os.environ", {"NVIDIA_API_KEY": "dummy_nvidia_key"}):
        provider = create_provider("nvidia")
        assert isinstance(provider, OpenAICompatibleProvider)
        assert provider.model == "meta/llama-3.3-70b-instruct"


def test_create_provider_openai_compat() -> None:
    with patch.dict("os.environ", {"OPENAI_API_KEY": "dummy_openai_key"}):
        provider = create_provider("openai_compat")
        assert isinstance(provider, OpenAICompatibleProvider)


def test_create_provider_llamacpp() -> None:
    with patch.dict("os.environ", {}, clear=True):
        provider = create_provider("llamacpp")
        assert isinstance(provider, OpenAICompatibleProvider)
        assert provider.base_url == "http://127.0.0.1:8080/v1"
        assert provider.model == "local-model"
        assert provider.top_p == 0.9
        assert provider.min_p == 0.05
        assert provider.repeat_penalty == 1.1


def test_create_provider_unknown() -> None:
    with pytest.raises(ValueError, match="Unknown provider 'invalid'"):
        create_provider("invalid")


def test_create_agent_with_custom_provider() -> None:
    mock_provider = MagicMock()
    agent = create_agent(provider=mock_provider, auto_approve=True)
    assert agent._provider is mock_provider
    assert len(agent.tool_definitions) == 1
    assert agent.tool_definitions[0].name == "bash"
    assert agent.history[0].content is not None
    assert "System Environment:" in agent.history[0].content


def test_create_agent_with_explicit_system_prompt() -> None:
    mock_provider = MagicMock()
    custom_prompt = "Custom system instructions."
    agent = create_agent(
        provider=mock_provider,
        system_prompt=custom_prompt,
    )
    assert agent.history[0].content == custom_prompt


def test_create_router_factory() -> None:
    with patch("vaquita.factory.NeuralIntentRouter.from_path_or_seed") as mock_from_seed:
        mock_router = MagicMock(spec=BaseIntentRouter)
        mock_from_seed.return_value = mock_router

        router = create_router()
        assert router is mock_router
        mock_from_seed.assert_called_once_with(
            model_path=None,
            dataset_path=None,
            auto_train=True,
        )


def test_create_agent_with_router_options() -> None:
    mock_provider = MagicMock()
    custom_router = MagicMock(spec=BaseIntentRouter)

    # Injected custom router
    agent_with_custom = create_agent(
        provider=mock_provider,
        router=custom_router,
    )
    assert agent_with_custom._router is custom_router

    # Enabled router via factory
    with patch("vaquita.factory.create_router") as mock_create_router:
        mock_created = MagicMock(spec=BaseIntentRouter)
        mock_create_router.return_value = mock_created

        agent_enabled = create_agent(
            provider=mock_provider,
            enable_router=True,
        )
        assert agent_enabled._router is mock_created
        mock_create_router.assert_called_once()


def test_create_memory_factories_and_agent_injection(tmp_path: Path) -> None:
    profile = create_profile_store(path=tmp_path / "profile.json")
    assert isinstance(profile, BaseProfileStore)

    episodic = create_episodic_memory(db_path=tmp_path / "memory.db")
    assert isinstance(episodic, BaseMemory)

    mock_provider = MagicMock()
    agent = create_agent(
        provider=mock_provider,
        profile_store=profile,
        episodic_memory=episodic,
        enable_memory=True,
    )

    tool_names = [tool.name for tool in agent.tool_definitions]
    assert "bash" in tool_names
    assert "remember_fact" in tool_names
    assert "save_episode" in tool_names
    assert "recall_memory" in tool_names
    assert agent._episodic_memory is episodic


def test_create_llamacpp_provider_uses_low_temperature_for_tool_calling() -> None:
    from vaquita.factory import create_provider
    from vaquita.infrastructure.openai_compat import OpenAICompatibleProvider

    provider = create_provider("llamacpp")
    assert isinstance(provider, OpenAICompatibleProvider)
    assert provider.temperature == 0.15


def test_create_agent_with_reminders_enabled(tmp_path: Path) -> None:
    from vaquita.factory import create_reminder_store

    store = create_reminder_store(db_path=tmp_path / "reminders.db")
    agent = create_agent(
        provider=MagicMock(),
        reminder_store=store,
        enable_reminders=True,
    )
    tool_names = [t.name for t in agent.tool_definitions]
    assert {"set_reminder", "list_reminders", "cancel_reminder"}.issubset(tool_names)


def test_create_agent_with_file_tools_enabled() -> None:
    agent = create_agent(provider=MagicMock(), enable_file_tools=True)
    tool_names = [t.name for t in agent.tool_definitions]
    assert {"read_file", "search_files", "write_file", "edit_file"}.issubset(tool_names)


def test_create_agent_with_media_tools_enabled() -> None:
    agent = create_agent(provider=MagicMock(), enable_media_tools=True)
    tool_names = [t.name for t in agent.tool_definitions]
    assert "media_control" in tool_names


def test_create_agent_fast_path_uses_media_tool_when_enabled() -> None:
    mock_provider = MagicMock()
    agent = create_agent(
        provider=mock_provider,
        enable_fast_path=True,
        enable_media_tools=True,
    )
    with patch("vaquita.tools.media.MediaControlTool.execute", return_value="Media paused") as mock_media:
        reply = agent.run("pausa la musica")
    assert reply == "Media paused"
    mock_media.assert_called_once_with(action="pause", value=None)
    mock_provider.generate.assert_not_called()


def test_create_agent_with_desktop_tools_enabled() -> None:
    agent = create_agent(provider=MagicMock(), enable_desktop_tools=True)
    tool_names = [t.name for t in agent.tool_definitions]
    assert {"clipboard", "open_target", "brightness_control"}.issubset(tool_names)

    mock_provider = MagicMock()
    fast_agent = create_agent(
        provider=mock_provider,
        enable_fast_path=True,
        enable_desktop_tools=True,
    )
    with patch("vaquita.tools.desktop.BrightnessControlTool.execute", return_value="Brightness set") as mock_bright:
        assert fast_agent.run("poné el brillo al 50%") == "Brightness set"
    mock_bright.assert_called_once_with(action="set", value=50)
    mock_provider.generate.assert_not_called()


def test_create_provider_with_fallback_env() -> None:
    from vaquita.core.providers import FallbackProvider

    with patch.dict(
        "os.environ",
        {"GROQ_API_KEY": "dummy_groq_key", "VAQUITA_FALLBACK_PROVIDER": "llamacpp"},
        clear=True,
    ):
        provider = create_provider("groq")
        assert isinstance(provider, FallbackProvider)
        assert isinstance(provider.primary, OpenAICompatibleProvider)
        assert isinstance(provider.fallback, OpenAICompatibleProvider)
        assert provider.fallback.model == "local-model"
