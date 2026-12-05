from pathlib import Path
from unittest.mock import MagicMock

from vaquita.core.agent import VaquitaAgent, build_system_prompt
from vaquita.core.providers import (
    LLMResponse,
    Message,
    ToolCall,
    ToolDefinition,
)
from vaquita.core.router import IntentRoute
from vaquita.tools.base import BaseTool


class DummyTool(BaseTool):
    @property
    def definition(self) -> ToolDefinition:
        return ToolDefinition(
            name="test_tool",
            description="Dummy tool for testing",
            parameters={"type": "object"},
        )

    def execute(self, **kwargs: object) -> str:
        return "dummy result"


def test_agent_direct_response() -> None:
    mock_provider = MagicMock()
    mock_provider.generate.return_value = LLMResponse(text="Direct answer")

    agent = VaquitaAgent(provider=mock_provider)
    result = agent.run("hello")

    assert result == "Direct answer"
    mock_provider.generate.assert_called_once()


def test_agent_executes_tool_flow() -> None:
    mock_provider = MagicMock()
    tool_call = ToolCall(name="test_tool", arguments={})
    first_response = LLMResponse(text=None, tool_calls=[tool_call])
    second_response = LLMResponse(text="Final summarized answer", tool_calls=[])

    mock_provider.generate.side_effect = [first_response, second_response]

    recorded_calls: list[ToolCall] = []
    agent = VaquitaAgent(
        provider=mock_provider,
        tools=[DummyTool()],
        on_tool_execute=recorded_calls.append,
    )
    result = agent.run("do action")

    assert result == "Final summarized answer"
    assert len(recorded_calls) == 1
    assert recorded_calls[0].name == "test_tool"
    assert mock_provider.generate.call_count == 2


def test_agent_handles_unregistered_tool() -> None:
    mock_provider = MagicMock()
    unregistered_call = ToolCall(name="missing_tool", arguments={})
    first_response = LLMResponse(text=None, tool_calls=[unregistered_call])
    second_response = LLMResponse(text="Recovered from missing tool", tool_calls=[])

    mock_provider.generate.side_effect = [first_response, second_response]

    agent = VaquitaAgent(provider=mock_provider, tools=[])
    result = agent.run("call unknown")

    assert result == "Recovered from missing tool"
    assert mock_provider.generate.call_count == 2


def test_agent_iteration_limit() -> None:
    mock_provider = MagicMock()
    loop_call = ToolCall(name="test_tool", arguments={})
    mock_provider.generate.return_value = LLMResponse(text=None, tool_calls=[loop_call])

    agent = VaquitaAgent(
        provider=mock_provider,
        tools=[DummyTool()],
        max_iterations=3,
    )
    result = agent.run("infinite loop")

    assert "Maximum iteration limit reached" in result
    assert mock_provider.generate.call_count == 3


def test_agent_preserves_history_across_turns() -> None:
    mock_provider = MagicMock()
    mock_provider.generate.side_effect = [
        LLMResponse(text="response one"),
        LLMResponse(text="response two"),
    ]

    agent = VaquitaAgent(provider=mock_provider)
    agent.run("query one")
    agent.run("query two")

    assert mock_provider.generate.call_count == 2
    second_call_messages = mock_provider.generate.call_args_list[1].args[0]
    roles = [m.role for m in second_call_messages]
    assert roles == ["system", "user", "model", "user"]
    assert second_call_messages[1].content == "query one"
    assert second_call_messages[2].content == "response one"
    assert second_call_messages[3].content == "query two"


def test_agent_reset() -> None:
    mock_provider = MagicMock()
    mock_provider.generate.return_value = LLMResponse(text="answer")

    agent = VaquitaAgent(provider=mock_provider)
    agent.run("initial query")
    assert len(agent.history) == 3

    agent.reset()
    assert len(agent.history) == 1
    assert agent.history[0].role == "system"


def test_agent_history_trimming() -> None:
    mock_provider = MagicMock()
    mock_provider.generate.return_value = LLMResponse(text="ok")

    agent = VaquitaAgent(provider=mock_provider, max_history_messages=4)
    for i in range(5):
        agent.run(f"turn {i}")

    # 1 system message + at most 4 recent non-system messages
    assert len(agent.history) == 5
    assert agent.history[0].role == "system"
    assert agent.history[-1].role == "model"


def test_agent_trimming_preserves_atomic_user_turn() -> None:
    mock_provider = MagicMock()
    mock_provider.generate.return_value = LLMResponse(text="answer")

    agent = VaquitaAgent(provider=mock_provider, max_history_messages=4)
    agent._history.extend(
        [
            Message(role="user", content="first query"),
            Message(role="model", tool_calls=[ToolCall(name="bash", arguments={"command": "ls"})]),
            Message(role="tool", name="bash", content="files"),
            Message(role="model", content="files listed"),
            Message(role="user", content="second query"),
            Message(role="model", content="answer 2"),
        ]
    )

    agent._trim_history()

    assert agent.history[0].role == "system"
    assert agent.history[1].role == "user"
    assert agent.history[1].content == "second query"


def test_agent_with_confident_router_enriches_prompt_and_notifies() -> None:
    mock_provider = MagicMock()
    mock_provider.generate.return_value = LLMResponse(text="Terminal handled")

    mock_router = MagicMock()
    mock_router.route.return_value = IntentRoute(
        intent="terminal",
        confidence=0.98,
        is_confident=True,
    )

    recorded_routes: list[IntentRoute] = []
    agent = VaquitaAgent(
        provider=mock_provider,
        router=mock_router,
        on_intent=recorded_routes.append,
    )

    result = agent.run("revisa el disco")
    assert result == "Terminal handled"
    assert len(recorded_routes) == 1
    assert recorded_routes[0].intent == "terminal"
    assert agent.last_route == recorded_routes[0]

    # Verify injected intent guidance into user turn
    user_turn = agent.history[1]
    assert user_turn.role == "user"
    assert user_turn.content == "revisa el disco"

    # Reset clears route state
    agent.reset()
    assert agent.last_route is None


def test_agent_with_unconfident_router_leaves_prompt_raw() -> None:
    mock_provider = MagicMock()
    mock_provider.generate.return_value = LLMResponse(text="General answer")

    mock_router = MagicMock()
    mock_router.route.return_value = IntentRoute(
        intent="unknown",
        confidence=0.25,
        is_confident=False,
    )

    agent = VaquitaAgent(provider=mock_provider, router=mock_router)
    result = agent.run("algo no visto")

    assert result == "General answer"
    user_turn = agent.history[1]
    assert user_turn.content == "algo no visto"


def test_agent_fast_path_bypasses_llm_and_streams_tokens() -> None:
    mock_provider = MagicMock()
    mock_fast_path = MagicMock()
    mock_fast_path.try_handle.return_value = "Hola. ¿En qué te ayudo?"

    agent = VaquitaAgent(
        provider=mock_provider,
        tools=[DummyTool()],
        fast_path=mock_fast_path,
    )
    tokens: list[str] = []
    result = agent.run_stream("hola", on_token=tokens.append)

    assert result == "Hola. ¿En qué te ayudo?"
    assert tokens == ["Hola. ¿En qué te ayudo?"]
    mock_provider.generate.assert_not_called()
    assert [m.role for m in agent.history] == ["system", "user", "model"]
    assert agent.history[-1].content == "Hola. ¿En qué te ayudo?"


def test_agent_prunes_tools_on_charla_without_memory_cues() -> None:
    mock_provider = MagicMock()
    mock_provider.generate.return_value = LLMResponse(text="Linux es un kernel.")

    mock_router = MagicMock()
    mock_router.route.return_value = IntentRoute(
        intent="charla",
        confidence=0.82,
        is_confident=True,
    )

    agent = VaquitaAgent(
        provider=mock_provider,
        tools=[DummyTool()],
        router=mock_router,
    )
    result = agent.run("explicame que es linux")

    assert result == "Linux es un kernel."
    call_kwargs = mock_provider.generate.call_args.kwargs
    assert call_kwargs["tools"] is None


def test_agent_keeps_tools_on_charla_with_memory_cues_or_terminal_intent() -> None:
    mock_provider = MagicMock()
    mock_provider.generate.return_value = LLMResponse(text="Listo.")

    mock_router = MagicMock()
    mock_router.route.return_value = IntentRoute(
        intent="charla",
        confidence=0.80,
        is_confident=True,
    )

    agent = VaquitaAgent(
        provider=mock_provider,
        tools=[DummyTool()],
        router=mock_router,
    )
    agent.run("recorda que prefiero vim")
    assert mock_provider.generate.call_args.kwargs["tools"] is not None

    mock_router.route.return_value = IntentRoute(
        intent="terminal",
        confidence=0.90,
        is_confident=True,
    )
    agent.run("mostrame los archivos")
    assert mock_provider.generate.call_args.kwargs["tools"] is not None


def test_build_system_prompt_includes_current_date_when_provided() -> None:
    prompt = build_system_prompt(
        host_context="System Environment:\n- OS: Linux",
        current_date="2026-11-15",
    )
    assert "Current Date: 2026-11-15" in prompt
    assert "System Environment:" in prompt


class NamedDummyTool(BaseTool):
    def __init__(self, tool_name: str) -> None:
        self._tool_name = tool_name

    @property
    def definition(self) -> ToolDefinition:
        return ToolDefinition(
            name=self._tool_name,
            description=f"Dummy {self._tool_name}",
            parameters={"type": "object"},
        )

    def execute(self, **kwargs: object) -> str:
        return "ok"


def test_agent_fine_grained_tool_pruning_for_terminal_and_charla_memory() -> None:
    mock_provider = MagicMock()
    mock_provider.generate.return_value = LLMResponse(text="Ok")
    mock_router = MagicMock()
    tools = [
        NamedDummyTool("bash"),
        NamedDummyTool("remember_fact"),
        NamedDummyTool("save_episode"),
        NamedDummyTool("recall_memory"),
    ]
    agent = VaquitaAgent(provider=mock_provider, tools=tools, router=mock_router)

    mock_router.route.return_value = IntentRoute(intent="terminal", confidence=0.9, is_confident=True)
    agent.run("listame los archivos")
    sent_tools = [t.name for t in mock_provider.generate.call_args.kwargs["tools"]]
    assert sent_tools == ["bash"]

    mock_router.route.return_value = IntentRoute(intent="charla", confidence=0.85, is_confident=True)
    agent.run("recorda que uso neovim")
    sent_tools = [t.name for t in mock_provider.generate.call_args.kwargs["tools"]]
    assert sent_tools == ["remember_fact", "save_episode", "recall_memory"]

    mock_router.route.return_value = IntentRoute(intent="terminal", confidence=0.9, is_confident=True)
    agent.run("guarda la salida en memoria")
    sent_tools = [t.name for t in mock_provider.generate.call_args.kwargs["tools"]]
    assert sent_tools == ["bash", "remember_fact", "save_episode", "recall_memory"]


class DescribedDummyTool(BaseTool):
    def __init__(self, tool_name: str, description: str) -> None:
        self._tool_name = tool_name
        self._description = description

    @property
    def definition(self) -> ToolDefinition:
        return ToolDefinition(
            name=self._tool_name,
            description=self._description,
            parameters={"type": "object"},
        )

    def execute(self, **kwargs: object) -> str:
        return "ok"


def test_agent_keeps_tools_on_charla_when_tool_keywords_or_low_confidence() -> None:
    mock_provider = MagicMock()
    mock_provider.generate.return_value = LLMResponse(text="RAM ok")
    mock_router = MagicMock()
    mock_router.route.return_value = IntentRoute(
        intent="charla",
        confidence=0.80,
        is_confident=True,
    )

    agent = VaquitaAgent(
        provider=mock_provider,
        tools=[DescribedDummyTool("sys_check", "Inspect RAM and memory usage")],
        router=mock_router,
    )
    agent.run("que onda? como viene mi ram?")
    sent_tools = [t.name for t in mock_provider.generate.call_args.kwargs["tools"]]
    assert sent_tools == ["sys_check"]

    mock_router.route.return_value = IntentRoute(
        intent="charla",
        confidence=0.70,
        is_confident=True,
    )
    agent.run("algo ambiguo")
    assert mock_provider.generate.call_args.kwargs["tools"] is not None


def test_agent_resolves_clause_route_when_full_query_is_unconfident() -> None:
    mock_provider = MagicMock()
    mock_provider.generate.return_value = LLMResponse(text="Done")
    mock_router = MagicMock()
    mock_router.route.side_effect = [
        IntentRoute(intent="unknown", confidence=0.40, is_confident=False),
        IntentRoute(intent="sys_ram", confidence=0.85, is_confident=True),
    ]

    agent = VaquitaAgent(provider=mock_provider, router=mock_router)
    agent.run("que onda? me decís que onda mi ram?")

    assert agent.last_route is not None
    assert agent.last_route.intent == "sys_ram"
    assert mock_router.route.call_count == 2
    assert mock_router.route.call_args_list[1].args[0] == "me decis que onda mi ram"


def test_agent_injects_relevant_episodic_memories_without_polluting_history() -> None:
    from vaquita.memory.base import MemoryRecord

    mock_provider = MagicMock()
    mock_provider.generate.return_value = LLMResponse(text="Usaste Docker la semana pasada.")
    mock_memory = MagicMock()
    mock_memory.search.return_value = [
        MemoryRecord(id="1", content="El proyecto usa Docker Compose", category="infra", score=0.55),
        MemoryRecord(id="2", content="Ruido irrelevante", category="general", score=0.10),
    ]

    agent = VaquitaAgent(
        provider=mock_provider,
        episodic_memory=mock_memory,
        memory_limit=3,
        min_memory_score=0.2,
    )
    reply = agent.run("como levantamos el proyecto?")

    assert reply == "Usaste Docker la semana pasada."
    mock_memory.search.assert_called_once_with("como levantamos el proyecto?", limit=3)
    sent_messages = mock_provider.generate.call_args.args[0]
    assert sent_messages[1].role == "system"
    assert "El proyecto usa Docker Compose" in (sent_messages[1].content or "")
    assert "Ruido irrelevante" not in (sent_messages[1].content or "")
    assert all("Relevant Episodic Memories" not in (m.content or "") for m in agent.history)


def test_agent_recovers_when_tool_raises_type_or_value_error() -> None:
    from typing import Any

    class StrictTool(BaseTool):
        @property
        def definition(self) -> ToolDefinition:
            return ToolDefinition(
                name="strict_tool",
                description="Tool with strict integer arg",
                parameters={"type": "object"},
            )

        def _run(self, count: int = 1) -> str:
            if not isinstance(count, int):
                raise ValueError("count must be int")
            return f"count={count}"

        def execute(self, **kwargs: Any) -> str:
            return self._run(**kwargs)

    mock_provider = MagicMock()
    bad_call = ToolCall(name="strict_tool", arguments={"unexpected": 1})
    mock_provider.generate.side_effect = [
        LLMResponse(text=None, tool_calls=[bad_call]),
        LLMResponse(text="Recovered after invalid args"),
    ]

    agent = VaquitaAgent(provider=mock_provider, tools=[StrictTool()])
    reply = agent.run("run strict tool")

    assert reply == "Recovered after invalid args"
    assert agent.provider is mock_provider
    assert agent.router is None
    tool_msgs = [m for m in agent.history if m.role == "tool"]
    assert len(tool_msgs) == 1
    assert "Error executing tool 'strict_tool':" in (tool_msgs[0].content or "")


def test_agent_tool_selector_prunes_agenda_media_files_and_spanish_cues() -> None:
    mock_provider = MagicMock()
    mock_provider.generate.return_value = LLMResponse(text="Ok")
    mock_router = MagicMock()
    tools = [
        NamedDummyTool("bash"),
        NamedDummyTool("set_reminder"),
        NamedDummyTool("list_reminders"),
        NamedDummyTool("media_control"),
        NamedDummyTool("read_file"),
        NamedDummyTool("search_files"),
        NamedDummyTool("remember_fact"),
    ]
    agent = VaquitaAgent(provider=mock_provider, tools=tools, router=mock_router)

    mock_router.route.return_value = IntentRoute(intent="agenda", confidence=0.9, is_confident=True)
    agent.run("recordame comprar cafe")
    assert [t.name for t in mock_provider.generate.call_args.kwargs["tools"]] == [
        "set_reminder",
        "list_reminders",
    ]

    mock_router.route.return_value = IntentRoute(intent="sys_media", confidence=0.9, is_confident=True)
    agent.run("que cancion esta sonando")
    assert [t.name for t in mock_provider.generate.call_args.kwargs["tools"]] == ["media_control"]

    mock_router.route.return_value = IntentRoute(intent="sys_files", confidence=0.9, is_confident=True)
    agent.run("lee readme")
    assert [t.name for t in mock_provider.generate.call_args.kwargs["tools"]] == [
        "bash",
        "read_file",
        "search_files",
    ]

    # Even if router misclassifies Spanish media request as charla, Spanish domain cue keeps tools
    mock_router.route.return_value = IntentRoute(intent="charla", confidence=0.85, is_confident=True)
    agent.run("subi el volumen porfa")
    assert mock_provider.generate.call_args.kwargs["tools"] is not None


def test_agent_refreshes_profile_context_dynamically_between_turns(tmp_path: Path) -> None:
    from vaquita.memory import UserProfileStore

    profile = UserProfileStore(path=tmp_path / "profile.json")
    mock_provider = MagicMock()
    mock_provider.generate.return_value = LLMResponse(text="Ok")

    agent = VaquitaAgent(provider=mock_provider, profile_store=profile)
    agent.run("primer turno")
    first_messages = mock_provider.generate.call_args_list[0].args[0]
    assert all("editor: helix" not in (m.content or "") for m in first_messages)

    profile.set_fact("editor", "helix", section="preferences")
    agent.run("segundo turno")
    second_messages = mock_provider.generate.call_args_list[1].args[0]
    assert any("editor: helix" in (m.content or "") for m in second_messages)
    assert all("editor: helix" not in (m.content or "") for m in agent.history)


def test_agent_tool_selector_narrows_unknown_terminal_and_sys_desktop() -> None:
    mock_provider = MagicMock()
    mock_provider.generate.return_value = LLMResponse(text="Ok")
    mock_router = MagicMock()
    tools = [
        NamedDummyTool("bash"),
        NamedDummyTool("set_reminder"),
        NamedDummyTool("media_control"),
        NamedDummyTool("read_file"),
        NamedDummyTool("clipboard"),
        NamedDummyTool("open_target"),
        NamedDummyTool("brightness_control"),
        NamedDummyTool("remember_fact"),
    ]
    agent = VaquitaAgent(provider=mock_provider, tools=tools, router=mock_router)

    # Unconfident route with clipboard cue sends only clipboard + bash (not all 8 tools)
    mock_router.route.return_value = IntentRoute(intent="unknown", confidence=0.35, is_confident=False)
    agent.run("copia esto al portapapeles")
    assert [t.name for t in mock_provider.generate.call_args.kwargs["tools"]] == ["bash", "clipboard"]

    # Terminal route without other domain cues sends only bash
    mock_router.route.return_value = IntentRoute(intent="terminal", confidence=0.9, is_confident=True)
    agent.run("mostra los procesos activos")
    assert [t.name for t in mock_provider.generate.call_args.kwargs["tools"]] == ["bash"]

    # sys_desktop route narrowed by clipboard cue sends only clipboard
    mock_router.route.return_value = IntentRoute(intent="sys_desktop", confidence=0.9, is_confident=True)
    agent.run("copia texto al portapapeles")
    assert [t.name for t in mock_provider.generate.call_args.kwargs["tools"]] == ["clipboard"]


def test_agent_compacts_large_past_tool_outputs_on_next_turn() -> None:
    class VerboseTool(BaseTool):
        @property
        def definition(self) -> ToolDefinition:
            return ToolDefinition(name="verbose", description="verbose", parameters={"type": "object"})

        def execute(self, **kwargs: object) -> str:
            return "X" * 1000

    mock_provider = MagicMock()
    mock_provider.generate.side_effect = [
        LLMResponse(tool_calls=[ToolCall(name="verbose", arguments={})]),
        LLMResponse(text="Turno 1 ok"),
        LLMResponse(text="Turno 2 ok"),
    ]
    agent = VaquitaAgent(
        provider=mock_provider,
        tools=[VerboseTool()],
        max_old_tool_chars=120,
    )
    agent.run("ejecuta verbose")

    # Within turn 1, second LLM call receives full 1000-char tool output
    turn1_second_call_msgs = mock_provider.generate.call_args_list[1].args[0]
    turn1_tool_msgs = [m for m in turn1_second_call_msgs if m.role == "tool"]
    assert len(turn1_tool_msgs[0].content or "") == 1000

    # On turn 2, past tool output is compacted
    agent.run("siguiente pregunta")
    turn2_msgs = mock_provider.generate.call_args_list[2].args[0]
    turn2_tool_msgs = [m for m in turn2_msgs if m.role == "tool"]
    assert "past tool output compacted" in (turn2_tool_msgs[0].content or "")
    assert len(turn2_tool_msgs[0].content or "") < 200


