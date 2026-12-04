from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
import json
import sqlite3
import subprocess
import time

from vaquita.core.fast_path import BaseFastPath
from vaquita.core.providers import (
    BaseLLMProvider,
    Message,
    StreamingLLMProvider,
    TokenUsage,
    ToolCall,
    ToolDefinition,
)
from vaquita.core.router import BaseIntentRouter, IntentRoute
from vaquita.core.text_prep import QueryPreprocessResult, preprocess_query
from vaquita.core.tool_selector import BaseToolSelector as BaseToolSelector
from vaquita.core.tool_selector import DefaultToolSelector as DefaultToolSelector
from vaquita.memory.base import BaseMemory, BaseProfileStore
from vaquita.tools.base import BaseTool

_FILLER_CLAUSES = frozenset(
    {
        "hola",
        "hola vaquita",
        "buenas",
        "buenos dias",
        "buenas tardes",
        "buenas noches",
        "que onda",
        "todo bien",
        "como estas",
        "gracias",
        "muchas gracias",
        "por favor",
        "porfa",
        "che",
        "oye",
        "hey",
        "hi",
        "hello",
        "thanks",
        "thank you",
        "please",
    }
)

DEFAULT_SYSTEM_PROMPT = (
    "Tu nombre es Vaquita. Eres un asistente personal conciso y operativo para Linux. "
    "Responde en el idioma del usuario, de forma breve y directa. "
    "El usuario puede hablar de forma informal o coloquial: si mezcla un saludo o muletilla "
    "con un pedido técnico o del sistema, ignora el saludo y resuelve el pedido usando herramientas. "
    "Usa herramientas solo cuando sea necesario y nunca ejecutes comandos destructivos."
)


def build_system_prompt(
    host_context: str | None = None,
    memory_context: str | None = None,
    current_date: str | None = None,
) -> str:
    parts = [DEFAULT_SYSTEM_PROMPT]
    if current_date and current_date.strip():
        parts.append(f"Current Date: {current_date.strip()}")
    if host_context and host_context.strip():
        parts.append(host_context.strip())
    if memory_context and memory_context.strip():
        parts.append(memory_context.strip())
    return "\n\n".join(parts)


class VaquitaAgent:
    def __init__(
        self,
        provider: BaseLLMProvider,
        tools: Sequence[BaseTool] | None = None,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        max_iterations: int = 5,
        max_history_messages: int = 20,
        max_old_tool_chars: int = 400,
        on_tool_execute: Callable[[ToolCall], None] | None = None,
        router: BaseIntentRouter | None = None,
        on_intent: Callable[[IntentRoute], None] | None = None,
        fast_path: BaseFastPath | None = None,
        tool_selector: BaseToolSelector | None = None,
        episodic_memory: BaseMemory | None = None,
        profile_store: BaseProfileStore | None = None,
        memory_limit: int = 3,
        min_memory_score: float = 0.2,
        date_provider: Callable[[], str] | None = None,
    ) -> None:
        self._provider = provider
        self._tools_map = {tool.definition.name: tool for tool in (tools or [])}
        self._system_prompt = system_prompt
        self._max_iterations = max_iterations
        self._max_history_messages = max_history_messages
        self._max_old_tool_chars = max(80, max_old_tool_chars)
        self._on_tool_execute = on_tool_execute
        self._router = router
        self._on_intent = on_intent
        self._fast_path = fast_path
        self._tool_selector: BaseToolSelector = tool_selector or DefaultToolSelector()
        self._episodic_memory = episodic_memory
        self._profile_store = profile_store
        self._memory_limit = max(1, memory_limit)
        self._min_memory_score = min_memory_score
        self._date_provider = date_provider
        self._last_route: IntentRoute | None = None
        self._last_turn_usage = TokenUsage()
        self._last_turn_latency_ms = 0.0
        self._turn_tool_listener: Callable[[ToolCall], None] | None = None
        self._history: list[Message] = []
        self.reset()

    def reset(self) -> None:
        self._history = []
        self._last_route = None
        self._last_turn_usage = TokenUsage()
        self._last_turn_latency_ms = 0.0
        if self._system_prompt.strip():
            self._history.append(Message(role="system", content=self._system_prompt))

    def restore_history(self, messages: Sequence[Message]) -> None:
        self.reset()
        for msg in messages:
            if msg.role != "system":
                self._history.append(msg)
        self._trim_history()

    @property
    def last_route(self) -> IntentRoute | None:
        return self._last_route

    @property
    def last_turn_usage(self) -> TokenUsage:
        return self._last_turn_usage

    @property
    def last_turn_latency_ms(self) -> float:
        return self._last_turn_latency_ms

    @property
    def provider(self) -> BaseLLMProvider:
        return self._provider

    @property
    def router(self) -> BaseIntentRouter | None:
        return self._router

    @contextmanager
    def tool_listener(
        self,
        callback: Callable[[ToolCall], None] | None,
    ) -> Iterator[None]:
        """Temporarily observe tool calls within the current turn."""
        previous = self._turn_tool_listener
        self._turn_tool_listener = callback
        try:
            yield
        finally:
            self._turn_tool_listener = previous

    @property
    def history(self) -> list[Message]:
        return list(self._history)

    @property
    def tool_definitions(self) -> list[ToolDefinition]:
        return [tool.definition for tool in self._tools_map.values()]

    def _trim_history(self) -> None:
        has_system = bool(self._history and self._history[0].role == "system")
        system_offset = 1 if has_system else 0
        non_system = self._history[system_offset:]

        if len(non_system) <= self._max_history_messages:
            return

        cut_idx = len(non_system) - self._max_history_messages
        while cut_idx < len(non_system) and non_system[cut_idx].role != "user":
            cut_idx += 1

        kept = non_system[cut_idx:]
        if not kept:
            user_indices = [i for i, m in enumerate(non_system) if m.role == "user"]
            if user_indices:
                kept = non_system[user_indices[-1]:]
            else:
                kept = non_system[-1:]

        if has_system:
            self._history = [self._history[0]] + kept
        else:
            self._history = kept

    def _select_tools(
        self,
        user_input: str,
        route: IntentRoute | None,
    ) -> list[ToolDefinition] | None:
        return self._tool_selector.select(user_input, route, self.tool_definitions)

    def run(self, user_input: str) -> str:
        return self.run_stream(user_input, on_token=None)

    def _resolve_route(
        self,
        user_input: str,
        prep: QueryPreprocessResult,
    ) -> IntentRoute | None:
        if self._router is None:
            return None

        route = self._router.route(user_input)
        if (not route.is_confident or route.intent == "charla") and len(prep.clauses) > 1:
            candidates: list[str] = []
            if prep.core_query and prep.core_query != prep.normalized:
                candidates.append(prep.core_query)
            for clause in reversed(prep.clauses):
                if clause and clause != prep.normalized and clause not in candidates:
                    candidates.append(clause)

            for candidate in candidates:
                clause_route = self._router.route(candidate)
                if clause_route.is_confident and clause_route.intent != "charla":
                    route = clause_route
                    break

        if self._on_intent:
            self._on_intent(route)
        return route

    def _retrieve_memory_message(self, user_input: str) -> Message | None:
        if self._episodic_memory is None:
            return None

        records = self._episodic_memory.search(user_input, limit=self._memory_limit)
        relevant = [r for r in records if r.score >= self._min_memory_score]
        if not relevant:
            return None

        lines = ["Relevant Episodic Memories:"]
        for rec in relevant:
            lines.append(f"- [{rec.category}] {rec.content}")
        return Message(role="system", content="\n".join(lines))

    def _retrieve_profile_message(self) -> Message | None:
        if self._profile_store is None:
            return None
        ctx = self._profile_store.format_context().strip()
        if not ctx:
            return None
        return Message(role="system", content=ctx)

    def _retrieve_date_message(self) -> Message | None:
        if self._date_provider is None:
            return None
        current = self._date_provider().strip()
        if not current:
            return None
        return Message(role="system", content=f"Current Date: {current}")

    def _with_runtime_context(
        self,
        date_msg: Message | None,
        profile_msg: Message | None,
        memory_msg: Message | None,
    ) -> list[Message]:
        messages = list(self._history)
        insert_idx = 1 if messages and messages[0].role == "system" else 0
        for extra_msg in (date_msg, profile_msg, memory_msg):
            if extra_msg is not None:
                messages.insert(insert_idx, extra_msg)
                insert_idx += 1
        return messages

    def _compact_past_tool_messages(self) -> None:
        compacted: list[Message] = []
        for msg in self._history:
            if (
                msg.role == "tool"
                and msg.content
                and len(msg.content) > self._max_old_tool_chars
            ):
                compacted.append(
                    Message(
                        role=msg.role,
                        name=msg.name,
                        content=msg.content[: self._max_old_tool_chars]
                        + "\n[... past tool output compacted ...]",
                        tool_call_id=msg.tool_call_id,
                    )
                )
            else:
                compacted.append(msg)
        self._history = compacted

    def run_stream(
        self,
        user_input: str,
        on_token: Callable[[str], None] | None = None,
    ) -> str:
        started_at = time.monotonic()
        turn_usage = TokenUsage()
        self._last_turn_usage = turn_usage
        self._last_turn_latency_ms = 0.0

        prep = preprocess_query(user_input, filler_clauses=_FILLER_CLAUSES)
        self._last_route = self._resolve_route(user_input, prep)

        history_snapshot = list(self._history)
        self._compact_past_tool_messages()
        self._history.append(Message(role="user", content=user_input))

        if self._fast_path is not None:
            fast_reply = self._fast_path.try_handle(user_input, self._last_route)
            if fast_reply is not None:
                self._history.append(Message(role="model", content=fast_reply))
                self._trim_history()
                self._last_turn_latency_ms = round((time.monotonic() - started_at) * 1000.0, 2)
                if on_token is not None:
                    on_token(fast_reply)
                return fast_reply

        self._trim_history()
        tool_defs = self._select_tools(user_input, self._last_route)
        memory_msg = self._retrieve_memory_message(user_input)

        try:
            for iteration in range(self._max_iterations):
                date_msg = self._retrieve_date_message()
                profile_msg = self._retrieve_profile_message()
                turn_messages = self._with_runtime_context(date_msg, profile_msg, memory_msg)
                if on_token is not None and isinstance(self._provider, StreamingLLMProvider):
                    streamed_chunks: list[str] = []

                    def _tracking_on_token(
                        token: str,
                        sink: list[str] = streamed_chunks,
                    ) -> None:
                        sink.append(token)
                        on_token(token)

                    response = self._provider.generate_stream(
                        turn_messages,
                        tools=tool_defs,
                        on_token=_tracking_on_token,
                    )
                    if response.tool_calls and streamed_chunks and not "".join(streamed_chunks).endswith("\n"):
                        on_token("\n")
                else:
                    response = self._provider.generate(turn_messages, tools=tool_defs)
                    if on_token is not None and response.text and not response.tool_calls:
                        on_token(response.text)

                if response.usage is not None:
                    turn_usage = turn_usage + response.usage

                if not response.tool_calls:
                    self._history.append(
                        Message(
                            role="model",
                            content=response.text,
                            raw_content=response.raw_content,
                        )
                    )
                    self._trim_history()
                    self._last_turn_usage = turn_usage
                    self._last_turn_latency_ms = round((time.monotonic() - started_at) * 1000.0, 2)
                    return response.text or ""

                normalized_calls = [
                    ToolCall(
                        name=tc.name,
                        arguments=tc.arguments,
                        call_id=tc.call_id or f"call_{iteration}_{idx}",
                        parse_error=tc.parse_error,
                    )
                    for idx, tc in enumerate(response.tool_calls)
                ]

                self._history.append(
                    Message(
                        role="model",
                        content=response.text,
                        tool_calls=normalized_calls,
                        raw_content=response.raw_content,
                    )
                )

                for call in normalized_calls:
                    if self._on_tool_execute:
                        self._on_tool_execute(call)
                    if self._turn_tool_listener:
                        self._turn_tool_listener(call)

                    tool = self._tools_map.get(call.name)
                    if tool is None:
                        result_content = f"Error: Tool '{call.name}' is not registered."
                    elif call.parse_error:
                        result_content = (
                            f"Error: Invalid arguments for tool '{call.name}': {call.parse_error}"
                        )
                    else:
                        try:
                            result_content = tool.execute(**call.arguments)
                        except (
                            TypeError,
                            ValueError,
                            OSError,
                            sqlite3.Error,
                            subprocess.TimeoutExpired,
                            json.JSONDecodeError,
                        ) as exc:
                            result_content = f"Error executing tool '{call.name}': {exc}"

                    self._history.append(
                        Message(
                            role="tool",
                            name=call.name,
                            content=result_content,
                            tool_call_id=call.call_id,
                        )
                    )
        except Exception:
            self._history = history_snapshot
            raise

        self._trim_history()
        self._last_turn_usage = turn_usage
        self._last_turn_latency_ms = round((time.monotonic() - started_at) * 1000.0, 2)
        return "Execution stopped: Maximum iteration limit reached."
