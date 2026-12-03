from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
import re
from typing import Protocol, runtime_checkable

from vaquita.core.fast_path import BaseFastPath
from vaquita.core.providers import (
    BaseLLMProvider,
    Message,
    StreamingLLMProvider,
    ToolCall,
    ToolDefinition,
)
from vaquita.core.router import BaseIntentRouter, IntentRoute
from vaquita.core.text_prep import QueryPreprocessResult, normalize_text, preprocess_query
from vaquita.memory.base import BaseMemory, BaseProfileStore
from vaquita.tools.base import BaseTool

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


_MEMORY_CUE_RE = re.compile(
    r"\b(?:recuerda|recorda|recordar|acordate|acordar|olvides|memoria|guarda|me llamo|prefiero|soy)\b"
)
_MEMORY_TOOL_NAMES = frozenset({"remember_fact", "save_episode", "recall_memory"})
_REMINDER_TOOL_NAMES = frozenset({"set_reminder", "list_reminders", "cancel_reminder"})
_MEDIA_TOOL_NAMES = frozenset({"media_control"})
_FILE_TOOL_NAMES = frozenset({"read_file", "search_files", "write_file", "edit_file", "bash"})
_DESKTOP_TOOL_NAMES = frozenset({"clipboard", "open_target", "brightness_control"})
_INTENT_TOOL_ALLOWLIST: dict[str, frozenset[str]] = {
    "agenda": _REMINDER_TOOL_NAMES,
    "sys_media": _MEDIA_TOOL_NAMES,
    "sys_files": _FILE_TOOL_NAMES,
    "sys_desktop": _DESKTOP_TOOL_NAMES,
}
_DOMAIN_TOOL_GROUPS: tuple[tuple[frozenset[str], frozenset[str]], ...] = (
    (
        _MEDIA_TOOL_NAMES,
        frozenset(
            {
                "musica",
                "cancion",
                "tema",
                "volumen",
                "sonido",
                "audio",
                "pausa",
                "reproducir",
                "reproduce",
                "silencia",
                "mute",
                "siguiente",
                "anterior",
                "playerctl",
                "volume",
                "media",
            }
        ),
    ),
    (
        _REMINDER_TOOL_NAMES,
        frozenset(
            {
                "recordatorio",
                "recordatorios",
                "alarma",
                "alarmas",
                "agenda",
                "timer",
                "temporizador",
                "avisame",
                "avisa",
                "cita",
                "reminder",
                "reminders",
            }
        ),
    ),
    (
        frozenset({"read_file", "search_files", "write_file", "edit_file"}),
        frozenset(
            {
                "archivo",
                "archivos",
                "fichero",
                "leer",
                "lee",
                "lineas",
                "linea",
                "busca",
                "buscar",
                "codigo",
                "carpeta",
                "directorio",
                "escribi",
                "escribir",
                "edita",
                "editar",
                "modifica",
                "modificar",
                "reemplaza",
                "file",
                "files",
            }
        ),
    ),
    (
        frozenset({"clipboard"}),
        frozenset({"portapapeles", "clipboard", "copiado", "copia", "copiar", "pegar", "pegado"}),
    ),
    (
        frozenset({"open_target"}),
        frozenset({"abri", "abrir", "abre", "navegador", "enlace", "link", "url", "web", "browser"}),
    ),
    (
        frozenset({"brightness_control"}),
        frozenset({"brillo", "pantalla", "luminosidad", "backlight", "brightness"}),
    ),
)
_TOOL_KEYWORD_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "from",
        "into",
        "that",
        "this",
        "use",
        "when",
        "only",
        "tool",
        "dummy",
        "para",
        "con",
        "por",
        "que",
        "una",
        "uno",
        "los",
        "las",
        "del",
    }
)


@runtime_checkable
class BaseToolSelector(Protocol):
    def select(
        self,
        user_input: str,
        route: IntentRoute | None,
        tools: Sequence[ToolDefinition],
    ) -> list[ToolDefinition] | None: ...


class DefaultToolSelector:
    """Route-aware tool selector that derives domain cues from registered ToolDefinitions."""

    def __init__(self, charla_prune_threshold: float = 0.75) -> None:
        self._charla_prune_threshold = charla_prune_threshold

    @staticmethod
    def _derive_tool_keywords(tools: Sequence[ToolDefinition]) -> frozenset[str]:
        keywords: set[str] = set()
        registered = {t.name for t in tools}
        for tool in tools:
            if tool.name in _MEMORY_TOOL_NAMES:
                continue
            tokens = normalize_text(f"{tool.name} {tool.description}").split()
            keywords.update(
                tok
                for tok in tokens
                if len(tok) >= 3 and tok not in _TOOL_KEYWORD_STOPWORDS
            )
        for group_tools, cues in _DOMAIN_TOOL_GROUPS:
            if group_tools & registered:
                keywords.update(cues)
        return frozenset(keywords)

    @staticmethod
    def _match_domain_tools(
        user_tokens: set[str],
        registered: set[str],
    ) -> set[str]:
        matched: set[str] = set()
        for group_tools, cues in _DOMAIN_TOOL_GROUPS:
            present = group_tools & registered
            if present and (user_tokens & cues):
                matched.update(present)
        return matched

    def select(
        self,
        user_input: str,
        route: IntentRoute | None,
        tools: Sequence[ToolDefinition],
    ) -> list[ToolDefinition] | None:
        if not tools:
            return None

        all_tools = list(tools)
        registered = {t.name for t in all_tools}
        normalized = normalize_text(user_input)
        user_tokens = set(normalized.split())
        has_memory_cue = bool(_MEMORY_CUE_RE.search(normalized))
        matched_domains = self._match_domain_tools(user_tokens, registered)

        if route is None or not route.is_confident:
            if matched_domains or has_memory_cue:
                focused = set(matched_domains)
                if "bash" in registered:
                    focused.add("bash")
                if has_memory_cue:
                    focused.update(_MEMORY_TOOL_NAMES & registered)
                selected = [t for t in all_tools if t.name in focused]
                if selected:
                    return selected
            return all_tools

        if route.intent == "charla":
            if has_memory_cue:
                memory_tools = [t for t in all_tools if t.name in _MEMORY_TOOL_NAMES]
                return memory_tools if memory_tools else all_tools
            if matched_domains:
                focused = set(matched_domains)
                if "bash" in registered:
                    focused.add("bash")
                return [t for t in all_tools if t.name in focused]
            if route.confidence < self._charla_prune_threshold:
                return all_tools
            if user_tokens & self._derive_tool_keywords(all_tools):
                return all_tools
            return None

        if route.intent in _INTENT_TOOL_ALLOWLIST:
            allowed = set(_INTENT_TOOL_ALLOWLIST[route.intent])
            if route.intent == "sys_desktop" and matched_domains:
                narrowed = allowed & matched_domains
                if narrowed:
                    allowed = narrowed
            if has_memory_cue:
                allowed.update(_MEMORY_TOOL_NAMES)
            selected = [t for t in all_tools if t.name in allowed]
            return selected or all_tools

        if route.intent == "terminal":
            if "bash" in registered:
                allowed = {"bash"} | matched_domains
                if has_memory_cue:
                    allowed.update(_MEMORY_TOOL_NAMES)
                return [t for t in all_tools if t.name in allowed]
            if not has_memory_cue:
                terminal_tools = [t for t in all_tools if t.name not in _MEMORY_TOOL_NAMES]
                return terminal_tools or None

        return all_tools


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
        self._last_route: IntentRoute | None = None
        self._turn_tool_listener: Callable[[ToolCall], None] | None = None
        self._history: list[Message] = []
        self.reset()

    def reset(self) -> None:
        self._history = []
        self._last_route = None
        if self._system_prompt.strip():
            self._history.append(Message(role="system", content=self._system_prompt))

    @property
    def last_route(self) -> IntentRoute | None:
        return self._last_route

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
        if len(prep.clauses) > 1:
            last_clause = prep.clauses[-1]
            if last_clause and last_clause != prep.normalized:
                if not route.is_confident or route.intent == "charla":
                    clause_route = self._router.route(last_clause)
                    if clause_route.is_confident and clause_route.intent != "charla":
                        route = clause_route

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

    def _with_runtime_context(
        self,
        profile_msg: Message | None,
        memory_msg: Message | None,
    ) -> list[Message]:
        messages = list(self._history)
        insert_idx = 1 if messages and messages[0].role == "system" else 0
        for extra_msg in (profile_msg, memory_msg):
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
        prep = preprocess_query(user_input)
        self._last_route = self._resolve_route(user_input, prep)

        self._compact_past_tool_messages()
        self._history.append(Message(role="user", content=user_input))

        if self._fast_path is not None:
            fast_reply = self._fast_path.try_handle(user_input, self._last_route)
            if fast_reply is not None:
                self._history.append(Message(role="model", content=fast_reply))
                self._trim_history()
                if on_token is not None:
                    on_token(fast_reply)
                return fast_reply

        self._trim_history()
        tool_defs = self._select_tools(user_input, self._last_route)
        memory_msg = self._retrieve_memory_message(user_input)

        for iteration in range(self._max_iterations):
            profile_msg = self._retrieve_profile_message()
            turn_messages = self._with_runtime_context(profile_msg, memory_msg)
            if on_token is not None and isinstance(self._provider, StreamingLLMProvider):
                response = self._provider.generate_stream(
                    turn_messages,
                    tools=tool_defs,
                    on_token=on_token,
                )
            else:
                response = self._provider.generate(turn_messages, tools=tool_defs)
                if on_token is not None and response.text and not response.tool_calls:
                    on_token(response.text)

            if not response.tool_calls:
                self._history.append(
                    Message(
                        role="model",
                        content=response.text,
                        raw_content=response.raw_content,
                    )
                )
                self._trim_history()
                return response.text or ""

            normalized_calls = [
                ToolCall(
                    name=tc.name,
                    arguments=tc.arguments,
                    call_id=tc.call_id or f"call_{iteration}_{idx}",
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
                else:
                    try:
                        result_content = tool.execute(**call.arguments)
                    except (TypeError, ValueError, OSError) as exc:
                        result_content = f"Error executing tool '{call.name}': {exc}"

                self._history.append(
                    Message(
                        role="tool",
                        name=call.name,
                        content=result_content,
                        tool_call_id=call.call_id,
                    )
                )

        self._trim_history()
        return "Execution stopped: Maximum iteration limit reached."
