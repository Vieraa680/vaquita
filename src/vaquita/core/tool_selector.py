from collections.abc import Sequence
import re
from typing import Protocol, runtime_checkable

from vaquita.core.providers import ToolDefinition
from vaquita.core.router import IntentRoute
from vaquita.core.text_prep import normalize_text

_MEMORY_CUE_RE = re.compile(
    r"\b(?:recuerda|recorda|recordar|acordate|acordar|olvides|memoria|guarda|me llamo|prefiero|soy|remember|prefer|memory)\b"
)
_MEMORY_TOOL_NAMES = frozenset({"remember_fact", "save_episode", "recall_memory"})
_REMINDER_TOOL_NAMES = frozenset({"set_reminder", "list_reminders", "cancel_reminder"})
_MEDIA_TOOL_NAMES = frozenset({"media_control", "spotify_control"})
_DOMOTICA_TOOL_NAMES = frozenset({"spotify_control", "android_tv_control"})
_FILE_TOOL_NAMES = frozenset({"read_file", "search_files", "write_file", "edit_file", "bash"})
_DESKTOP_TOOL_NAMES = frozenset({"clipboard", "open_target", "brightness_control"})
_INTENT_TOOL_ALLOWLIST: dict[str, frozenset[str]] = {
    "agenda": _REMINDER_TOOL_NAMES,
    "domotica": _DOMOTICA_TOOL_NAMES,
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
                "music",
                "song",
                "pause",
                "play",
                "next",
                "previous",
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
                "alarm",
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
                "read",
                "search",
                "edit",
                "write",
            }
        ),
    ),
    (
        frozenset({"clipboard"}),
        frozenset({"portapapeles", "clipboard", "copiado", "copia", "copiar", "pegar", "pegado", "copy", "paste"}),
    ),
    (
        frozenset({"open_target"}),
        frozenset({"abri", "abrir", "abre", "navegador", "enlace", "link", "url", "web", "browser", "open"}),
    ),
    (
        frozenset({"brightness_control"}),
        frozenset({"brillo", "pantalla", "luminosidad", "backlight", "brightness"}),
    ),
    (
        frozenset({"spotify_control"}),
        frozenset(
            {
                "spotify",
                "playlist",
                "artista",
                "album",
                "cola",
                "queue",
                "dispositivos",
                "devices",
                "transfer",
                "transfiere",
                "pasa",
            }
        ),
    ),
    (
        frozenset({"android_tv_control"}),
        frozenset(
            {
                "tv",
                "tele",
                "televisor",
                "smart",
                "chromecast",
                "youtube",
                "netflix",
                "stremio",
                "twitch",
                "apaga",
                "apagar",
                "prende",
                "prender",
                "enciende",
                "encender",
                "desperta",
            }
        ),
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
        "linux",
        "local",
        "system",
        "host",
        "user",
        "text",
        "time",
        "default",
        "output",
        "path",
        "action",
        "actions",
        "control",
        "command",
        "execute",
        "retrieve",
        "using",
        "without",
        "existing",
        "optional",
        "exact",
        "valid",
        "status",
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

    def __init__(
        self,
        charla_prune_threshold: float = 0.75,
        extra_intent_allowlist: dict[str, frozenset[str]] | None = None,
        extra_domain_groups: Sequence[tuple[frozenset[str], frozenset[str]]] = (),
    ) -> None:
        self._charla_prune_threshold = charla_prune_threshold
        self._intent_allowlist = dict(_INTENT_TOOL_ALLOWLIST)
        if extra_intent_allowlist:
            self._intent_allowlist.update(extra_intent_allowlist)
        self._domain_groups = tuple(_DOMAIN_TOOL_GROUPS) + tuple(extra_domain_groups)
        self._keyword_cache: dict[tuple[tuple[str, str], ...], frozenset[str]] = {}

    def _derive_tool_keywords(self, tools: Sequence[ToolDefinition]) -> frozenset[str]:
        cache_key = tuple((t.name, t.description) for t in tools)
        cached = self._keyword_cache.get(cache_key)
        if cached is not None:
            return cached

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
        for group_tools, cues in self._domain_groups:
            if group_tools & registered:
                keywords.update(cues)
        result = frozenset(keywords)
        if len(self._keyword_cache) > 16:
            self._keyword_cache.clear()
        self._keyword_cache[cache_key] = result
        return result

    def _match_domain_tools(
        self,
        user_tokens: set[str],
        registered: set[str],
    ) -> set[str]:
        matched: set[str] = set()
        for group_tools, cues in self._domain_groups:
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

        if route.intent in self._intent_allowlist:
            allowed = set(self._intent_allowlist[route.intent])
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
