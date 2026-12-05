from collections.abc import Callable
from datetime import datetime
from pathlib import Path
import re

from vaquita.core.fast_path import BaseFastPath
from vaquita.core.router import IntentRoute
from vaquita.core.text_prep import preprocess_query
from vaquita.infrastructure.math_eval import try_calculate as _try_calculate
from vaquita.infrastructure.system_probes import (
    read_battery_summary,
    read_cpu_temp,
    read_disk_summary,
    read_local_ip,
    read_ram_summary,
    read_uptime_summary,
)

_GREETING_RESPONSES: dict[str, str] = {
    "hola": "Hola. ¿En qué te ayudo?",
    "hola vaquita": "Hola. ¿Qué necesitás?",
    "buenas": "Buenas. ¿En qué te ayudo?",
    "buenos dias": "Buenos días. ¿En qué trabajamos?",
    "buenas tardes": "Buenas tardes. ¿Qué necesitás?",
    "buenas noches": "Buenas noches. ¿En qué te ayudo?",
    "todo bien": "Todo bien por acá. ¿Qué necesitás?",
    "como estas": "Bien y listo. ¿En qué te ayudo?",
    "que tal": "Todo en orden. ¿Qué hacemos?",
    "gracias": "De nada.",
    "muchas gracias": "De nada. Avisame si necesitás algo más.",
    "chau": "Hasta luego.",
    "hasta luego": "Hasta luego.",
    "nos vemos": "Nos vemos.",
}

_TIME_PATTERNS = re.compile(
    r"^(?:que hora es|dime la hora|decime la hora|hora actual|la hora|hora)$"
)
_DATE_PATTERNS = re.compile(
    r"^(?:que dia es(?: hoy)?|que fecha es(?: hoy)?|fecha actual|fecha de hoy|fecha)$"
)
_DATE_TEXT_PATTERNS = re.compile(
    r"^(?:(?:que dia|que fecha) es(?: hoy)? en (?:formato )?texto|fecha(?: actual| de hoy)? en (?:formato )?texto|que dia de la semana es(?: hoy)?)$"
)
_RAM_PATTERNS = re.compile(
    r"^(?:(?:dime|decime|mostrame|muestrame|dame|ver)\s+)?(?:uso de (?:la )?ram|cuanta ram(?: tengo| uso| hay)?|(?:la |mi )?memoria ram|(?:la |mi )?ram|estado de (?:la )?ram|que (?:uso de )?ram tengo(?: ahora)?)$"
)
_DISK_PATTERNS = re.compile(
    r"^(?:(?:dime|decime|mostrame|muestrame|dame|ver)\s+)?(?:espacio en disco|cuanto disco(?: tengo| queda| libre)?|uso de(?:l)? disco)$"
)
_UPTIME_PATTERNS = re.compile(
    r"^(?:uptime|carga del sistema|uso de cpu|cuanto tiempo lleva prendida)$"
)
_BATTERY_PATTERNS = re.compile(
    r"^(?:(?:dime|decime|mostrame|muestrame|dame|ver|cual es|que)\s+)?(?:(?:la |mi )?bateria(?: tengo| queda)?|nivel de (?:la )?bateria|cuanta bateria(?: tengo| queda)?|estado de (?:la )?bateria)$"
)
_IP_PATTERNS = re.compile(
    r"^(?:(?:dime|decime|mostrame|muestrame|dame|pasame|ver|cual es|que)\s+)?(?:(?:mi|la)\s+)?(?:direccion\s+)?ip(?:\s+(?:local|actual|tengo|del equipo|de la pc))?$"
)
_TEMP_PATTERNS = re.compile(
    r"^(?:(?:dime|decime|mostrame|muestrame|dame|ver|cual es|que)\s+)?(?:(?:la )?temperatura(?: de(?:l)? cpu| del sistema)?|temp(?:eratura)? cpu|cuanto calienta)$"
)
_MEDIA_PAUSE_RE = re.compile(
    r"^(?:pausa|pausar)(?:\s+(?:la\s+)?(?:musica|cancion|reproduccion|audio|video))?$"
)
_MEDIA_PLAY_RE = re.compile(
    r"^(?:reproduce|reproduci|reproducir|pon\s+play|dar\s+play)(?:\s+(?:la\s+)?(?:musica|cancion|reproduccion))?$"
)
_MEDIA_PLAY_PAUSE_RE = re.compile(
    r"^(?:play\s+pause|alterna(?:r)?\s+(?:la\s+)?reproduccion)$"
)
_MEDIA_NEXT_RE = re.compile(
    r"^(?:siguiente(?:\s+(?:cancion|tema|pista))?|pasa(?:r)?\s+(?:a\s+la\s+)?siguiente(?:\s+(?:cancion|tema))?|cambia(?:r)?\s+de\s+(?:cancion|tema))$"
)
_MEDIA_PREV_RE = re.compile(
    r"^(?:(?:cancion|tema|pista)\s+anterior|anterior\s+(?:cancion|tema)|volve(?:r)?\s+al\s+tema\s+anterior)$"
)
_MEDIA_MUTE_RE = re.compile(
    r"^(?:silencia|silenciar|mute|mutea|mutear|quita\s+el\s+mute|desilencia)(?:\s+(?:el\s+)?(?:audio|sonido|volumen|todo))?$"
)
_MEDIA_STATUS_RE = re.compile(
    r"^(?:que\s+(?:cancion|tema|musica)\s+(?:esta\s+sonando|suena)|estado\s+(?:de\s+la\s+)?(?:musica|reproduccion))$"
)
_MEDIA_VOL_UP_RE = re.compile(
    r"^(?:subi|sube|subir|aumenta|aumentar)\s+(?:el\s+)?volumen(?:\s+(?:en\s+)?(\d{1,2}))?$"
)
_MEDIA_VOL_DOWN_RE = re.compile(
    r"^(?:baja|bajar|disminui|reduci)\s+(?:el\s+)?volumen(?:\s+(?:en\s+)?(\d{1,2}))?$"
)
_MEDIA_VOL_SET_RE = re.compile(
    r"^(?:(?:pon|pone|poner|fija|fijar|deja|dejar)\s+(?:el\s+)?)?volumen\s+(?:al|en|a)\s+(\d{1,3})(?:\s*(?:%|por\s*ciento))?$"
)
_BRIGHTNESS_GET_RE = re.compile(
    r"^(?:(?:dime|decime|mostrame|muestrame|cual es|cuanto)\s+)?(?:el\s+)?brillo(?:\s+(?:actual|de la pantalla|tengo))?$"
)
_BRIGHTNESS_UP_RE = re.compile(
    r"^(?:subi|sube|subir|aumenta|aumentar)\s+(?:el\s+)?brillo(?:\s+de la pantalla)?(?:\s+(?:en\s+)?(\d{1,2}))?$"
)
_BRIGHTNESS_DOWN_RE = re.compile(
    r"^(?:baja|bajar|disminui|reduci)\s+(?:el\s+)?brillo(?:\s+de la pantalla)?(?:\s+(?:en\s+)?(\d{1,2}))?$"
)
_BRIGHTNESS_SET_RE = re.compile(
    r"^(?:(?:pon|pone|poner|fija|fijar|deja|dejar)\s+(?:el\s+)?)?brillo(?:\s+de la pantalla)?\s+(?:al|en|a)\s+(\d{1,3})(?:\s*(?:%|por\s*ciento))?$"
)
_CLIPBOARD_READ_RE = re.compile(
    r"^(?:(?:lee|leer|mostrame|muestrame|dime|decime|ver)\s+(?:lo que hay en |el )?portapapeles|que (?:hay|tengo) (?:en el portapapeles|copiado))$"
)
_CLIPBOARD_WRITE_QUOTED_RE = re.compile(
    r"^(?:copi[aá]|copiar|pon[eé]?|poner|guard[aá]|guardar)\s+(?:el\s+texto\s+)?(['\"])(.+?)\1\s+(?:al|en\s+el)\s+portapapeles[.!?]?$",
    re.IGNORECASE | re.DOTALL,
)
_CLIPBOARD_WRITE_COLON_RE = re.compile(
    r"^(?:copi[aá]|copiar)\s+(?:al|en\s+el)\s+portapapeles\s*:\s*(.+)$",
    re.IGNORECASE | re.DOTALL,
)
_SPOTIFY_NOW_PLAYING_RE = re.compile(
    r"^(?:que\s+(?:esta\s+sonando|suena)(?:\s+en\s+spotify)?|estado\s+de\s+spotify|spotify\s+status)$"
)
_SPOTIFY_DEVICES_RE = re.compile(
    r"^(?:(?:ver|lista|listar|mostrame|muestrame|cuales\s+son\s+los)\s+)?dispositivos\s+(?:de\s+)?spotify$"
)
_SPOTIFY_PAUSE_RE = re.compile(
    r"^(?:pausa|pausar)\s+(?:en\s+|el\s+|la\s+musica\s+en\s+)?spotify(?:\s+(?:en\s+(?:la\s+)?)?(tv|tele|televisor|smart\s+tv|pc))?$"
)
_SPOTIFY_PLAY_RE = re.compile(
    r"^(?:reproduce|reproduci|reproducir|pon\s+play\s+en|reanuda|reanudar)\s+spotify(?:\s+(?:en\s+(?:la\s+)?)?(tv|tele|televisor|smart\s+tv|pc))?$"
)
_SPOTIFY_NEXT_RE = re.compile(
    r"^(?:siguiente(?:\s+(?:cancion|tema))?\s+en\s+spotify|pasa\s+de\s+tema\s+en\s+spotify)$"
)
_SPOTIFY_PREV_RE = re.compile(
    r"^(?:(?:cancion|tema)\s+anterior\s+en\s+spotify|anterior\s+en\s+spotify)$"
)

_WEEKDAYS_ES = (
    "lunes",
    "martes",
    "miércoles",
    "jueves",
    "viernes",
    "sábado",
    "domingo",
)
_MONTHS_ES = (
    "",
    "enero",
    "febrero",
    "marzo",
    "abril",
    "mayo",
    "junio",
    "julio",
    "agosto",
    "septiembre",
    "octubre",
    "noviembre",
    "diciembre",
)

_EXPLANATORY_WORDS = frozenset(
    {
        "explicame",
        "explica",
        "explicar",
        "significa",
        "definicion",
        "diferencia",
        "liberar",
        "libero",
        "optimizar",
        "mejorar",
        "reducir",
        "solucionar",
        "arreglar",
        "instalar",
        "explain",
        "meaning",
        "tutorial",
    }
)
_EXPLANATORY_PHRASES = (
    "que es ",
    "para que sirve",
    "como funciona",
    "como puedo ",
    "por que ",
    "what is ",
    "how does ",
    "how to ",
)
_IP_EXCLUDED_WORDS = frozenset(
    {
        "publica",
        "externa",
        "router",
        "gateway",
        "dns",
        "cambiar",
        "cambio",
        "configurar",
        "asignar",
        "ping",
        "servidor",
    }
) | _EXPLANATORY_WORDS


def _format_date_text(now: datetime) -> str:
    weekday = _WEEKDAYS_ES[now.weekday()]
    month = _MONTHS_ES[now.month]
    return f"Hoy es {weekday} {now.day} de {month} de {now.year}."


def _read_ram_summary() -> str | None:
    return read_ram_summary(path_cls=Path)


def _read_disk_summary() -> str:
    return read_disk_summary()


def _read_uptime_summary() -> str | None:
    return read_uptime_summary(path_cls=Path)


def _read_battery_summary() -> str:
    return read_battery_summary(path_cls=Path)


def _read_local_ip() -> str:
    return read_local_ip()


def _read_cpu_temp() -> str | None:
    return read_cpu_temp(path_cls=Path)


def _is_explanatory_query(normalized: str, words: list[str]) -> bool:
    if any(word in _EXPLANATORY_WORDS for word in words):
        return True
    return any(phrase in normalized for phrase in _EXPLANATORY_PHRASES)


def _is_local_ip_query(normalized: str) -> bool:
    if _IP_PATTERNS.match(normalized):
        return True
    words = normalized.split()
    if len(words) > 8 or any(word in _IP_EXCLUDED_WORDS for word in words):
        return False
    return any(phrase in normalized for phrase in ("mi ip", "ip local", "direccion ip"))


MediaHandler = Callable[[str, int | None], str]
ClipboardHandler = Callable[[str, str | None], str]
SpotifyHandler = Callable[[str, str | None], str]


def _parse_spotify_command(normalized: str) -> tuple[str, str | None] | None:
    if _SPOTIFY_DEVICES_RE.match(normalized):
        return ("devices", None)
    if "spotify" in normalized and _SPOTIFY_NOW_PLAYING_RE.match(normalized):
        return ("now_playing", None)
    pause_match = _SPOTIFY_PAUSE_RE.match(normalized)
    if pause_match:
        return ("pause", pause_match.group(1))
    play_match = _SPOTIFY_PLAY_RE.match(normalized)
    if play_match:
        return ("play", play_match.group(1))
    if _SPOTIFY_NEXT_RE.match(normalized):
        return ("next", None)
    if _SPOTIFY_PREV_RE.match(normalized):
        return ("previous", None)
    return None


def _parse_media_command(normalized: str) -> tuple[str, int | None] | None:
    if _MEDIA_PAUSE_RE.match(normalized):
        return ("pause", None)
    if _MEDIA_PLAY_RE.match(normalized):
        return ("play", None)
    if _MEDIA_PLAY_PAUSE_RE.match(normalized):
        return ("play_pause", None)
    if _MEDIA_NEXT_RE.match(normalized):
        return ("next", None)
    if _MEDIA_PREV_RE.match(normalized):
        return ("previous", None)
    if _MEDIA_MUTE_RE.match(normalized):
        return ("mute_toggle", None)
    if _MEDIA_STATUS_RE.match(normalized):
        return ("status", None)

    up_match = _MEDIA_VOL_UP_RE.match(normalized)
    if up_match:
        return ("volume_up", int(up_match.group(1)) if up_match.group(1) else None)

    down_match = _MEDIA_VOL_DOWN_RE.match(normalized)
    if down_match:
        return ("volume_down", int(down_match.group(1)) if down_match.group(1) else None)

    set_match = _MEDIA_VOL_SET_RE.match(normalized)
    if set_match:
        return ("volume_set", int(set_match.group(1)))

    return None


def _parse_brightness_command(normalized: str) -> tuple[str, int | None] | None:
    if _BRIGHTNESS_GET_RE.match(normalized):
        return ("get", None)

    up_match = _BRIGHTNESS_UP_RE.match(normalized)
    if up_match:
        return ("up", int(up_match.group(1)) if up_match.group(1) else None)

    down_match = _BRIGHTNESS_DOWN_RE.match(normalized)
    if down_match:
        return ("down", int(down_match.group(1)) if down_match.group(1) else None)

    set_match = _BRIGHTNESS_SET_RE.match(normalized)
    if set_match:
        return ("set", int(set_match.group(1)))

    return None


class LocalFastPath(BaseFastPath):
    """Deterministic sub-millisecond handler for routed intents, exact patterns, and AST math."""

    def __init__(
        self,
        media_handler: MediaHandler | None = None,
        brightness_handler: MediaHandler | None = None,
        clipboard_handler: ClipboardHandler | None = None,
        spotify_handler: SpotifyHandler | None = None,
    ) -> None:
        self._media_handler = media_handler
        self._brightness_handler = brightness_handler
        self._clipboard_handler = clipboard_handler
        self._spotify_handler = spotify_handler

    def _try_spotify(self, normalized: str) -> str | None:
        if self._spotify_handler is None:
            return None
        parsed = _parse_spotify_command(normalized)
        if parsed is None:
            return None
        action, device = parsed
        return self._spotify_handler(action, device)

    def _try_media(self, normalized: str) -> str | None:
        if self._media_handler is None:
            return None
        parsed = _parse_media_command(normalized)
        if parsed is None:
            return None
        action, value = parsed
        return self._media_handler(action, value)

    def _try_brightness(self, normalized: str) -> str | None:
        if self._brightness_handler is None:
            return None
        parsed = _parse_brightness_command(normalized)
        if parsed is None:
            return None
        action, value = parsed
        return self._brightness_handler(action, value)

    def _try_clipboard(self, normalized: str) -> str | None:
        if self._clipboard_handler is None:
            return None
        if _CLIPBOARD_READ_RE.match(normalized):
            return self._clipboard_handler("read", None)
        return None

    def _try_clipboard_write(self, raw_input: str) -> str | None:
        if self._clipboard_handler is None:
            return None
        stripped = raw_input.strip()
        quoted_match = _CLIPBOARD_WRITE_QUOTED_RE.match(stripped)
        if quoted_match:
            return self._clipboard_handler("write", quoted_match.group(2))
        colon_match = _CLIPBOARD_WRITE_COLON_RE.match(stripped)
        if colon_match:
            text = colon_match.group(1).strip()
            if text:
                return self._clipboard_handler("write", text)
        return None

    def _try_handle_route(
        self,
        normalized: str,
        route: IntentRoute | None,
    ) -> str | None:
        if route is None or not route.is_confident:
            return None

        words = normalized.split()
        if route.intent.startswith("sys_") and _is_explanatory_query(normalized, words):
            return None

        if route.intent == "sys_ip":
            if any(word in _IP_EXCLUDED_WORDS for word in words):
                return None
            return _read_local_ip()
        if route.intent == "sys_ram":
            return _read_ram_summary()
        if route.intent == "sys_disk":
            return _read_disk_summary()
        if route.intent == "sys_battery":
            return _read_battery_summary()
        if route.intent == "sys_temp":
            return _read_cpu_temp()
        if route.intent == "sys_time":
            return f"Son las {datetime.now().strftime('%H:%M')}."
        if route.intent == "sys_date":
            if "texto" in words:
                return _format_date_text(datetime.now())
            return f"Hoy es {datetime.now().strftime('%Y-%m-%d')}."
        if route.intent == "sys_uptime":
            return _read_uptime_summary()
        if route.intent == "sys_media":
            return self._try_spotify(normalized) or self._try_media(normalized)
        return None

    def _match_patterns(self, normalized: str) -> str | None:
        if _TIME_PATTERNS.match(normalized):
            return f"Son las {datetime.now().strftime('%H:%M')}."

        if _DATE_PATTERNS.match(normalized):
            return f"Hoy es {datetime.now().strftime('%Y-%m-%d')}."

        if _DATE_TEXT_PATTERNS.match(normalized):
            return _format_date_text(datetime.now())

        if _RAM_PATTERNS.match(normalized):
            return _read_ram_summary()

        if _DISK_PATTERNS.match(normalized):
            return _read_disk_summary()

        if _UPTIME_PATTERNS.match(normalized):
            return _read_uptime_summary()

        if _BATTERY_PATTERNS.match(normalized):
            return _read_battery_summary()

        if _is_local_ip_query(normalized):
            return _read_local_ip()

        if _TEMP_PATTERNS.match(normalized):
            return _read_cpu_temp()

        spotify_reply = self._try_spotify(normalized)
        if spotify_reply is not None:
            return spotify_reply

        media_reply = self._try_media(normalized)
        if media_reply is not None:
            return media_reply

        brightness_reply = self._try_brightness(normalized)
        if brightness_reply is not None:
            return brightness_reply

        return self._try_clipboard(normalized)

    def try_handle(
        self,
        user_input: str,
        route: IntentRoute | None = None,
    ) -> str | None:
        prep = preprocess_query(user_input)
        if not prep.normalized:
            return None

        if prep.normalized in _GREETING_RESPONSES:
            return _GREETING_RESPONSES[prep.normalized]

        clipboard_write = self._try_clipboard_write(user_input)
        if clipboard_write is not None:
            return clipboard_write

        routed = self._try_handle_route(prep.normalized, route)
        if routed is not None:
            return routed

        candidates = [prep.normalized]
        for clause in reversed(prep.clauses):
            if clause not in candidates:
                candidates.append(clause)

        for candidate in candidates:
            matched = self._match_patterns(candidate)
            if matched is not None:
                return matched

        calc_reply = _try_calculate(user_input)
        if calc_reply is not None:
            return calc_reply

        for raw_clause in reversed(re.split(r"[?!,;¿¡]+", user_input)):
            clause = raw_clause.strip()
            if clause and clause != user_input.strip():
                calc_reply = _try_calculate(clause)
                if calc_reply is not None:
                    return calc_reply

        return None
