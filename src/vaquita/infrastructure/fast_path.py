import ast
from collections.abc import Callable
from datetime import datetime
import operator
from pathlib import Path
import re
import shutil
import socket
import unicodedata

from vaquita.core.fast_path import BaseFastPath
from vaquita.core.router import IntentRoute
from vaquita.core.text_prep import preprocess_query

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
_CALC_PREFIX = re.compile(
    r"^(?:cuanto es|calcula|calcular|resuelve|resultado de)\s+",
    re.IGNORECASE,
)
_MATH_EXPR = re.compile(r"^[0-9\s+\-*/().%]+$")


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


def _format_date_text(now: datetime) -> str:
    weekday = _WEEKDAYS_ES[now.weekday()]
    month = _MONTHS_ES[now.month]
    return f"Hoy es {weekday} {now.day} de {month} de {now.year}."


def _read_ram_summary() -> str | None:
    meminfo = Path("/proc/meminfo")
    if not meminfo.is_file():
        return None

    values: dict[str, int] = {}
    for line in meminfo.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0].endswith(":"):
            key = parts[0][:-1]
            try:
                values[key] = int(parts[1])
            except ValueError:
                continue

    total_kb = values.get("MemTotal")
    avail_kb = values.get("MemAvailable")
    if not total_kb or avail_kb is None:
        return None

    used_kb = max(0, total_kb - avail_kb)
    total_gb = total_kb / (1024 * 1024)
    used_gb = used_kb / (1024 * 1024)
    avail_gb = avail_kb / (1024 * 1024)
    pct = (used_kb / total_kb) * 100.0
    return f"RAM en uso: {used_gb:.2f} / {total_gb:.2f} GiB ({pct:.0f}%), libre: {avail_gb:.2f} GiB."


def _read_disk_summary() -> str:
    usage = shutil.disk_usage("/")
    total_gb = usage.total / (1024**3)
    used_gb = usage.used / (1024**3)
    free_gb = usage.free / (1024**3)
    pct = (usage.used / usage.total) * 100.0 if usage.total else 0.0
    return f"Disco (/): {used_gb:.1f} / {total_gb:.1f} GiB usados ({pct:.0f}%), libre: {free_gb:.1f} GiB."


def _read_uptime_summary() -> str | None:
    uptime_path = Path("/proc/uptime")
    load_path = Path("/proc/loadavg")
    if not uptime_path.is_file():
        return None

    seconds = float(uptime_path.read_text(encoding="utf-8").split()[0])
    hours, rem = divmod(int(seconds), 3600)
    minutes = rem // 60
    load_info = ""
    if load_path.is_file():
        loads = load_path.read_text(encoding="utf-8").split()[:3]
        load_info = f" | Load avg: {', '.join(loads)}"
    return f"Uptime: {hours}h {minutes}m{load_info}."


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
        "explicame",
        "explica",
        "significa",
    }
)


def _is_local_ip_query(normalized: str) -> bool:
    if _IP_PATTERNS.match(normalized):
        return True
    words = normalized.split()
    if len(words) > 8 or any(word in _IP_EXCLUDED_WORDS for word in words):
        return False
    return any(phrase in normalized for phrase in ("mi ip", "ip local", "direccion ip"))


_BATTERY_STATUS_ES = {
    "Charging": "cargando",
    "Discharging": "descargando",
    "Full": "completa",
    "Not charging": "conectada",
}


def _read_battery_summary() -> str:
    power_dir = Path("/sys/class/power_supply")
    if not power_dir.is_dir():
        return "No se detectó batería en el sistema."

    batteries = sorted(power_dir.glob("BAT*"))
    if not batteries:
        return "No se detectó batería en el sistema."

    bat = batteries[0]
    cap_path = bat / "capacity"
    if not cap_path.is_file():
        return "No se pudo leer el nivel de batería."

    capacity = cap_path.read_text(encoding="utf-8").strip()
    status_path = bat / "status"
    status_raw = status_path.read_text(encoding="utf-8").strip() if status_path.is_file() else ""
    status_es = _BATTERY_STATUS_ES.get(status_raw, status_raw.lower())
    suffix = f" ({status_es})" if status_es else ""
    return f"Batería: {capacity}%{suffix}."


def _read_local_ip() -> str:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect(("8.8.8.8", 80))
            ip_addr = str(sock.getsockname()[0])
            return f"IP local: {ip_addr}."
    except OSError:
        return "Sin conexión de red local."


def _read_hwmon_cpu_temp() -> tuple[str, float] | None:
    hwmon_dir = Path("/sys/class/hwmon")
    if not hwmon_dir.is_dir():
        return None

    preferred_names = ("k10temp", "coretemp", "zenpower", "cpu_thermal")
    fallback: tuple[str, float] | None = None
    for device in sorted(hwmon_dir.glob("hwmon*")):
        name_file = device / "name"
        if not name_file.is_file():
            continue
        try:
            sensor_name = name_file.read_text(encoding="utf-8").strip()
        except OSError:
            continue
        temp_file = device / "temp1_input"
        if not temp_file.is_file():
            continue
        try:
            temp_c = int(temp_file.read_text(encoding="utf-8").strip()) / 1000.0
        except (ValueError, OSError):
            continue
        if not (0.0 < temp_c < 130.0):
            continue
        if sensor_name in preferred_names:
            return (sensor_name, temp_c)
        if fallback is None:
            fallback = (sensor_name, temp_c)
    return fallback


def _read_cpu_temp() -> str | None:
    thermal_dir = Path("/sys/class/thermal")
    preferred: tuple[str, float] | None = None
    fallback: tuple[str, float] | None = None
    if thermal_dir.is_dir():
        for zone in sorted(thermal_dir.glob("thermal_zone*")):
            temp_file = zone / "temp"
            if not temp_file.is_file():
                continue
            try:
                temp_c = int(temp_file.read_text(encoding="utf-8").strip()) / 1000.0
            except (ValueError, OSError):
                continue
            if not (0.0 < temp_c < 130.0):
                continue
            type_file = zone / "type"
            zone_type = type_file.read_text(encoding="utf-8").strip() if type_file.is_file() else zone.name
            if zone_type in ("x86_pkg_temp", "TCPU", "acpitz"):
                preferred = (zone_type, temp_c)
                break
            if fallback is None:
                fallback = (zone_type, temp_c)

    chosen = preferred or _read_hwmon_cpu_temp() or fallback
    if chosen is None:
        return None
    return f"Temperatura CPU ({chosen[0]}): {chosen[1]:.1f}°C."


_BIN_OPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _eval_math_node(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_math_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return float(_UNARY_OPS[type(node.op)](_eval_math_node(node.operand)))
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        left = _eval_math_node(node.left)
        right = _eval_math_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError("Exponent too large")
        return float(_BIN_OPS[type(node.op)](left, right))
    raise ValueError("Unsupported expression")


def _try_calculate(user_input: str) -> str | None:
    stripped = user_input.strip().lstrip("¿").rstrip("?").strip()
    decomposed = unicodedata.normalize("NFD", stripped)
    plain = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    expr = _CALC_PREFIX.sub("", plain).strip()
    if not expr or not _MATH_EXPR.match(expr):
        return None
    if not any(op in expr for op in ("+", "-", "*", "/", "%")):
        return None
    try:
        tree = ast.parse(expr, mode="eval")
        value = _eval_math_node(tree)
    except (SyntaxError, ValueError, ZeroDivisionError, OverflowError):
        return None

    if value.is_integer():
        return f"Resultado: {int(value)}."
    return f"Resultado: {value:.6g}."


MediaHandler = Callable[[str, int | None], str]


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


ClipboardHandler = Callable[[str, str | None], str]


class LocalFastPath(BaseFastPath):
    """Deterministic sub-millisecond handler for routed intents, exact patterns, and AST math."""

    def __init__(
        self,
        media_handler: MediaHandler | None = None,
        brightness_handler: MediaHandler | None = None,
        clipboard_handler: ClipboardHandler | None = None,
    ) -> None:
        self._media_handler = media_handler
        self._brightness_handler = brightness_handler
        self._clipboard_handler = clipboard_handler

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
            return self._try_media(normalized)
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
