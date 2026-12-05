from pathlib import Path
import shutil
import socket

_BATTERY_STATUS_ES = {
    "Charging": "cargando",
    "Discharging": "descargando",
    "Full": "completa",
    "Not charging": "conectada",
}


def read_ram_summary(*, path_cls: type[Path] = Path) -> str | None:
    meminfo = path_cls("/proc/meminfo")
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


def read_disk_summary() -> str:
    usage = shutil.disk_usage("/")
    total_gb = usage.total / (1024**3)
    used_gb = usage.used / (1024**3)
    free_gb = usage.free / (1024**3)
    pct = (usage.used / usage.total) * 100.0 if usage.total else 0.0
    return f"Disco (/): {used_gb:.1f} / {total_gb:.1f} GiB usados ({pct:.0f}%), libre: {free_gb:.1f} GiB."


def read_uptime_summary(*, path_cls: type[Path] = Path) -> str | None:
    uptime_path = path_cls("/proc/uptime")
    load_path = path_cls("/proc/loadavg")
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


def read_battery_summary(*, path_cls: type[Path] = Path) -> str:
    power_dir = path_cls("/sys/class/power_supply")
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


def read_local_ip() -> str:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect(("8.8.8.8", 80))
            ip_addr = str(sock.getsockname()[0])
            return f"IP local: {ip_addr}."
    except OSError:
        return "Sin conexión de red local."


def read_hwmon_cpu_temp(*, path_cls: type[Path] = Path) -> tuple[str, float] | None:
    hwmon_dir = path_cls("/sys/class/hwmon")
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


def read_cpu_temp(*, path_cls: type[Path] = Path) -> str | None:
    thermal_dir = path_cls("/sys/class/thermal")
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

    chosen = preferred or read_hwmon_cpu_temp(path_cls=path_cls) or fallback
    if chosen is None:
        return None
    return f"Temperatura CPU ({chosen[0]}): {chosen[1]:.1f}°C."
