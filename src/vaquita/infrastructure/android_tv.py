from collections.abc import Callable
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import time

from vaquita.core.domotica import BaseTVController, TVControlError, TVStatus
from vaquita.infrastructure.fs import atomic_write_text
from vaquita.infrastructure.process import find_binary, run_argv

DEFAULT_TV_CACHE_PATH = Path.home() / ".config" / "vaquita" / "android_tv.json"

ANDROID_TV_APPS: dict[str, str] = {
    "spotify": "com.spotify.tv.android",
    "youtube": "com.google.android.youtube.tv",
    "netflix": "com.netflix.ninja",
    "prime": "com.amazon.amazonvideo.livingroom",
    "prime video": "com.amazon.amazonvideo.livingroom",
    "disney": "com.disney.disneyplus",
    "disney+": "com.disney.disneyplus",
    "twitch": "tv.twitch.android.app",
    "stremio": "com.stremio.one",
    "plex": "com.plexapp.android",
    "kodi": "org.xbmc.kodi",
    "max": "com.wbd.stream",
    "crunchyroll": "com.crunchyroll.crunchyroid",
}

_HOST_RE = re.compile(r"^[a-zA-Z0-9._-]+(?::\d{1,5})?$")
_MAC_RE = re.compile(r"^(?:[0-9a-fA-F]{2}[:\-]){5}[0-9a-fA-F]{2}$")
_PACKAGE_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9_]*(?:\.[a-zA-Z0-9_]+)+$")
_WAKEFULNESS_RE = re.compile(r"mWakefulness=(\w+)")
_FOCUSED_APP_RE = re.compile(r"mCurrentFocus=Window\{[^}]*\s+([a-zA-Z0-9_.]+)/")

_KEY_HOME = "3"
_KEY_BACK = "4"
_KEY_VOLUME_UP = "24"
_KEY_VOLUME_DOWN = "25"
_KEY_MEDIA_PLAY_PAUSE = "85"
_KEY_VOLUME_MUTE = "164"
_KEY_SLEEP = "223"
_KEY_WAKEUP = "224"


def normalize_tv_host(raw_host: str) -> str:
    cleaned = raw_host.strip()
    if cleaned.lower() == "auto":
        return "auto"
    if not cleaned or not _HOST_RE.match(cleaned):
        raise TVControlError(
            f"Invalid Android TV host '{raw_host}'. Expected '<ip>', '<ip>:5555', or 'auto'."
        )
    if ":" not in cleaned:
        return f"{cleaned}:5555"
    return cleaned


def _parse_adb_mdns_services(output: str) -> list[str]:
    tls_hosts: list[str] = []
    tcp_hosts: list[str] = []
    for line in output.splitlines():
        parts = line.split()
        if len(parts) < 3:
            continue
        service = parts[1].strip().lower()
        endpoint = parts[2].strip()
        if not _HOST_RE.match(endpoint) or ":" not in endpoint:
            continue
        if "_adb-tls-connect." in service and endpoint not in tls_hosts:
            tls_hosts.append(endpoint)
        elif "_adb." in service and endpoint not in tcp_hosts:
            tcp_hosts.append(endpoint)
    return tcp_hosts + [h for h in tls_hosts if h not in tcp_hosts]


def discover_android_tv_hosts(*, timeout: float = 2.5) -> list[str]:
    """Discover Android TV ADB endpoints on the current LAN via adb devices, adb mdns, or Avahi."""
    discovered: list[str] = []

    adb_bin = find_binary("adb")
    if adb_bin is not None:
        try:
            code, out, _ = run_argv([adb_bin, "devices"], timeout=timeout)
            if code == 0:
                for line in out.splitlines()[1:]:
                    parts = line.split()
                    if len(parts) >= 2 and parts[1] == "device" and ":" in parts[0]:
                        if _HOST_RE.match(parts[0]) and parts[0] not in discovered:
                            discovered.append(parts[0])
        except (OSError, subprocess.TimeoutExpired):
            pass

        try:
            code, out, _ = run_argv([adb_bin, "mdns", "services"], timeout=timeout)
            if code == 0:
                for endpoint in _parse_adb_mdns_services(out):
                    if endpoint not in discovered:
                        discovered.append(endpoint)
        except (OSError, subprocess.TimeoutExpired):
            pass

    if discovered:
        return discovered

    avahi_bin = find_binary("avahi-browse")
    if avahi_bin is not None:
        for service in ("_adb._tcp", "_adb-tls-connect._tcp", "_androidtvremote2._tcp"):
            try:
                code, out, _ = run_argv([avahi_bin, "-rtpk", service], timeout=timeout)
                if code != 0:
                    continue
                for line in out.splitlines():
                    if not line.startswith("=;"):
                        continue
                    fields = line.split(";")
                    if len(fields) >= 9:
                        ip_addr = fields[7].strip()
                        port = fields[8].strip() if service.startswith("_adb") else "5555"
                        if ip_addr and ":" not in ip_addr and port.isdigit():
                            candidate = f"{ip_addr}:{port}"
                            if _HOST_RE.match(candidate) and candidate not in discovered:
                                discovered.append(candidate)
            except (OSError, subprocess.TimeoutExpired):
                continue

    return discovered


def normalize_mac(raw_mac: str) -> str:
    cleaned = raw_mac.strip()
    if not _MAC_RE.match(cleaned):
        raise TVControlError(f"Invalid MAC address '{raw_mac}'. Expected 'AA:BB:CC:DD:EE:FF'.")
    return cleaned.replace("-", ":").lower()


def lookup_mac_from_arp(ip_addr: str, *, timeout: float = 2.0) -> str | None:
    clean_ip = ip_addr.strip()
    if not clean_ip:
        return None

    arp_file = Path("/proc/net/arp")
    if arp_file.is_file():
        try:
            for line in arp_file.read_text(encoding="utf-8").splitlines()[1:]:
                parts = line.split()
                if len(parts) >= 4 and parts[0] == clean_ip and _MAC_RE.match(parts[3]):
                    if parts[3] != "00:00:00:00:00:00":
                        return parts[3].lower()
        except OSError:
            pass

    ip_bin = find_binary("ip")
    if ip_bin is not None:
        try:
            code, out, _ = run_argv([ip_bin, "neigh", "show", clean_ip], timeout=timeout)
            if code == 0:
                tokens = out.split()
                for idx, tok in enumerate(tokens):
                    if tok == "lladdr" and idx + 1 < len(tokens) and _MAC_RE.match(tokens[idx + 1]):
                        return tokens[idx + 1].lower()
        except (OSError, subprocess.TimeoutExpired):
            pass

    return None


def send_wol_packet(mac_address: str, *, target_ip: str | None = None) -> None:
    normalized = normalize_mac(mac_address)
    mac_bytes = bytes.fromhex(normalized.replace(":", ""))
    packet = b"\xff" * 6 + mac_bytes * 16

    destinations: list[str] = ["255.255.255.255"]
    if target_ip:
        octets = target_ip.strip().split(".")
        if len(octets) == 4 and all(o.isdigit() for o in octets):
            subnet_broadcast = f"{octets[0]}.{octets[1]}.{octets[2]}.255"
            if subnet_broadcast not in destinations:
                destinations.append(subnet_broadcast)
            if target_ip not in destinations:
                destinations.append(target_ip)

    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
            for addr in destinations:
                for port in (9, 7):
                    try:
                        sock.sendto(packet, (addr, port))
                    except OSError:
                        continue
    except OSError as exc:
        raise TVControlError(f"Failed to send Wake-on-LAN packet to {normalized}: {exc}") from exc


def resolve_tv_app_package(app: str) -> str:
    cleaned = app.strip()
    if not cleaned:
        raise TVControlError("App name or package must not be empty.")
    alias = ANDROID_TV_APPS.get(cleaned.lower())
    if alias is not None:
        return alias
    if _PACKAGE_RE.match(cleaned):
        return cleaned
    supported = ", ".join(sorted(ANDROID_TV_APPS))
    raise TVControlError(
        f"Unknown Android TV app '{app}'. Known aliases: {supported} (or pass a valid Android package name)."
    )


class AndroidTVController(BaseTVController):
    """Android TV / Google TV controller backed by network ADB without shell execution."""

    def __init__(
        self,
        host: str | None = None,
        *,
        mac_address: str | None = None,
        cache_path: Path | str | None = None,
        timeout: float = 5.0,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        raw = host if host is not None else os.getenv("VAQUITA_ANDROID_TV_HOST", "")
        self._configured_host = normalize_tv_host(raw)
        self.host = self._configured_host
        raw_mac = mac_address if mac_address is not None else os.getenv("VAQUITA_ANDROID_TV_MAC", "")
        self._configured_mac: str | None = normalize_mac(raw_mac) if raw_mac and raw_mac.strip() else None
        self._cache_path = Path(cache_path) if cache_path is not None else DEFAULT_TV_CACHE_PATH
        self.timeout = max(1.0, timeout)
        self._sleep_fn = sleep_fn

    def _load_cached_info(self) -> tuple[str | None, str | None]:
        if not self._cache_path.is_file():
            return None, None
        try:
            raw = json.loads(self._cache_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None, None
        if not isinstance(raw, dict):
            return None, None
        cached_host = str(raw.get("host", "")).strip() or None
        cached_mac = str(raw.get("mac", "")).strip() or None
        if cached_host and not _HOST_RE.match(cached_host):
            cached_host = None
        if cached_mac and not _MAC_RE.match(cached_mac):
            cached_mac = None
        return cached_host, cached_mac

    def _remember_endpoint(self, target: str) -> None:
        ip_part = target.split(":", 1)[0]
        mac = self._configured_mac or lookup_mac_from_arp(ip_part, timeout=min(2.0, self.timeout))
        prev_host, prev_mac = self._load_cached_info()
        resolved_mac = mac or prev_mac
        if target == prev_host and resolved_mac == prev_mac:
            return
        payload = {"host": target, "mac": resolved_mac or ""}
        try:
            atomic_write_text(self._cache_path, json.dumps(payload, indent=2), mode=0o600)
        except OSError:
            return

    def _resolve_candidates(self) -> list[str]:
        if self._configured_host != "auto":
            return [self._configured_host]
        hosts = discover_android_tv_hosts(timeout=min(2.5, self.timeout))
        cached_host, _ = self._load_cached_info()
        if cached_host and cached_host not in hosts:
            hosts.append(cached_host)
        if not hosts:
            raise TVControlError(
                "No Android TV found on the current local network (enable Wireless/Network Debugging on the TV)."
            )
        return hosts

    def _ensure_adb(self) -> str:
        adb_bin = find_binary("adb")
        if adb_bin is None:
            raise TVControlError("'adb' is not installed on this system (install android-tools).")
        return adb_bin

    def _run_adb(self, args: list[str]) -> str:
        adb_bin = self._ensure_adb()
        try:
            code, out, err = run_argv([adb_bin, *args], timeout=self.timeout)
        except subprocess.TimeoutExpired as exc:
            raise TVControlError(f"ADB command timed out for Smart TV {self.host}.") from exc
        except OSError as exc:
            raise TVControlError(f"Failed to run adb: {exc}") from exc

        if code != 0:
            detail = err or out.strip() or f"exit code {code}"
            if "unauthorized" in detail.lower():
                raise TVControlError(
                    f"Smart TV ({self.host}) is unauthorized: accept the ADB debugging prompt on the TV screen and retry."
                )
            raise TVControlError(f"ADB error on {self.host}: {detail}")
        return out.strip()

    def _ensure_connected(self) -> str:
        candidates = self._resolve_candidates()
        last_error = ""
        for target in candidates:
            self.host = target
            try:
                out = self._run_adb(["connect", target])
            except TVControlError as exc:
                last_error = str(exc)
                continue
            lowered = out.lower()
            if "unable to connect" in lowered or "failed to connect" in lowered or "cannot connect" in lowered:
                last_error = out
                continue
            self._remember_endpoint(target)
            return target
        raise TVControlError(
            f"Cannot connect to Android TV ({', '.join(candidates)}): {last_error}. "
            "If using Wireless Debugging, pair once with 'adb pair <ip>:<pairing_port>'."
        )

    def _shell(self, *shell_args: str) -> str:
        target = self._ensure_connected()
        return self._run_adb(["-s", target, "shell", *shell_args])

    def _send_keyevent(self, keycode: str, *, repeat: int = 1) -> None:
        count = max(1, min(15, int(repeat)))
        target = self._ensure_connected()
        for _ in range(count):
            self._run_adb(["-s", target, "shell", "input", "keyevent", keycode])

    def status(self) -> TVStatus:
        power_out = self._shell("dumpsys", "power")
        wake_match = _WAKEFULNESS_RE.search(power_out)
        awake = wake_match is not None and wake_match.group(1).lower() == "awake"

        current_app = ""
        try:
            win_out = self._run_adb(["-s", self.host, "shell", "dumpsys", "window"])
            app_match = _FOCUSED_APP_RE.search(win_out)
            if app_match:
                current_app = app_match.group(1)
        except TVControlError:
            pass

        return TVStatus(connected=True, awake=awake, current_app=current_app)

    def wakeup(self) -> str:
        cached_host, cached_mac = self._load_cached_info()
        wol_mac = self._configured_mac or cached_mac
        target_ip = (
            self.host.split(":", 1)[0]
            if self.host != "auto"
            else (cached_host.split(":", 1)[0] if cached_host else None)
        )

        try:
            self._send_keyevent(_KEY_WAKEUP)
            return f"Smart TV ({self.host}) woke up."
        except TVControlError:
            if not wol_mac:
                raise

        send_wol_packet(wol_mac, target_ip=target_ip)
        self._sleep_fn(2.0)
        try:
            self._send_keyevent(_KEY_WAKEUP)
            return f"Smart TV ({self.host}) woke up via Wake-on-LAN."
        except TVControlError:
            return f"Sent Wake-on-LAN magic packet to Smart TV ({wol_mac})."

    def sleep(self) -> str:
        self._send_keyevent(_KEY_SLEEP)
        return f"Smart TV ({self.host}) put to sleep."

    def launch_app(self, app: str) -> str:
        package = resolve_tv_app_package(app)
        target = self._ensure_connected()
        out = self._run_adb(
            [
                "-s",
                target,
                "shell",
                "monkey",
                "-p",
                package,
                "-c",
                "android.intent.category.LEANBACK_LAUNCHER",
                "1",
            ]
        )
        if "no activities found" in out.lower():
            fallback_out = self._run_adb(
                [
                    "-s",
                    target,
                    "shell",
                    "monkey",
                    "-p",
                    package,
                    "-c",
                    "android.intent.category.LAUNCHER",
                    "1",
                ]
            )
            if "no activities found" in fallback_out.lower():
                raise TVControlError(f"App '{package}' is not installed on Smart TV ({target}).")
        return f"Launched '{app}' ({package}) on Smart TV ({target})."

    def volume_up(self, steps: int = 2) -> str:
        count = max(1, min(15, int(steps)))
        self._send_keyevent(_KEY_VOLUME_UP, repeat=count)
        return f"Smart TV volume increased by {count} step(s)."

    def volume_down(self, steps: int = 2) -> str:
        count = max(1, min(15, int(steps)))
        self._send_keyevent(_KEY_VOLUME_DOWN, repeat=count)
        return f"Smart TV volume decreased by {count} step(s)."

    def mute(self) -> str:
        self._send_keyevent(_KEY_VOLUME_MUTE)
        return f"Toggled mute on Smart TV ({self.host})."

    def play_pause(self) -> str:
        self._send_keyevent(_KEY_MEDIA_PLAY_PAUSE)
        return f"Toggled play/pause on Smart TV ({self.host})."

    def home(self) -> str:
        self._send_keyevent(_KEY_HOME)
        return f"Navigated to Home on Smart TV ({self.host})."

    def back(self) -> str:
        self._send_keyevent(_KEY_BACK)
        return f"Sent Back on Smart TV ({self.host})."
