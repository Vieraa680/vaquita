from collections.abc import Callable
import time
from typing import Any

from vaquita.core.domotica import (
    BaseSpotifyController,
    BaseTVController,
    SpotifyError,
    TVControlError,
)
from vaquita.core.providers import ToolDefinition
from vaquita.tools.base import BaseTool

_TV_HINTS = ("tv", "tele", "televisor", "smart", "android", "google", "living")
_PLAYBACK_ACTIONS = frozenset({"play", "play_search", "transfer", "queue", "volume", "volume_up", "volume_down"})


def _looks_like_tv_target(device: str | None) -> bool:
    if not device:
        return False
    lowered = device.strip().lower()
    return any(tok in lowered for tok in _TV_HINTS)


class SpotifyControlTool(BaseTool):
    """Control Spotify Connect playback across Smart TV, PC, and mobile devices."""

    def __init__(
        self,
        controller: BaseSpotifyController,
        tv_controller: BaseTVController | None = None,
        *,
        sleep_fn: Callable[[float], None] = time.sleep,
        wake_poll_attempts: int = 4,
        wake_poll_interval: float = 1.5,
    ) -> None:
        self._controller = controller
        self._tv_controller = tv_controller
        self._sleep_fn = sleep_fn
        self._wake_poll_attempts = max(1, wake_poll_attempts)
        self._wake_poll_interval = max(0.0, wake_poll_interval)

    def close(self) -> None:
        self._controller.close()

    @property
    def definition(self) -> ToolDefinition:
        return ToolDefinition(
            name="spotify_control",
            description=(
                "Control Spotify Connect playback on Smart TV, PC, or phone. "
                "Actions: devices, now_playing, play, pause, next, previous, "
                "volume, volume_up, volume_down, transfer, play_search, queue."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": [
                            "devices",
                            "now_playing",
                            "play",
                            "pause",
                            "next",
                            "previous",
                            "volume",
                            "volume_up",
                            "volume_down",
                            "transfer",
                            "play_search",
                            "queue",
                        ],
                        "description": "Spotify Connect operation to execute.",
                    },
                    "query": {
                        "type": "string",
                        "description": "Song, artist, album, or playlist query for play_search or queue.",
                    },
                    "search_type": {
                        "type": "string",
                        "enum": ["track", "album", "artist", "playlist"],
                        "description": "Spotify search entity type (default: track).",
                    },
                    "device": {
                        "type": "string",
                        "description": "Optional target device name or type (e.g. 'TV', 'Smart TV', 'PC').",
                    },
                    "value": {
                        "type": "integer",
                        "description": "Volume percent (0-100) for 'volume' or step (1-50, default 10) for volume_up/down.",
                    },
                },
                "required": ["action"],
            },
        )

    def _wake_tv_and_launch_spotify(self) -> str | None:
        if self._tv_controller is None:
            return None
        try:
            self._tv_controller.wakeup()
            self._tv_controller.launch_app("spotify")
        except TVControlError:
            return None

        for _ in range(self._wake_poll_attempts):
            self._sleep_fn(self._wake_poll_interval)
            try:
                devices = self._controller.list_devices()
            except SpotifyError:
                continue
            for dev in devices:
                if dev.device_type.lower() == "tv":
                    return dev.name
        return None

    def _run_action(
        self,
        action: str,
        *,
        query: str,
        search_type: str,
        device: str | None,
        value: int | None,
    ) -> str:
        if action == "devices":
            devices = self._controller.list_devices()
            if not devices:
                return "No active Spotify Connect devices found."
            lines = []
            for dev in devices:
                active_tag = " [active]" if dev.is_active else ""
                vol_tag = f", vol={dev.volume_percent}%" if dev.volume_percent is not None else ""
                lines.append(f"- {dev.name} ({dev.device_type}{vol_tag}){active_tag}")
            return "\n".join(lines)

        if action == "now_playing":
            state = self._controller.now_playing()
            if state is None:
                return "Nothing is currently playing on Spotify."
            artists = ", ".join(state.artists) if state.artists else "Unknown artist"
            status_word = "Playing" if state.is_playing else "Paused"
            dev_info = f" on {state.device_name}" if state.device_name else ""
            return f"{status_word}: {state.track_name} — {artists}{dev_info}."

        if action == "play":
            return self._controller.play(device=device)
        if action == "pause":
            return self._controller.pause(device=device)
        if action == "next":
            return self._controller.next_track(device=device)
        if action == "previous":
            return self._controller.previous_track(device=device)
        if action == "volume":
            level = 50 if value is None else value
            return self._controller.set_volume(level, device=device)
        if action == "volume_up":
            step = max(1, min(50, value if value is not None else 10))
            return self._controller.adjust_volume(step, device=device)
        if action == "volume_down":
            step = max(1, min(50, value if value is not None else 10))
            return self._controller.adjust_volume(-step, device=device)
        if action == "transfer":
            if not device:
                return "Error: 'device' is required for transfer."
            return self._controller.transfer_playback(device, force_play=True)
        if action == "play_search":
            if not query:
                return "Error: 'query' is required for play_search."
            return self._controller.play_search(query, search_type=search_type, device=device)
        if action == "queue":
            if not query:
                return "Error: 'query' is required for queue."
            return self._controller.add_to_queue(query, device=device)
        return f"Error: unsupported spotify action '{action}'."

    def execute(self, **kwargs: Any) -> str:
        action = str(kwargs.get("action", "")).strip().lower()
        if not action:
            return "Error: action must not be empty."

        query = str(kwargs.get("query") or "").strip()
        search_type = str(kwargs.get("search_type") or "track").strip().lower()
        raw_device = kwargs.get("device")
        device = str(raw_device).strip() if raw_device is not None and str(raw_device).strip() else None

        raw_val = kwargs.get("value")
        try:
            value = int(raw_val) if raw_val is not None else None
        except (TypeError, ValueError):
            return f"Error: invalid integer value '{raw_val}'."

        try:
            return self._run_action(
                action,
                query=query,
                search_type=search_type,
                device=device,
                value=value,
            )
        except SpotifyError as exc:
            err_lower = str(exc).lower()
            missing_device = "not found" in err_lower or "no active" in err_lower
            can_wake_tv = (
                self._tv_controller is not None
                and action in _PLAYBACK_ACTIONS
                and missing_device
                and (device is None or _looks_like_tv_target(device))
            )
            if can_wake_tv:
                woke_device = self._wake_tv_and_launch_spotify()
                if woke_device is not None:
                    try:
                        reply = self._run_action(
                            action,
                            query=query,
                            search_type=search_type,
                            device=woke_device,
                            value=value,
                        )
                        return f"Woke Smart TV & launched Spotify. {reply}"
                    except SpotifyError as retry_exc:
                        return f"Error: {retry_exc}"
            return f"Error: {exc}"
