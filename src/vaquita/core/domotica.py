from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable


class DomoticaError(Exception):
    """Base exception for smart home, TV, and remote media integrations."""


class SpotifyError(DomoticaError):
    """Raised when a Spotify Web API operation fails."""


class SpotifyAuthError(SpotifyError):
    """Raised when Spotify OAuth credentials or tokens are missing or expired."""


class TVControlError(DomoticaError):
    """Raised when communicating with or controlling a Smart TV fails."""


@dataclass(frozen=True)
class SpotifyDevice:
    id: str
    name: str
    device_type: str
    is_active: bool = False
    volume_percent: int | None = None


@dataclass(frozen=True)
class SpotifyPlaybackState:
    is_playing: bool
    track_name: str
    artists: tuple[str, ...]
    album: str = ""
    device_name: str = ""
    device_type: str = ""
    volume_percent: int | None = None
    progress_ms: int = 0
    duration_ms: int = 0


@dataclass(frozen=True)
class TVStatus:
    connected: bool
    awake: bool
    current_app: str = ""


@runtime_checkable
class BaseSpotifyController(Protocol):
    def list_devices(self) -> list[SpotifyDevice]: ...

    def now_playing(self) -> SpotifyPlaybackState | None: ...

    def play(self, device: str | None = None) -> str: ...

    def pause(self, device: str | None = None) -> str: ...

    def next_track(self, device: str | None = None) -> str: ...

    def previous_track(self, device: str | None = None) -> str: ...

    def set_volume(self, volume_percent: int, device: str | None = None) -> str: ...

    def adjust_volume(self, delta: int, device: str | None = None) -> str: ...

    def transfer_playback(self, device: str, force_play: bool = True) -> str: ...

    def play_search(
        self,
        query: str,
        search_type: str = "track",
        device: str | None = None,
    ) -> str: ...

    def add_to_queue(self, query: str, device: str | None = None) -> str: ...

    def close(self) -> None: ...


@runtime_checkable
class BaseTVController(Protocol):
    def status(self) -> TVStatus: ...

    def wakeup(self) -> str: ...

    def sleep(self) -> str: ...

    def launch_app(self, app: str) -> str: ...

    def volume_up(self, steps: int = 2) -> str: ...

    def volume_down(self, steps: int = 2) -> str: ...

    def mute(self) -> str: ...

    def play_pause(self) -> str: ...

    def home(self) -> str: ...

    def back(self) -> str: ...


@dataclass(frozen=True)
class SmartHomeEntity:
    entity_id: str
    name: str
    domain: str
    state: str


@runtime_checkable
class BaseSmartHomeProvider(Protocol):
    """Extensible base protocol for future physical smart-home integrations."""

    def list_entities(self, domain: str | None = None) -> list[SmartHomeEntity]: ...

    def execute_action(
        self,
        entity_id: str,
        action: str,
        params: dict[str, Any] | None = None,
    ) -> str: ...
