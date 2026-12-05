from pathlib import Path
import stat
import time
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from vaquita.core.domotica import (
    BaseSpotifyController,
    BaseTVController,
    SpotifyAuthError,
    SpotifyDevice,
    SpotifyError,
    SpotifyPlaybackState,
    TVStatus,
)
from vaquita.core.providers import ToolDefinition
from vaquita.core.router import IntentRoute
from vaquita.core.tool_selector import DefaultToolSelector
from vaquita.infrastructure.fast_path import LocalFastPath
from vaquita.infrastructure.spotify import (
    SpotifyConnectClient,
    SpotifyTokenSet,
    SpotifyTokenStore,
    build_authorize_url,
    generate_pkce_pair,
)
from vaquita.interface.cli import main as cli_main
from vaquita.tools.files import ReadFileTool
from vaquita.tools.spotify import SpotifyControlTool


def _mock_resp(status: int, payload: dict[str, Any] | None = None, headers: dict[str, str] | None = None) -> MagicMock:
    resp = MagicMock()
    resp.status_code = status
    resp.headers = headers or {}
    resp.text = "" if payload is None else "json"
    resp.json.return_value = payload if payload is not None else {}
    return resp


def test_pkce_pair_and_authorize_url() -> None:
    verifier, challenge = generate_pkce_pair()
    assert len(verifier) >= 43
    assert "=" not in challenge
    url = build_authorize_url("cid_123", "http://127.0.0.1:8767/callback", challenge, "st_abc")
    assert "client_id=cid_123" in url
    assert "code_challenge_method=S256" in url
    assert "state=st_abc" in url
    assert "user-modify-playback-state" in url


def test_token_store_atomic_0600_and_protected_from_read_file(tmp_path: Path) -> None:
    fake_home = tmp_path / "home"
    token_path = fake_home / ".config" / "vaquita" / "spotify_tokens.json"
    store = SpotifyTokenStore(path=token_path)

    tokens = SpotifyTokenSet(
        access_token="acc_secret",
        refresh_token="ref_secret",
        expires_at=time.time() + 3600,
    )
    store.save(tokens)
    assert stat.S_IMODE(token_path.stat().st_mode) == 0o600

    loaded = store.load()
    assert loaded is not None
    assert loaded.access_token == "acc_secret"

    with patch("vaquita.tools.files.Path.home", return_value=fake_home):
        assert "Execution blocked" in ReadFileTool().execute(path=str(token_path))

    assert store.clear() is True
    assert store.load() is None


def test_spotify_client_refreshes_expired_token_and_controls_tv(tmp_path: Path) -> None:
    store = SpotifyTokenStore(path=tmp_path / "tokens.json")
    store.save(
        SpotifyTokenSet(
            access_token="old_tok",
            refresh_token="ref_tok",
            expires_at=time.time() - 10,
        )
    )

    session = MagicMock()
    refresh_resp = _mock_resp(
        200,
        {"access_token": "new_tok", "refresh_token": "ref_tok_2", "expires_in": 3600},
    )
    devices_resp = _mock_resp(
        200,
        {
            "devices": [
                {"id": "dev_pc", "name": "Arch Desktop", "type": "Computer", "is_active": False, "volume_percent": 40},
                {"id": "dev_tv", "name": "Living Room TV", "type": "TV", "is_active": True, "volume_percent": 55},
            ]
        },
    )
    search_resp = _mock_resp(
        200,
        {
            "tracks": {
                "items": [
                    {
                        "uri": "spotify:track:123",
                        "name": "De Musica Ligera",
                        "artists": [{"name": "Soda Stereo"}],
                    }
                ]
            }
        },
    )
    play_resp = _mock_resp(204)

    session.post.return_value = refresh_resp
    session.request.side_effect = [search_resp, devices_resp, play_resp]

    client = SpotifyConnectClient(
        client_id="cid_test",
        token_store=store,
        sleep_fn=lambda _: None,
        session=session,
    )
    assert isinstance(client, BaseSpotifyController)

    msg = client.play_search("De Musica Ligera", search_type="track", device="tele")
    assert "De Musica Ligera — Soda Stereo" in msg
    assert "Living Room TV" in msg

    saved = store.load()
    assert saved is not None
    assert saved.access_token == "new_tok"
    assert saved.refresh_token == "ref_tok_2"

    play_call = session.request.call_args_list[2]
    assert play_call.args == ("PUT", "https://api.spotify.com/v1/me/player/play")
    assert play_call.kwargs["params"] == {"device_id": "dev_tv"}
    assert play_call.kwargs["json"] == {"uris": ["spotify:track:123"]}


def test_spotify_client_retries_429_and_reports_premium_error(tmp_path: Path) -> None:
    store = SpotifyTokenStore(path=tmp_path / "tokens.json")
    store.save(SpotifyTokenSet("tok", "ref", time.time() + 3600))
    session = MagicMock()

    rate_limited = _mock_resp(429, {"error": {"message": "slow down"}}, headers={"Retry-After": "1"})
    ok_now = _mock_resp(
        200,
        {
            "is_playing": True,
            "item": {"name": "Persiana Americana", "artists": [{"name": "Soda Stereo"}], "album": {"name": "Signos"}},
            "device": {"name": "Living TV", "type": "TV", "volume_percent": 60},
        },
    )
    session.request.side_effect = [rate_limited, ok_now]

    sleeps: list[float] = []
    client = SpotifyConnectClient(
        client_id="cid",
        token_store=store,
        sleep_fn=sleeps.append,
        session=session,
    )
    state = client.now_playing()
    assert state is not None
    assert state.track_name == "Persiana Americana"
    assert sleeps == [1.0]

    denied = _mock_resp(403, {"error": {"message": "Player command failed", "reason": "PREMIUM_REQUIRED"}})
    session.request.side_effect = [denied]
    with pytest.raises(SpotifyError, match="Premium"):
        client.pause()


def test_spotify_tool_auto_wakes_android_tv_when_tv_device_missing() -> None:
    class FakeTV(BaseTVController):
        def __init__(self) -> None:
            self.actions: list[str] = []

        def status(self) -> TVStatus:
            return TVStatus(connected=True, awake=False)

        def wakeup(self) -> str:
            self.actions.append("wakeup")
            return "woke"

        def sleep(self) -> str:
            self.actions.append("sleep")
            return "slept"

        def launch_app(self, app: str) -> str:
            self.actions.append(f"launch:{app}")
            return f"launched {app}"

        def volume_up(self, steps: int = 2) -> str:
            return "ok"

        def volume_down(self, steps: int = 2) -> str:
            return "ok"

        def mute(self) -> str:
            return "ok"

        def play_pause(self) -> str:
            return "ok"

        def home(self) -> str:
            return "ok"

        def back(self) -> str:
            return "ok"

    spotify = MagicMock(spec=BaseSpotifyController)
    spotify.play_search.side_effect = [
        SpotifyError("Spotify device 'tele' not found. Available: none."),
        "Playing 'Rock Mix' on Living TV.",
    ]
    spotify.list_devices.side_effect = [
        [],
        [SpotifyDevice(id="tv1", name="Living TV", device_type="TV", is_active=False, volume_percent=50)],
    ]
    tv = FakeTV()

    tool = SpotifyControlTool(
        spotify,
        tv_controller=tv,
        sleep_fn=lambda _: None,
        wake_poll_attempts=3,
        wake_poll_interval=0.0,
    )
    result = tool.execute(action="play_search", query="Rock Mix", search_type="playlist", device="tele")
    assert "Woke Smart TV" in result
    assert "Living TV" in result
    assert tv.actions == ["wakeup", "launch:spotify"]


def test_spotify_fast_path_tool_selector_and_cli_flags() -> None:
    spotify = MagicMock(spec=BaseSpotifyController)
    spotify.now_playing.return_value = SpotifyPlaybackState(
        is_playing=True,
        track_name="Bajan",
        artists=("Spinetta",),
        device_name="Smart TV",
    )
    spotify.pause.return_value = "Playback paused on Smart TV."

    tool = SpotifyControlTool(spotify)
    fp = LocalFastPath(spotify_handler=lambda action, device: tool.execute(action=action, device=device))
    assert "Bajan — Spinetta" in (fp.try_handle("que esta sonando en spotify") or "")
    assert "paused" in (fp.try_handle("pausa spotify en la tele") or "")

    selector = DefaultToolSelector()
    defs = [
        ToolDefinition("bash", "Run bash", {"type": "object"}),
        ToolDefinition("spotify_control", "Control Spotify", {"type": "object"}),
        ToolDefinition("android_tv_control", "Control TV", {"type": "object"}),
    ]
    selected_domotica = selector.select(
        "apaga la tele",
        IntentRoute(intent="domotica", confidence=0.9, is_confident=True),
        defs,
    )
    assert selected_domotica is not None
    assert {t.name for t in selected_domotica} == {"spotify_control", "android_tv_control"}

    with patch("vaquita.infrastructure.spotify.run_pkce_login", side_effect=SpotifyAuthError("no cid")):
        assert cli_main(["--spotify-login"]) == 1

    with patch("vaquita.infrastructure.spotify.SpotifyTokenStore.clear", return_value=True):
        assert cli_main(["--spotify-logout"]) == 0


def test_spotify_dynamic_device_matching_across_notebook_tablet_and_phone(tmp_path: Path) -> None:
    store = SpotifyTokenStore(path=tmp_path / "tokens.json")
    store.save(SpotifyTokenSet("tok", "ref", time.time() + 3600))
    session = MagicMock()

    devices_payload = {
        "devices": [
            {"id": "d_nb", "name": "ThinkPad X1", "type": "Computer", "is_active": False, "volume_percent": 70},
            {"id": "d_tab", "name": "Galaxy Tab", "type": "Tablet", "is_active": False, "volume_percent": 60},
            {"id": "d_ph", "name": "Pixel 9", "type": "Smartphone", "is_active": False, "volume_percent": 80},
        ]
    }
    session.request.side_effect = [
        _mock_resp(200, devices_payload),
        _mock_resp(204),
        _mock_resp(200, devices_payload),
        _mock_resp(204),
        _mock_resp(200, devices_payload),
    ]

    client = SpotifyConnectClient(client_id="cid", token_store=store, session=session)
    assert "ThinkPad X1" in client.transfer_playback("notebook")
    assert "Galaxy Tab" in client.transfer_playback("tablet")

    with pytest.raises(SpotifyError, match="Available devices: ThinkPad X1"):
        client.play()
