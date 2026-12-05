from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from vaquita.core.domotica import BaseTVController, TVControlError, TVStatus
from vaquita.core.providers import LLMResponse
from vaquita.factory import create_agent
from vaquita.infrastructure.android_tv import (
    AndroidTVController,
    discover_android_tv_hosts,
    normalize_mac,
    normalize_tv_host,
    resolve_tv_app_package,
    send_wol_packet,
)
from vaquita.tools.android_tv import AndroidTVControlTool


def test_normalize_tv_host_and_resolve_app_validation() -> None:
    assert normalize_tv_host("auto") == "auto"
    assert normalize_tv_host("192.168.1.40") == "192.168.1.40:5555"
    assert normalize_tv_host("192.168.1.40:5556") == "192.168.1.40:5556"

    with pytest.raises(TVControlError):
        normalize_tv_host("192.168.1.40; rm -rf /")
    with pytest.raises(TVControlError):
        normalize_tv_host("")

    assert resolve_tv_app_package("spotify") == "com.spotify.tv.android"
    assert resolve_tv_app_package("YouTube") == "com.google.android.youtube.tv"
    assert resolve_tv_app_package("com.custom.player") == "com.custom.player"

    with pytest.raises(TVControlError):
        resolve_tv_app_package("spotify; reboot")


def test_android_tv_controller_status_launch_and_keys(tmp_path: Path) -> None:
    controller = AndroidTVController(host="192.168.1.50", cache_path=tmp_path / "tv.json")
    assert isinstance(controller, BaseTVController)

    with (
        patch("vaquita.infrastructure.android_tv.find_binary", return_value="/usr/bin/adb"),
        patch("vaquita.infrastructure.android_tv.lookup_mac_from_arp", return_value="aa:bb:cc:dd:ee:ff"),
        patch(
            "vaquita.infrastructure.android_tv.run_argv",
            side_effect=[
                (0, "connected to 192.168.1.50:5555", ""),
                (0, "mWakefulness=Awake\n", ""),
                (0, "mCurrentFocus=Window{abc u0 com.spotify.tv.android/MainActivity}", ""),
            ],
        ),
    ):
        st = controller.status()
        assert st == TVStatus(connected=True, awake=True, current_app="com.spotify.tv.android")
        assert (tmp_path / "tv.json").is_file()

    with (
        patch("vaquita.infrastructure.android_tv.find_binary", return_value="/usr/bin/adb"),
        patch("vaquita.infrastructure.android_tv.lookup_mac_from_arp", return_value=None),
        patch(
            "vaquita.infrastructure.android_tv.run_argv",
            side_effect=[
                (0, "connected to 192.168.1.50:5555", ""),
                (0, "No activities found to run", ""),
                (0, "Events injected: 1", ""),
            ],
        ) as mock_run,
    ):
        msg = controller.launch_app("spotify")
        assert "com.spotify.tv.android" in msg
        assert mock_run.call_count == 3

    with (
        patch("vaquita.infrastructure.android_tv.find_binary", return_value="/usr/bin/adb"),
        patch("vaquita.infrastructure.android_tv.lookup_mac_from_arp", return_value=None),
        patch("vaquita.infrastructure.android_tv.run_argv", return_value=(0, "connected", "")) as mock_vol,
    ):
        assert "3 step(s)" in controller.volume_up(steps=3)
        assert mock_vol.call_count == 4


def test_android_tv_controller_handles_missing_adb(tmp_path: Path) -> None:
    controller = AndroidTVController(host="192.168.1.50", cache_path=tmp_path / "tv.json")
    with patch("vaquita.infrastructure.android_tv.find_binary", return_value=None):
        with pytest.raises(TVControlError, match="adb"):
            controller.wakeup()


def test_android_tv_tool_requires_confirmation_only_for_sleep() -> None:
    controller = MagicMock(spec=BaseTVController)
    controller.wakeup.return_value = "Smart TV woke up."
    controller.sleep.return_value = "Smart TV put to sleep."
    controller.launch_app.return_value = "Launched spotify."

    reject_confirm = MagicMock(return_value=False)
    tool = AndroidTVControlTool(controller, confirm_fn=reject_confirm)

    assert tool.execute(action="wakeup") == "Smart TV woke up."
    assert tool.execute(action="launch_app", app="spotify") == "Launched spotify."
    reject_confirm.assert_not_called()

    cancelled = tool.execute(action="sleep")
    assert "cancelled" in cancelled
    reject_confirm.assert_called_once()
    controller.sleep.assert_not_called()

    approve_confirm = MagicMock(return_value=True)
    approved_tool = AndroidTVControlTool(controller, confirm_fn=approve_confirm)
    assert approved_tool.execute(action="sleep") == "Smart TV put to sleep."
    approve_confirm.assert_called_once()
    controller.sleep.assert_called_once()


def test_factory_registers_domotica_tools_only_when_configured(tmp_path: Path) -> None:
    mock_provider = MagicMock()
    mock_provider.generate.return_value = LLMResponse(text="ok")

    with (
        patch.dict("os.environ", {}, clear=True),
        patch("vaquita.factory.DEFAULT_SPOTIFY_TOKEN_PATH", tmp_path / "missing.json"),
    ):
        agent_unconfigured = create_agent(
            provider=mock_provider,
            system_prompt="test",
            enable_domotica_tools=True,
        )
        names_unconfigured = {t.name for t in agent_unconfigured.tool_definitions}
        assert "spotify_control" not in names_unconfigured
        assert "android_tv_control" not in names_unconfigured

    with (
        patch.dict(
            "os.environ",
            {
                "SPOTIFY_CLIENT_ID": "cid_demo",
                "VAQUITA_ANDROID_TV_HOST": "192.168.1.99",
            },
            clear=True,
        ),
        patch("vaquita.factory.DEFAULT_SPOTIFY_TOKEN_PATH", tmp_path / "missing.json"),
    ):
        confirm = MagicMock(return_value=False)
        agent_configured = create_agent(
            provider=mock_provider,
            system_prompt="test",
            enable_domotica_tools=True,
            confirm_fn=confirm,
        )
        names_configured = {t.name for t in agent_configured.tool_definitions}
        assert "spotify_control" in names_configured
        assert "android_tv_control" in names_configured


def test_android_tv_auto_discovery_via_adb_mdns_and_avahi(tmp_path: Path) -> None:
    mdns_out = (
        "List of discovered mdns services\n"
        "adb-tv-abc\t_adb-tls-connect._tcp\t192.168.1.25:38419\n"
        "adb-tv-abc\t_adb._tcp\t192.168.1.25:5555\n"
    )
    with (
        patch("vaquita.infrastructure.android_tv.find_binary", side_effect=lambda b: "/usr/bin/adb" if b == "adb" else None),
        patch(
            "vaquita.infrastructure.android_tv.run_argv",
            side_effect=[
                (0, "List of devices attached\n", ""),
                (0, mdns_out, ""),
            ],
        ),
    ):
        assert discover_android_tv_hosts() == ["192.168.1.25:5555", "192.168.1.25:38419"]

    avahi_line = "=;wlan0;IPv4;LivingTV;_androidtvremote2._tcp;local;tv.local;192.168.1.88;6466;\n"
    with (
        patch("vaquita.infrastructure.android_tv.find_binary", return_value="/usr/bin/bin"),
        patch(
            "vaquita.infrastructure.android_tv.run_argv",
            side_effect=[
                (0, "List of devices attached\n", ""),
                (0, "List of discovered mdns services\n", ""),
                (0, "", ""),
                (0, "", ""),
                (0, avahi_line, ""),
            ],
        ),
    ):
        assert discover_android_tv_hosts() == ["192.168.1.88:5555"]

    auto_ctrl = AndroidTVController(host="auto", cache_path=tmp_path / "empty_tv.json")
    with patch("vaquita.infrastructure.android_tv.discover_android_tv_hosts", return_value=[]):
        with pytest.raises(TVControlError, match="No Android TV found"):
            auto_ctrl.wakeup()


def test_android_tv_wol_magic_packet_and_cached_mac_wakeup_fallback(tmp_path: Path) -> None:
    assert normalize_mac("CE-9F-D4-29-D5-65") == "ce:9f:d4:29:d5:65"
    with pytest.raises(TVControlError):
        normalize_mac("not-a-mac")

    sent_packets: list[tuple[bytes, tuple[str, int]]] = []

    class FakeSocket:
        def __enter__(self) -> "FakeSocket":
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def setsockopt(self, *args: object) -> None:
            return None

        def sendto(self, data: bytes, addr: tuple[str, int]) -> int:
            sent_packets.append((data, addr))
            return len(data)

    with patch("vaquita.infrastructure.android_tv.socket.socket", return_value=FakeSocket()):
        send_wol_packet("ce:9f:d4:29:d5:65", target_ip="192.168.1.25")

    expected_magic = b"\xff" * 6 + bytes.fromhex("ce9fd429d565") * 16
    assert len(expected_magic) == 102
    assert any(pkt == expected_magic and addr == ("255.255.255.255", 9) for pkt, addr in sent_packets)
    assert any(pkt == expected_magic and addr == ("192.168.1.255", 9) for pkt, addr in sent_packets)

    cache = tmp_path / "android_tv.json"
    cache.write_text('{"host": "192.168.1.25:5555", "mac": "ce:9f:d4:29:d5:65"}', encoding="utf-8")

    ctrl = AndroidTVController(host="auto", cache_path=cache, sleep_fn=lambda _: None)
    with (
        patch("vaquita.infrastructure.android_tv.discover_android_tv_hosts", return_value=[]),
        patch("vaquita.infrastructure.android_tv.send_wol_packet") as mock_wol,
        patch.object(
            ctrl,
            "_send_keyevent",
            side_effect=[TVControlError("timed out"), None],
        ),
    ):
        reply = ctrl.wakeup()
        assert "Wake-on-LAN" in reply
        mock_wol.assert_called_once_with("ce:9f:d4:29:d5:65", target_ip="192.168.1.25")
