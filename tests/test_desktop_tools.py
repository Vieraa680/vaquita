from pathlib import Path
import subprocess
from subprocess import CompletedProcess
from unittest.mock import patch

from vaquita.tools.base import BaseTool
from vaquita.tools.desktop import (
    BrightnessControlTool,
    ClipboardTool,
    OpenTargetTool,
)


def test_desktop_tools_satisfy_protocol() -> None:
    assert isinstance(ClipboardTool(), BaseTool)
    assert isinstance(OpenTargetTool(), BaseTool)
    assert isinstance(BrightnessControlTool(), BaseTool)


def test_clipboard_tool_wayland_x11_and_errors() -> None:
    tool = ClipboardTool()
    assert tool.execute(action="invalid").startswith("Error:")

    with patch("vaquita.infrastructure.process.shutil.which", return_value=None):
        assert "no clipboard utility" in tool.execute(action="read")

    with (
        patch.dict("os.environ", {"WAYLAND_DISPLAY": "wayland-1"}, clear=False),
        patch(
            "vaquita.infrastructure.process.shutil.which",
            side_effect=lambda name: f"/usr/bin/{name}" if name in ("wl-paste", "wl-copy") else None,
        ),
        patch(
            "vaquita.infrastructure.process.subprocess.run",
            return_value=CompletedProcess([], 0, stdout="copied text", stderr=""),
        ) as mock_run,
    ):
        assert tool.execute(action="read") == "copied text"
        assert mock_run.call_args.args[0] == ["wl-paste", "--no-newline"]

        res = tool.execute(action="write", text="hello")
        assert "Copied 5 characters" in res
        assert mock_run.call_args.args[0] == ["wl-copy"]
        assert mock_run.call_args.kwargs["input"] == "hello"
        assert mock_run.call_args.kwargs["stdout"] is subprocess.DEVNULL
        assert mock_run.call_args.kwargs["stderr"] is subprocess.DEVNULL

    with (
        patch.dict("os.environ", {}, clear=True),
        patch(
            "vaquita.infrastructure.process.shutil.which",
            side_effect=lambda name: "/usr/bin/xclip" if name == "xclip" else None,
        ),
        patch(
            "vaquita.infrastructure.process.subprocess.run",
            return_value=CompletedProcess([], 0, stdout="x11 data", stderr=""),
        ) as mock_run,
    ):
        assert tool.execute(action="read") == "x11 data"
        assert mock_run.call_args.args[0] == ["xclip", "-o", "-selection", "clipboard"]


def test_open_target_tool_url_file_and_validation(tmp_path: Path) -> None:
    tool = OpenTargetTool()
    assert tool.execute(target="").startswith("Error:")

    with patch("vaquita.infrastructure.process.shutil.which", return_value=None):
        assert "xdg-open" in tool.execute(target="https://example.com")

    sample_file = tmp_path / "doc.txt"
    sample_file.write_text("hi", encoding="utf-8")

    with (
        patch("vaquita.infrastructure.process.shutil.which", return_value="/usr/bin/xdg-open"),
        patch("vaquita.infrastructure.process.subprocess.Popen") as mock_popen,
    ):
        assert tool.execute(target="https://example.com") == "Opened: https://example.com"
        assert mock_popen.call_args.args[0] == ["/usr/bin/xdg-open", "https://example.com"]

        assert tool.execute(target=str(sample_file)) == f"Opened: {sample_file}"
        assert mock_popen.call_args.args[0] == ["/usr/bin/xdg-open", str(sample_file)]

        bad = tool.execute(target="/definitely/missing/file/xyz")
        assert bad.startswith("Error:")
        assert mock_popen.call_count == 2


def test_brightness_control_tool_get_and_set() -> None:
    tool = BrightnessControlTool()
    assert tool.execute(action="invalid").startswith("Error:")

    with patch("vaquita.infrastructure.process.shutil.which", return_value=None):
        assert "brightnessctl" in tool.execute(action="get")

    with (
        patch("vaquita.infrastructure.process.shutil.which", return_value="/usr/bin/brightnessctl"),
        patch(
            "vaquita.infrastructure.process.subprocess.run",
            return_value=CompletedProcess([], 0, stdout="intel_backlight,backlight,600,75%,800\n", stderr=""),
        ) as mock_run,
    ):
        assert tool.execute(action="get") == "Brightness (intel_backlight): 75%"
        assert mock_run.call_args.args[0] == ["brightnessctl", "-m"]
        assert tool.execute(action="set", value="bad").startswith("Error:")

    with (
        patch("vaquita.infrastructure.process.shutil.which", return_value="/usr/bin/brightnessctl"),
        patch(
            "vaquita.infrastructure.process.subprocess.run",
            return_value=CompletedProcess([], 0, stdout="", stderr=""),
        ) as mock_run,
    ):
        res = tool.execute(action="set", value=60)
        assert "executed" in res
        assert mock_run.call_args.args[0] == ["brightnessctl", "set", "60%"]

        tool.execute(action="up", value=15)
        assert mock_run.call_args.args[0] == ["brightnessctl", "set", "+15%"]
