import os
from pathlib import Path
import shutil
import subprocess
from typing import Any
import urllib.parse

from vaquita.core.providers import ToolDefinition
from vaquita.tools.base import BaseTool

_MAX_CLIPBOARD_CHARS = 4000


def _run_cmd(
    args: list[str],
    *,
    input_text: str | None = None,
    timeout: float = 5.0,
) -> tuple[int, str, str]:
    proc = subprocess.run(
        args,
        input=input_text,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    return proc.returncode, proc.stdout, proc.stderr.strip()


def _run_clipboard_write(args: list[str], text: str, timeout: float = 5.0) -> int:
    proc = subprocess.run(
        args,
        input=text,
        text=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        timeout=timeout,
        check=False,
    )
    return proc.returncode


def _resolve_clipboard_command(action: str) -> list[str] | None:
    is_wayland = bool(os.getenv("WAYLAND_DISPLAY"))
    if action == "read":
        wayland_first = [
            ("wl-paste", ["wl-paste", "--no-newline"]),
            ("xclip", ["xclip", "-o", "-selection", "clipboard"]),
            ("xsel", ["xsel", "--clipboard", "--output"]),
        ]
        x11_first = [
            ("xclip", ["xclip", "-o", "-selection", "clipboard"]),
            ("xsel", ["xsel", "--clipboard", "--output"]),
            ("wl-paste", ["wl-paste", "--no-newline"]),
        ]
    else:
        wayland_first = [
            ("wl-copy", ["wl-copy"]),
            ("xclip", ["xclip", "-i", "-selection", "clipboard"]),
            ("xsel", ["xsel", "--clipboard", "--input"]),
        ]
        x11_first = [
            ("xclip", ["xclip", "-i", "-selection", "clipboard"]),
            ("xsel", ["xsel", "--clipboard", "--input"]),
            ("wl-copy", ["wl-copy"]),
        ]

    for binary, cmd in (wayland_first if is_wayland else x11_first):
        if shutil.which(binary):
            return cmd
    return None


class ClipboardTool(BaseTool):
    """Read or write the Linux desktop clipboard via wl-clipboard, xclip, or xsel."""

    @property
    def definition(self) -> ToolDefinition:
        return ToolDefinition(
            name="clipboard",
            description="Read from or write text to the Linux desktop clipboard (actions: read, write).",
            parameters={
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["read", "write"],
                        "description": "Clipboard operation: 'read' or 'write'.",
                    },
                    "text": {
                        "type": "string",
                        "description": "Text to copy to the clipboard (required when action='write').",
                    },
                },
                "required": ["action"],
            },
        )

    def execute(self, **kwargs: Any) -> str:
        action = str(kwargs.get("action", "")).strip().lower()
        if action not in ("read", "write"):
            return f"Error: unsupported clipboard action '{action}'. Use 'read' or 'write'."

        cmd = _resolve_clipboard_command(action)
        if cmd is None:
            return "Error: no clipboard utility found (install wl-clipboard, xclip, or xsel)."

        if action == "write":
            raw_text = kwargs.get("text")
            if raw_text is None or str(raw_text) == "":
                return "Error: 'text' must not be empty when writing to clipboard."
            text = str(raw_text)
            try:
                code = _run_clipboard_write(cmd, text)
            except subprocess.TimeoutExpired:
                return "Error: clipboard write timed out."
            if code != 0:
                return f"Error: clipboard command exited with code {code}"
            return f"Copied {len(text)} characters to clipboard."

        try:
            code, out, err = _run_cmd(cmd)
        except subprocess.TimeoutExpired:
            return "Error: clipboard read timed out."
        if code != 0:
            return f"Error: {err or f'clipboard command exited with code {code}'}"
        if not out:
            return "(clipboard is empty)"
        if len(out) > _MAX_CLIPBOARD_CHARS:
            return out[:_MAX_CLIPBOARD_CHARS] + "\n... (truncated)"
        return out


class OpenTargetTool(BaseTool):
    """Open an HTTP(S) URL or existing local path with the default Linux desktop handler."""

    @property
    def definition(self) -> ToolDefinition:
        return ToolDefinition(
            name="open_target",
            description="Open a web URL (http/https) or an existing local file/directory using xdg-open.",
            parameters={
                "type": "object",
                "properties": {
                    "target": {
                        "type": "string",
                        "description": "HTTP(S) URL or existing local file/folder path to open.",
                    },
                },
                "required": ["target"],
            },
        )

    def execute(self, **kwargs: Any) -> str:
        raw_target = str(kwargs.get("target", "")).strip()
        if not raw_target:
            return "Error: target must not be empty."

        binary = shutil.which("xdg-open")
        if binary is None:
            return "Error: 'xdg-open' is not installed on this system."

        parsed = urllib.parse.urlsplit(raw_target)
        if parsed.scheme in ("http", "https") and parsed.netloc:
            resolved = raw_target
        else:
            path = Path(raw_target).expanduser()
            if not path.exists():
                return f"Error: target '{raw_target}' is neither a valid HTTP(S) URL nor an existing local path."
            resolved = str(path)

        try:
            subprocess.Popen(
                [binary, resolved],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
        except OSError as exc:
            return f"Error launching xdg-open: {exc}"
        return f"Opened: {resolved}"


class BrightnessControlTool(BaseTool):
    """Inspect or adjust Linux screen backlight brightness via brightnessctl."""

    @property
    def definition(self) -> ToolDefinition:
        return ToolDefinition(
            name="brightness_control",
            description="Get or adjust display brightness on Linux via brightnessctl (actions: get, up, down, set).",
            parameters={
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["get", "up", "down", "set"],
                        "description": "One of: get, up, down, set.",
                    },
                    "value": {
                        "type": "integer",
                        "description": "Brightness percentage (1-100) for 'set', or step (1-50, default 10) for 'up'/'down'.",
                    },
                },
                "required": ["action"],
            },
        )

    def execute(self, **kwargs: Any) -> str:
        action = str(kwargs.get("action", "")).strip().lower()
        if action not in ("get", "up", "down", "set"):
            return f"Error: unsupported brightness action '{action}'."

        if not shutil.which("brightnessctl"):
            return "Error: 'brightnessctl' is not installed on this system."

        raw_val = kwargs.get("value")
        value = int(raw_val) if raw_val is not None else None

        if action == "get":
            cmd = ["brightnessctl", "-m"]
        elif action == "up":
            step = max(1, min(50, value if value is not None else 10))
            cmd = ["brightnessctl", "set", f"+{step}%"]
        elif action == "down":
            step = max(1, min(50, value if value is not None else 10))
            cmd = ["brightnessctl", "set", f"{step}%-"]
        else:
            pct = max(1, min(100, value if value is not None else 50))
            cmd = ["brightnessctl", "set", f"{pct}%"]

        try:
            code, out, err = _run_cmd(cmd)
        except subprocess.TimeoutExpired:
            return f"Error: brightnessctl timed out on '{action}'."
        if code != 0:
            return f"Error: {err or f'brightnessctl exited with code {code}'}"

        clean_out = out.strip()
        if action == "get" and clean_out:
            parts = clean_out.splitlines()[0].split(",")
            if len(parts) >= 4:
                return f"Brightness ({parts[0]}): {parts[3]}"
            return clean_out
        return clean_out or f"Brightness action '{action}' executed."
