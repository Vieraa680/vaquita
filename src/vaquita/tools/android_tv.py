from collections.abc import Callable
from typing import Any

from vaquita.core.domotica import BaseTVController, TVControlError
from vaquita.core.providers import ToolDefinition
from vaquita.tools.base import BaseTool


class AndroidTVControlTool(BaseTool):
    """Control an Android TV / Google TV over local network ADB with confirmation on sleep."""

    def __init__(
        self,
        controller: BaseTVController,
        confirm_fn: Callable[[str], bool] | None = None,
    ) -> None:
        self._controller = controller
        self.confirm_fn = confirm_fn

    @property
    def definition(self) -> ToolDefinition:
        return ToolDefinition(
            name="android_tv_control",
            description=(
                "Control the Android TV / Google TV over local network. "
                "Actions: status, wakeup, sleep, launch_app, volume_up, volume_down, "
                "mute, play_pause, home, back."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": [
                            "status",
                            "wakeup",
                            "sleep",
                            "launch_app",
                            "volume_up",
                            "volume_down",
                            "mute",
                            "play_pause",
                            "home",
                            "back",
                        ],
                        "description": "Smart TV control action.",
                    },
                    "app": {
                        "type": "string",
                        "description": "App alias (spotify, youtube, netflix, prime, disney, twitch, stremio) or package name for launch_app.",
                    },
                    "steps": {
                        "type": "integer",
                        "description": "Volume steps (1-15, default: 2) for volume_up/volume_down.",
                    },
                },
                "required": ["action"],
            },
        )

    def execute(self, **kwargs: Any) -> str:
        action = str(kwargs.get("action", "")).strip().lower()
        if not action:
            return "Error: action must not be empty."

        if action == "sleep":
            action_label = "android_tv_control sleep (apagar Smart TV)"
            if self.confirm_fn and not self.confirm_fn(action_label):
                return f"Execution cancelled by user for: '{action_label}'"

        raw_steps = kwargs.get("steps")
        try:
            steps = int(raw_steps) if raw_steps is not None else 2
        except (TypeError, ValueError):
            return f"Error: invalid integer steps '{raw_steps}'."

        try:
            if action == "status":
                st = self._controller.status()
                state_str = "awake" if st.awake else "asleep"
                app_str = f", foreground app: {st.current_app}" if st.current_app else ""
                return f"Smart TV is {state_str}{app_str}."
            if action == "wakeup":
                return self._controller.wakeup()
            if action == "sleep":
                return self._controller.sleep()
            if action == "launch_app":
                app = str(kwargs.get("app") or "").strip()
                if not app:
                    return "Error: 'app' is required for launch_app."
                return self._controller.launch_app(app)
            if action == "volume_up":
                return self._controller.volume_up(steps=steps)
            if action == "volume_down":
                return self._controller.volume_down(steps=steps)
            if action == "mute":
                return self._controller.mute()
            if action == "play_pause":
                return self._controller.play_pause()
            if action == "home":
                return self._controller.home()
            if action == "back":
                return self._controller.back()
        except TVControlError as exc:
            return f"Error: {exc}"

        return f"Error: unsupported android_tv action '{action}'."
