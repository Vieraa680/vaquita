import json
from pathlib import Path
import tempfile
import threading
from typing import Any

from vaquita.memory.base import BaseProfileStore

DEFAULT_PROFILE_PATH = Path.home() / ".config" / "vaquita" / "profile.json"


class UserProfileStore(BaseProfileStore):
    """Persistent user profile and facts store with thread-safe atomic JSON writes."""

    VALID_SECTIONS = ("profile", "preferences", "projects", "facts")

    def __init__(self, path: Path | str | None = None) -> None:
        self.path = Path(path) if path is not None else DEFAULT_PROFILE_PATH
        self._lock = threading.RLock()
        self._last_mtime_ns: int | None = None
        self._data: dict[str, dict[str, Any]] = {
            section: {} for section in self.VALID_SECTIONS
        }
        self.reload()

    def _reload_if_changed_locked(self) -> None:
        try:
            stat = self.path.stat()
        except OSError:
            return
        if self._last_mtime_ns != stat.st_mtime_ns:
            self.reload()

    def reload(self) -> None:
        with self._lock:
            if not self.path.is_file():
                self._last_mtime_ns = None
                return

            try:
                stat = self.path.stat()
                content = self.path.read_text(encoding="utf-8")
                loaded = json.loads(content)
                if isinstance(loaded, dict):
                    fresh: dict[str, dict[str, Any]] = {
                        section: {} for section in self.VALID_SECTIONS
                    }
                    for section in self.VALID_SECTIONS:
                        section_data = loaded.get(section)
                        if isinstance(section_data, dict):
                            fresh[section] = {
                                str(k): v for k, v in section_data.items()
                            }
                    self._data = fresh
                    self._last_mtime_ns = stat.st_mtime_ns
            except (json.JSONDecodeError, OSError):
                pass

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(self._data, indent=2)
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=self.path.parent,
                prefix=f".{self.path.name}.",
                suffix=".tmp",
                delete=False,
            ) as tmp:
                tmp_path = Path(tmp.name)
                tmp.write(payload)
            tmp_path.replace(self.path)
            try:
                self._last_mtime_ns = self.path.stat().st_mtime_ns
            except OSError:
                self._last_mtime_ns = None
        except Exception:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)
            raise

    def get_fact(self, key: str, default: Any = None) -> Any:
        with self._lock:
            self._reload_if_changed_locked()
            for section in self.VALID_SECTIONS:
                if key in self._data[section]:
                    return self._data[section][key]
            return default

    def set_fact(self, key: str, value: Any, section: str = "facts") -> None:
        target_section = section.lower()
        if target_section not in self.VALID_SECTIONS:
            target_section = "facts"

        with self._lock:
            self._reload_if_changed_locked()
            self._data[target_section][str(key)] = value
            self._save()

    def remove_fact(self, key: str, section: str = "facts") -> bool:
        target_section = section.lower()
        with self._lock:
            self._reload_if_changed_locked()
            if target_section in self._data and key in self._data[target_section]:
                del self._data[target_section][key]
                self._save()
                return True
            return False

    def all_facts(self) -> dict[str, Any]:
        with self._lock:
            self._reload_if_changed_locked()
            return {
                section: dict(entries)
                for section, entries in self._data.items()
                if entries
            }

    def format_context(self) -> str:
        with self._lock:
            self._reload_if_changed_locked()
            blocks: list[str] = []

            if self._data["profile"]:
                lines = [f"  - {k}: {v}" for k, v in sorted(self._data["profile"].items())]
                blocks.append("User Profile:\n" + "\n".join(lines))

            if self._data["preferences"]:
                lines = [f"  - {k}: {v}" for k, v in sorted(self._data["preferences"].items())]
                blocks.append("User Preferences:\n" + "\n".join(lines))

            if self._data["projects"]:
                lines = [f"  - {k}: {v}" for k, v in sorted(self._data["projects"].items())]
                blocks.append("Active Projects:\n" + "\n".join(lines))

            if self._data["facts"]:
                lines = [f"  - {k}: {v}" for k, v in sorted(self._data["facts"].items())]
                blocks.append("Known Facts:\n" + "\n".join(lines))

            if not blocks:
                return ""

            return "[User Memory & Profile Context]\n" + "\n\n".join(blocks)
