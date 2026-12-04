from collections.abc import Callable
import os
from pathlib import Path
import re
import stat
import subprocess
import tempfile
from typing import Any

from vaquita.core.providers import ToolDefinition
from vaquita.infrastructure.process import find_binary
from vaquita.tools.base import BaseTool

_SKIP_DIRS = frozenset({".git", ".venv", "__pycache__", "node_modules", "target"})
_MAX_OUTPUT_CHARS = 8000
_DEFAULT_LINE_WINDOW = 200
_MAX_SEARCH_FILE_BYTES = 2 * 1024 * 1024
_MAX_WRITE_CHARS = 200_000
_PROTECTED_ROOTS = (
    Path("/etc"),
    Path("/boot"),
    Path("/bin"),
    Path("/sbin"),
    Path("/usr"),
    Path("/lib"),
    Path("/lib64"),
    Path("/proc"),
    Path("/sys"),
    Path("/dev"),
)


def _is_binary_file(path: Path) -> bool:
    with path.open("rb") as handle:
        sample = handle.read(8192)
    return b"\x00" in sample


def _is_sensitive_secret_path(target: Path) -> bool:
    expanded = target.expanduser()
    resolved = expanded.resolve(strict=False)
    if resolved.parent.parent == Path("/proc") and resolved.name == "environ":
        return True

    home = Path.home().resolve(strict=False)
    sensitive_user_paths = (
        home / ".ssh",
        home / ".gnupg",
        home / ".config" / "vaquita" / ".env",
        home / ".config" / "vaquita" / "daemon.token",
    )
    for sensitive in sensitive_user_paths:
        if resolved == sensitive or sensitive in resolved.parents:
            return True
    return False


def _is_protected_path(target: Path) -> bool:
    resolved = target.expanduser().resolve(strict=False)
    if resolved == Path("/"):
        return True
    for protected in _PROTECTED_ROOTS:
        if resolved == protected or protected in resolved.parents:
            return True
    return _is_sensitive_secret_path(target)


def _atomic_write_text(target: Path, content: str) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    existing_mode: int | None = None
    if target.exists():
        existing_mode = stat.S_IMODE(target.stat().st_mode)

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp:
            tmp_path = Path(tmp.name)
            tmp.write(content)
        if existing_mode is not None:
            os.chmod(tmp_path, existing_mode)
        else:
            current_umask = os.umask(0)
            os.umask(current_umask)
            os.chmod(tmp_path, 0o666 & ~current_umask)
        tmp_path.replace(target)
    except Exception:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise


class ReadFileTool(BaseTool):
    """Read-only tool to inspect text files by line range without shell overhead."""

    @property
    def definition(self) -> ToolDefinition:
        return ToolDefinition(
            name="read_file",
            description="Read a text file from disk with optional start_line and end_line (1-indexed).",
            parameters={
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Path to the file to read.",
                    },
                    "start_line": {
                        "type": "integer",
                        "description": "1-indexed start line (default: 1).",
                    },
                    "end_line": {
                        "type": "integer",
                        "description": "1-indexed end line inclusive (optional).",
                    },
                },
                "required": ["path"],
            },
        )

    def execute(self, **kwargs: Any) -> str:
        raw_path = str(kwargs.get("path", "")).strip()
        if not raw_path:
            return "Error: path must not be empty."

        target = Path(raw_path).expanduser()
        if _is_sensitive_secret_path(target):
            return f"Execution blocked: refusing to read sensitive path '{raw_path}'."
        if not target.exists():
            return f"Error: file '{raw_path}' does not exist."
        if not target.is_file():
            return f"Error: '{raw_path}' is not a regular file."

        try:
            start_line = max(1, int(kwargs.get("start_line") or 1))
            raw_end = kwargs.get("end_line")
            end_line = int(raw_end) if raw_end is not None else (start_line + _DEFAULT_LINE_WINDOW - 1)
        except (TypeError, ValueError):
            return "Error: start_line and end_line must be integers."
        if end_line < start_line:
            return "Error: end_line must be >= start_line."

        try:
            if _is_binary_file(target):
                return f"Error: '{raw_path}' appears to be a binary file."

            formatted: list[str] = []
            total_chars = 0
            total_lines = 0
            truncated = False

            with target.open("r", encoding="utf-8", errors="replace") as handle:
                for lineno, raw_line in enumerate(handle, start=1):
                    total_lines = lineno
                    if lineno < start_line:
                        continue
                    if lineno > end_line:
                        break
                    entry = f"{lineno}: {raw_line.rstrip('\r\n')}"
                    formatted.append(entry)
                    total_chars += len(entry) + 1
                    if total_chars > _MAX_OUTPUT_CHARS:
                        truncated = True
                        break
        except OSError as exc:
            return f"Error reading '{raw_path}': {exc}"

        if not formatted:
            return f"(empty range: file has {total_lines} lines)"

        output = "\n".join(formatted)
        if truncated or len(output) > _MAX_OUTPUT_CHARS:
            return output[:_MAX_OUTPUT_CHARS] + "\n... (truncated)"
        return output


class SearchFilesTool(BaseTool):
    """Read-only tool to search for text patterns across files in a directory."""

    @property
    def definition(self) -> ToolDefinition:
        return ToolDefinition(
            name="search_files",
            description="Search for a text or regex pattern across files in a directory.",
            parameters={
                "type": "object",
                "properties": {
                    "pattern": {
                        "type": "string",
                        "description": "Text or regex pattern to search for.",
                    },
                    "directory": {
                        "type": "string",
                        "description": "Root directory to search (default: current directory).",
                    },
                    "max_results": {
                        "type": "integer",
                        "description": "Maximum number of matching lines (default: 30).",
                    },
                },
                "required": ["pattern"],
            },
        )

    @staticmethod
    def _search_with_ripgrep(
        pattern: str,
        root: Path,
        max_results: int,
    ) -> str | None:
        rg_bin = find_binary("rg")
        if rg_bin is None:
            return None

        cmd = [
            rg_bin,
            "--no-heading",
            "--with-filename",
            "--line-number",
            "--color",
            "never",
            "--ignore-case",
            "--max-filesize",
            "2M",
            "--glob",
            "!.git",
            "--glob",
            "!.venv",
            "--glob",
            "!__pycache__",
            "--glob",
            "!node_modules",
            "--glob",
            "!target",
            "--glob",
            "!.ssh",
            "--glob",
            "!.gnupg",
            "--glob",
            "!daemon.token",
            "--",
            pattern,
            ".",
        ]
        try:
            proc = subprocess.run(
                cmd,
                cwd=root,
                capture_output=True,
                text=True,
                timeout=10.0,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            return None

        if proc.returncode == 1:
            return "No matches found."
        if proc.returncode != 0:
            return None

        matches: list[str] = []
        for raw_line in proc.stdout.splitlines():
            clean = raw_line[2:] if raw_line.startswith("./") else raw_line
            parts = clean.split(":", 2)
            if len(parts) == 3:
                if _is_sensitive_secret_path(root / parts[0]):
                    continue
                matches.append(f"{parts[0]}:{parts[1]}: {parts[2].strip()}")
            else:
                matches.append(clean.strip())
            if len(matches) >= max_results:
                break
        return "\n".join(matches) if matches else "No matches found."

    def execute(self, **kwargs: Any) -> str:
        pattern = str(kwargs.get("pattern", "")).strip()
        if not pattern:
            return "Error: pattern must not be empty."

        raw_dir = str(kwargs.get("directory") or ".").strip()
        root = Path(raw_dir).expanduser()
        if _is_sensitive_secret_path(root):
            return f"Execution blocked: refusing to search sensitive path '{raw_dir}'."
        if not root.is_dir():
            return f"Error: '{raw_dir}' is not a directory."

        try:
            max_results = max(1, min(100, int(kwargs.get("max_results") or 30)))
        except (TypeError, ValueError):
            return "Error: max_results must be an integer."

        rg_result = self._search_with_ripgrep(pattern, root, max_results)
        if rg_result is not None:
            return rg_result

        try:
            regex = re.compile(pattern, re.IGNORECASE)
        except re.error:
            regex = re.compile(re.escape(pattern), re.IGNORECASE)

        matches: list[str] = []
        for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
            current_dir = Path(dirpath)
            dirnames[:] = sorted(
                d
                for d in dirnames
                if d not in _SKIP_DIRS and not _is_sensitive_secret_path(current_dir / d)
            )
            for filename in sorted(filenames):
                path = current_dir / filename
                try:
                    if _is_sensitive_secret_path(path):
                        continue
                    if not path.is_file() or path.stat().st_size > _MAX_SEARCH_FILE_BYTES:
                        continue
                    if _is_binary_file(path):
                        continue
                    with path.open("r", encoding="utf-8", errors="strict") as handle:
                        for lineno, line in enumerate(handle, start=1):
                            if regex.search(line):
                                rel = path.relative_to(root)
                                matches.append(f"{rel}:{lineno}: {line.strip()}")
                                if len(matches) >= max_results:
                                    return "\n".join(matches)
                except (UnicodeDecodeError, OSError):
                    continue

        return "\n".join(matches) if matches else "No matches found."


class WriteFileTool(BaseTool):
    """Guarded tool to create or overwrite text files atomically with confirmation."""

    def __init__(self, confirm_fn: Callable[[str], bool] | None = None) -> None:
        self.confirm_fn = confirm_fn

    @property
    def definition(self) -> ToolDefinition:
        return ToolDefinition(
            name="write_file",
            description=(
                "Create a new text file or overwrite an existing one (set overwrite=true to replace existing files)."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Target file path to write.",
                    },
                    "content": {
                        "type": "string",
                        "description": "Full UTF-8 text content to write.",
                    },
                    "overwrite": {
                        "type": "boolean",
                        "description": "Allow overwriting an existing file (default: false).",
                    },
                },
                "required": ["path", "content"],
            },
        )

    def execute(self, **kwargs: Any) -> str:
        raw_path = str(kwargs.get("path", "")).strip()
        if not raw_path:
            return "Error: path must not be empty."

        raw_content = kwargs.get("content")
        if raw_content is None:
            return "Error: content must not be None."
        content = str(raw_content)
        if len(content) > _MAX_WRITE_CHARS:
            return f"Error: content exceeds maximum allowed length ({_MAX_WRITE_CHARS} chars)."

        target = Path(raw_path).expanduser()
        if _is_protected_path(target):
            return f"Execution blocked: refusing to write protected system path '{raw_path}'."
        if target.exists() and target.is_dir():
            return f"Error: '{raw_path}' is a directory."

        overwrite = bool(kwargs.get("overwrite", False))
        if target.exists() and not overwrite:
            return (
                f"Error: file '{raw_path}' already exists. "
                "Use edit_file for targeted changes or pass overwrite=true."
            )

        action_label = f"write_file {target} ({len(content)} chars)"
        if self.confirm_fn and not self.confirm_fn(action_label):
            return f"Execution cancelled by user for: '{action_label}'"

        try:
            _atomic_write_text(target, content)
        except OSError as exc:
            return f"Error writing '{raw_path}': {exc}"
        return f"Wrote {len(content)} characters to '{target}'."


class EditFileTool(BaseTool):
    """Guarded tool for exact text replacements inside existing UTF-8 files."""

    def __init__(self, confirm_fn: Callable[[str], bool] | None = None) -> None:
        self.confirm_fn = confirm_fn

    @property
    def definition(self) -> ToolDefinition:
        return ToolDefinition(
            name="edit_file",
            description=(
                "Replace exact text in an existing file atomically. "
                "Fails if old_text matches multiple locations unless replace_all=true."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Path to the existing text file to edit.",
                    },
                    "old_text": {
                        "type": "string",
                        "description": "Exact existing text to replace.",
                    },
                    "new_text": {
                        "type": "string",
                        "description": "Replacement text.",
                    },
                    "replace_all": {
                        "type": "boolean",
                        "description": "Replace all occurrences instead of requiring a unique match (default: false).",
                    },
                },
                "required": ["path", "old_text", "new_text"],
            },
        )

    def execute(self, **kwargs: Any) -> str:
        raw_path = str(kwargs.get("path", "")).strip()
        if not raw_path:
            return "Error: path must not be empty."

        old_text = kwargs.get("old_text")
        new_text = kwargs.get("new_text")
        if old_text is None or str(old_text) == "":
            return "Error: old_text must not be empty."
        if new_text is None:
            return "Error: new_text must not be None."

        old_str = str(old_text)
        new_str = str(new_text)
        if old_str == new_str:
            return "Error: new_text must differ from old_text."

        target = Path(raw_path).expanduser()
        if _is_protected_path(target):
            return f"Execution blocked: refusing to edit protected system path '{raw_path}'."
        if not target.exists():
            return f"Error: file '{raw_path}' does not exist."
        if not target.is_file():
            return f"Error: '{raw_path}' is not a regular file."

        try:
            if _is_binary_file(target):
                return f"Error: '{raw_path}' appears to be a binary file."
            original = target.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError) as exc:
            return f"Error reading '{raw_path}': {exc}"

        occurrences = original.count(old_str)
        if occurrences == 0:
            return f"Error: old_text not found in '{raw_path}'."

        replace_all = bool(kwargs.get("replace_all", False))
        if occurrences > 1 and not replace_all:
            return (
                f"Error: old_text matches {occurrences} locations in '{raw_path}'. "
                "Provide more surrounding context or set replace_all=true."
            )

        applied_count = occurrences if replace_all else 1
        updated = original.replace(old_str, new_str) if replace_all else original.replace(old_str, new_str, 1)

        plural = "s" if applied_count != 1 else ""
        action_label = f"edit_file {target} ({applied_count} replacement{plural})"
        if self.confirm_fn and not self.confirm_fn(action_label):
            return f"Execution cancelled by user for: '{action_label}'"

        try:
            _atomic_write_text(target, updated)
        except OSError as exc:
            return f"Error writing '{raw_path}': {exc}"
        return f"Edited '{target}' ({applied_count} replacement{plural} applied)."
