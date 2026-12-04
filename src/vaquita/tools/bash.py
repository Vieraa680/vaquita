from collections.abc import Callable
import re
import shlex
from typing import Any

from vaquita.core.providers import ToolDefinition
from vaquita.infrastructure.shell import execute_command
from vaquita.tools.base import BaseTool

_CMD_PREFIX = r"(?:^|[;&|\n]\s*)(?:(?:sudo|doas|env|command)(?:\s+(?:-\S+|[A-Za-z_]\w*=\S+))*\s+)*"
_WRAPPER_BINARIES = frozenset({"sudo", "doas", "env", "command", "nohup", "nice", "time"})
_PROTECTED_RM_ROOTS = frozenset(
    {
        "/",
        "/bin",
        "/boot",
        "/dev",
        "/etc",
        "/home",
        "/lib",
        "/lib64",
        "/opt",
        "/proc",
        "/root",
        "/run",
        "/sbin",
        "/sys",
        "/tmp",
        "/usr",
        "/var",
        ".",
        "..",
        "*",
        ".*",
        "~",
        "$HOME",
        "${HOME}",
    }
)
_PROTECTED_RM_PREFIXES = (
    "/bin/",
    "/boot/",
    "/dev/",
    "/etc/",
    "/lib/",
    "/lib64/",
    "/proc/",
    "/root/",
    "/sbin/",
    "/sys/",
    "/usr/",
    "/var/",
    "~/",
    "$HOME/",
    "${HOME}/",
)

_BLOCKED_PATTERNS = [
    rf"{_CMD_PREFIX}mkfs(?:\.\w+)?\b",
    rf"{_CMD_PREFIX}dd\s+if=.*of=/dev/",
    r"(?:>|>>)\s*/dev/(?:sd[a-z]\d*|nvme\d+n\d+(?:p\d+)?|vd[a-z]\d*|hd[a-z]\d*|xvd[a-z]\d*|mmcblk\d+(?:p\d+)?)\b",
    rf"{_CMD_PREFIX}chmod\s+(?:-\S+\s+)*(?:000|777)\s+/(?:bin|boot|dev|etc|lib|proc|root|sbin|sys|usr|var)?(?:\s|$)",
    rf"{_CMD_PREFIX}(?:curl|wget)\b[^|;&\n]*\|\s*(?:(?:sudo|doas|env)\s+)*(?:sh|bash|zsh|dash)\b",
    r":\(\)\s*\{\s*:\s*\|\s*:\s*&\s*\}\s*;\s*:",
    rf"{_CMD_PREFIX}(?:shutdown|reboot|poweroff|init\s+0)\b",
]

_MUTATING_BINARIES = frozenset(
    {
        "rm",
        "rmdir",
        "unlink",
        "kill",
        "pkill",
        "killall",
        "chmod",
        "chown",
        "chgrp",
        "mv",
        "cp",
        "useradd",
        "userdel",
        "usermod",
        "groupadd",
        "groupdel",
        "iptables",
        "ufw",
        "firewall-cmd",
        "tee",
        "truncate",
    }
)
_SYSTEMCTL_MUTATING_ACTIONS = frozenset(
    {"start", "stop", "restart", "reload", "enable", "disable", "mask", "unmask"}
)
_GIT_MUTATING_SUBCOMMANDS = frozenset(
    {"reset", "clean", "checkout", "revert", "push", "rebase", "merge", "commit", "stash"}
)
_GIT_BRANCH_MUTATING_FLAGS = frozenset({"-d", "-D", "--delete", "-m", "-M", "-c", "-C", "--move", "--copy"})
_XARGS_VALUE_FLAGS = frozenset({"-I", "-L", "-n", "-P", "-s", "-d", "-E", "-a", "--max-args", "--max-procs", "--replace", "--delimiter", "--arg-file"})
_READONLY_PKG_SUBCOMMANDS: dict[str, frozenset[str]] = {
    "pip": frozenset({"list", "show", "freeze", "check", "debug", "help", "--version", "-V", "--help", "-h"}),
    "pip3": frozenset({"list", "show", "freeze", "check", "debug", "help", "--version", "-V", "--help", "-h"}),
    "npm": frozenset({"list", "ls", "view", "info", "search", "outdated", "audit", "help", "--version", "-v"}),
    "cargo": frozenset({"check", "test", "clippy", "tree", "metadata", "doc", "help", "--version", "-V"}),
    "apt": frozenset({"list", "show", "search", "policy", "depends", "rdepends", "help", "--version"}),
    "apt-get": frozenset({"--version", "--help", "check"}),
    "dnf": frozenset({"list", "info", "search", "check-update", "repolist", "--version"}),
    "yum": frozenset({"list", "info", "search", "check-update", "repolist", "--version"}),
    "zypper": frozenset({"list-updates", "info", "search", "repos", "lr", "--version"}),
}
_PKG_MANAGERS = frozenset({"pacman", "yay", "paru", *_READONLY_PKG_SUBCOMMANDS.keys()})
_DEV_NULL_REDIRECT_RE = re.compile(r"(?:\d+|&)?>>?\s*/dev/null\b")
_SHELL_SEP_TOKENS = frozenset({";", "&&", "||", "|", "&"})


def _split_unquoted_lines(command: str) -> list[str]:
    lines: list[str] = []
    buf: list[str] = []
    in_single = False
    in_double = False
    escaped = False

    for ch in command:
        if escaped:
            if ch != "\n":
                buf.append("\\")
                buf.append(ch)
            escaped = False
            continue
        if ch == "\\" and not in_single:
            escaped = True
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
            buf.append(ch)
            continue
        if ch == '"' and not in_single:
            in_double = not in_double
            buf.append(ch)
            continue
        if ch == "\n" and not in_single and not in_double:
            part = "".join(buf).strip()
            if part:
                lines.append(part)
            buf = []
            continue
        buf.append(ch)

    if escaped:
        buf.append("\\")
    tail = "".join(buf).strip()
    if tail:
        lines.append(tail)
    return lines


def _extract_command_substitutions(command: str) -> list[str]:
    extracted: list[str] = []
    n = len(command)
    i = 0
    in_single = False
    in_double = False

    while i < n:
        ch = command[i]
        if ch == "\\" and not in_single:
            i += 2
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
            i += 1
            continue
        if ch == '"' and not in_single:
            in_double = not in_double
            i += 1
            continue
        if not in_single and ch == "$" and i + 1 < n and command[i + 1] == "(":
            if i + 2 < n and command[i + 2] == "(":
                i += 3
                continue
            start = i + 2
            depth = 1
            j = start
            sub_single = False
            sub_double = False
            while j < n and depth > 0:
                c = command[j]
                if c == "\\" and not sub_single:
                    j += 2
                    continue
                if c == "'" and not sub_double:
                    sub_single = not sub_single
                elif c == '"' and not sub_single:
                    sub_double = not sub_double
                elif not sub_single and not sub_double:
                    if c == "(":
                        depth += 1
                    elif c == ")":
                        depth -= 1
                j += 1
            if depth == 0:
                inner = command[start : j - 1].strip()
                if inner:
                    extracted.append(inner)
                i = j
                continue
        if not in_single and ch == "`":
            start = i + 1
            j = start
            while j < n:
                if command[j] == "\\":
                    j += 2
                    continue
                if command[j] == "`":
                    inner = command[start:j].strip()
                    if inner:
                        extracted.append(inner)
                    i = j + 1
                    break
                j += 1
            else:
                i += 1
            continue
        i += 1

    return extracted


def _tokenize_shell_segments(command: str) -> list[list[str]]:
    segments: list[list[str]] = []
    for line in _split_unquoted_lines(command):
        lexer = shlex.shlex(line, posix=True, punctuation_chars=";|&<>")
        lexer.whitespace_split = True
        try:
            tokens = list(lexer)
        except ValueError:
            parts = line.split()
            if parts:
                segments.append(parts)
            continue

        current: list[str] = []
        for tok in tokens:
            if tok in _SHELL_SEP_TOKENS:
                if current:
                    segments.append(current)
                    current = []
            else:
                current.append(tok)
        if current:
            segments.append(current)
    return segments


def _unwrap_command_tokens(tokens: list[str]) -> list[str]:
    idx = 0
    while idx < len(tokens):
        tok = tokens[idx]
        if tok in _WRAPPER_BINARIES:
            idx += 1
            while idx < len(tokens) and (tokens[idx].startswith("-") or "=" in tokens[idx]):
                idx += 1
            continue
        if re.match(r"^[A-Za-z_]\w*=", tok):
            idx += 1
            continue
        break
    return tokens[idx:]


def _unwrap_xargs_command(args: list[str]) -> list[str]:
    idx = 0
    while idx < len(args):
        tok = args[idx]
        if tok == "--":
            idx += 1
            break
        if tok in _XARGS_VALUE_FLAGS:
            idx += 2
            continue
        if tok.startswith("-"):
            idx += 1
            continue
        break
    return args[idx:]


def _is_dangerous_rm_target(target: str) -> bool:
    cleaned = target.rstrip("/") or "/"
    if cleaned in _PROTECTED_RM_ROOTS:
        return True
    if target.rstrip("/") == "/tmp" or target in ("/tmp/*", "/tmp/"):
        return True
    if target in ("/home/*", "/home/"):
        return True
    if any(target.startswith(prefix) for prefix in _PROTECTED_RM_PREFIXES):
        return True
    return False


def _is_destructive_segment(tokens: list[str], depth: int = 0) -> bool:
    if depth > 3 or not tokens:
        return False

    cmd = _unwrap_command_tokens(tokens)
    if not cmd:
        return False

    binary = cmd[0].rsplit("/", 1)[-1]
    args = cmd[1:]

    if binary in ("bash", "sh", "zsh", "dash"):
        for i, arg in enumerate(args):
            if arg in ("-c", "-lc") and i + 1 < len(args):
                if is_destructive_command(args[i + 1], _depth=depth + 1):
                    return True

    if binary == "xargs":
        delegated = _unwrap_xargs_command(args)
        if delegated and _is_destructive_segment(delegated, depth=depth + 1):
            return True

    if binary == "rm":
        has_recursive = False
        has_force = False
        targets: list[str] = []
        after_double_dash = False
        for arg in args:
            if not after_double_dash and arg == "--":
                after_double_dash = True
                continue
            if not after_double_dash and arg.startswith("--"):
                if arg == "--recursive":
                    has_recursive = True
                elif arg == "--force":
                    has_force = True
                continue
            if not after_double_dash and arg.startswith("-") and len(arg) > 1:
                if "r" in arg or "R" in arg:
                    has_recursive = True
                if "f" in arg:
                    has_force = True
                continue
            targets.append(arg)
        if has_recursive:
            if any(_is_dangerous_rm_target(t) for t in targets) or (has_force and not targets):
                return True

    if binary == "find":
        if "-delete" in args:
            search_roots = [a for a in args if not a.startswith("-")]
            if any(_is_dangerous_rm_target(r) for r in search_roots):
                return True

    return False


def is_destructive_command(command: str, _depth: int = 0) -> bool:
    if _depth > 3:
        return False
    normalized = command.strip()
    if not normalized:
        return False
    for pattern in _BLOCKED_PATTERNS:
        if re.search(pattern, normalized, re.MULTILINE):
            return True
    for segment in _tokenize_shell_segments(normalized):
        if _is_destructive_segment(segment, depth=_depth):
            return True
    for subcmd in _extract_command_substitutions(normalized):
        if is_destructive_command(subcmd, _depth=_depth + 1):
            return True
    return False


def _has_file_redirection(command: str) -> bool:
    cleaned = _DEV_NULL_REDIRECT_RE.sub("", command.strip())
    lexer = shlex.shlex(cleaned, posix=True, punctuation_chars=";|&<>")
    lexer.whitespace_split = True
    try:
        tokens = list(lexer)
    except ValueError:
        return bool(re.search(r"(?:^|[^<])>(?:[^>]|$)|>>", cleaned))

    for i, tok in enumerate(tokens):
        if tok in (">", ">>", "&>", "&>>"):
            next_tok = tokens[i + 1] if i + 1 < len(tokens) else ""
            if next_tok != "/dev/null":
                return True
        elif re.match(r"^\d+>>?$", tok):
            next_tok = tokens[i + 1] if i + 1 < len(tokens) else ""
            if next_tok != "/dev/null" and not next_tok.startswith("&"):
                return True
    return False


def _is_pacman_readonly(args: list[str]) -> bool:
    if not args:
        return True
    first = args[0]
    if first in ("-V", "--version", "-h", "--help"):
        return True
    if first.startswith("-Q") or first.startswith("-F"):
        return True
    if first.startswith("-S") and any(flag in first[2:] for flag in ("s", "i", "l", "g")):
        if not any(flag in first[2:] for flag in ("y", "u")):
            return True
    return False


def _is_mutating_segment(segment: list[str], depth: int = 0) -> bool:
    if depth > 3 or not segment:
        return False
    cmd = _unwrap_command_tokens(segment)
    if not cmd:
        return False
    binary = cmd[0].rsplit("/", 1)[-1]
    args = cmd[1:]

    if binary in _MUTATING_BINARIES:
        return True
    if binary in ("bash", "sh", "zsh", "dash"):
        for i, arg in enumerate(args):
            if arg in ("-c", "-lc") and i + 1 < len(args):
                if is_mutating_command(args[i + 1], _depth=depth + 1):
                    return True
    if binary == "xargs":
        delegated = _unwrap_xargs_command(args)
        if delegated and _is_mutating_segment(delegated, depth=depth + 1):
            return True
    if binary == "systemctl":
        non_flags = [a for a in args if not a.startswith("-")]
        if non_flags and non_flags[0] in _SYSTEMCTL_MUTATING_ACTIONS:
            return True
    if binary == "git":
        non_flags = [a for a in args if not a.startswith("-")]
        if non_flags and non_flags[0] in _GIT_MUTATING_SUBCOMMANDS:
            return True
        if non_flags and non_flags[0] == "branch":
            if any(a in _GIT_BRANCH_MUTATING_FLAGS for a in args):
                return True
    if binary == "sed":
        if any(a == "-i" or a.startswith("-i") or a == "--in-place" for a in args):
            return True
    if binary in _PKG_MANAGERS:
        if binary in ("pacman", "yay", "paru"):
            if not _is_pacman_readonly(args):
                return True
        else:
            readonly = _READONLY_PKG_SUBCOMMANDS.get(binary, frozenset())
            first_arg = args[0] if args else ""
            if first_arg and first_arg not in readonly:
                return True

    return False


def is_mutating_command(command: str, _depth: int = 0) -> bool:
    if _depth > 3:
        return False
    stripped = command.strip()
    if not stripped:
        return False

    if _has_file_redirection(stripped):
        return True

    for segment in _tokenize_shell_segments(stripped):
        if _is_mutating_segment(segment, depth=_depth):
            return True

    for subcmd in _extract_command_substitutions(stripped):
        if is_mutating_command(subcmd, _depth=_depth + 1):
            return True

    return False


class BashTool(BaseTool):
    def __init__(
        self,
        timeout: float = 30.0,
        max_lines: int = 60,
        max_chars: int = 3000,
        confirm_fn: Callable[[str], bool] | None = None,
    ) -> None:
        self.timeout = timeout
        self.max_lines = max_lines
        self.max_chars = max_chars
        self.confirm_fn = confirm_fn

    @property
    def definition(self) -> ToolDefinition:
        return ToolDefinition(
            name="bash",
            description="Execute a bash command on the Linux host system and retrieve its output.",
            parameters={
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "The exact bash command line to run.",
                    }
                },
                "required": ["command"],
            },
        )

    def _is_destructive(self, command: str) -> bool:
        return is_destructive_command(command)

    def _truncate(self, text: str) -> str:
        clean_text = text.strip()
        if not clean_text:
            return clean_text

        lines = clean_text.splitlines()
        if len(lines) > self.max_lines:
            head_count = max(1, int(self.max_lines * 0.6))
            tail_count = max(1, self.max_lines - head_count)
            omitted = len(lines) - (head_count + tail_count)
            if omitted > 0:
                head = lines[:head_count]
                tail = lines[-tail_count:]
                notice = f"[... {omitted} lines omitted to conserve tokens ...]"
                clean_text = "\n".join(head + [notice] + tail)

        if len(clean_text) > self.max_chars:
            half = max(10, (self.max_chars - 60) // 2)
            notice = "\n[... content truncated to conserve tokens ...]\n"
            clean_text = clean_text[:half] + notice + clean_text[-half:]

        return clean_text

    def execute(self, command: str = "", **kwargs: Any) -> str:
        if not command.strip():
            return "Error: Empty command provided."

        if self._is_destructive(command):
            return "Execution blocked: Potentially destructive host command detected."

        if self.confirm_fn and is_mutating_command(command):
            approved = self.confirm_fn(command)
            if not approved:
                return f"Execution cancelled by user for command: '{command}'"

        result = execute_command(command, timeout=self.timeout)

        if result.timed_out:
            stderr_msg = self._truncate(result.stderr)
            return f"Command timed out after {self.timeout}s: {stderr_msg}"

        stdout_clean = self._truncate(result.stdout)
        stderr_clean = self._truncate(result.stderr)

        if result.exit_code != 0:
            error_details = []
            if stderr_clean:
                error_details.append(f"stderr: {stderr_clean}")
            if stdout_clean:
                error_details.append(f"stdout: {stdout_clean}")
            msg = "\n".join(error_details) or "no error output provided"
            return f"Command failed with exit code {result.exit_code}:\n{msg}"

        return stdout_clean if stdout_clean else "Command executed successfully with no output."
