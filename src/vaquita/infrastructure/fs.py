import os
from pathlib import Path
import stat
import tempfile


def atomic_write_text(
    target: Path,
    content: str,
    *,
    mode: int | None = None,
    preserve_mode: bool = False,
) -> None:
    """Write UTF-8 text atomically via a same-directory temporary file and rename."""
    target.parent.mkdir(parents=True, exist_ok=True)
    resolved_mode = mode
    if resolved_mode is None and preserve_mode:
        if target.exists():
            resolved_mode = stat.S_IMODE(target.stat().st_mode)
        else:
            current_umask = os.umask(0)
            os.umask(current_umask)
            resolved_mode = 0o666 & ~current_umask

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
        if resolved_mode is not None:
            os.chmod(tmp_path, resolved_mode)
        tmp_path.replace(target)
    except Exception:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise
