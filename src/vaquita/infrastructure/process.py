import shutil
import subprocess


def find_binary(name: str) -> str | None:
    return shutil.which(name)


def run_argv(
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


def run_argv_stdin_devnull(
    args: list[str],
    text: str,
    *,
    timeout: float = 5.0,
) -> int:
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


def spawn_detached(args: list[str]) -> None:
    subprocess.Popen(
        args,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
