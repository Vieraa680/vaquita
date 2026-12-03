from pathlib import Path
from subprocess import CompletedProcess
from unittest.mock import patch

import pytest

from vaquita.infrastructure.systemd import (
    SystemdServiceError,
    install_user_service,
    render_user_service,
)


def test_render_user_service_includes_host_and_port() -> None:
    unit = render_user_service(host="127.0.0.1", port=9000, executable="/usr/local/bin/vaquita")
    assert "ExecStart=/usr/local/bin/vaquita --serve --host 127.0.0.1 --port 9000" in unit
    assert "[Unit]" in unit
    assert "[Install]" in unit


def test_install_user_service_writes_unit_and_enables(tmp_path: Path) -> None:
    with (
        patch("vaquita.infrastructure.systemd.shutil.which", return_value="/usr/bin/systemctl"),
        patch(
            "vaquita.infrastructure.systemd.subprocess.run",
            return_value=CompletedProcess([], 0, stdout="", stderr=""),
        ) as mock_run,
    ):
        unit_path = install_user_service(
            host="127.0.0.1",
            port=8765,
            service_dir=tmp_path,
            executable="/usr/local/bin/vaquita",
            enable=True,
        )

    assert unit_path == tmp_path / "vaquita.service"
    assert unit_path.is_file()
    assert mock_run.call_count == 2
    assert mock_run.call_args_list[0].args[0] == ["/usr/bin/systemctl", "--user", "daemon-reload"]
    assert mock_run.call_args_list[1].args[0] == [
        "/usr/bin/systemctl",
        "--user",
        "enable",
        "--now",
        "vaquita.service",
    ]


def test_install_user_service_raises_when_systemctl_missing_or_fails(tmp_path: Path) -> None:
    with patch("vaquita.infrastructure.systemd.shutil.which", return_value=None):
        with pytest.raises(SystemdServiceError, match="systemctl"):
            install_user_service(service_dir=tmp_path, executable="/usr/local/bin/vaquita", enable=True)

    with (
        patch("vaquita.infrastructure.systemd.shutil.which", return_value="/usr/bin/systemctl"),
        patch(
            "vaquita.infrastructure.systemd.subprocess.run",
            return_value=CompletedProcess([], 1, stdout="", stderr="bus unavailable"),
        ),
    ):
        with pytest.raises(SystemdServiceError, match="bus unavailable"):
            install_user_service(service_dir=tmp_path, executable="/usr/local/bin/vaquita", enable=True)
