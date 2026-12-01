from pathlib import Path
from unittest.mock import patch

from vaquita.tools.files import ReadFileTool, SearchFilesTool


def test_read_file_tool_reads_line_ranges_and_handles_errors(tmp_path: Path) -> None:
    sample = tmp_path / "notes.txt"
    sample.write_text("alpha\nbeta\ngamma\ndelta\n", encoding="utf-8")

    tool = ReadFileTool()
    out = tool.execute(path=str(sample), start_line=2, end_line=3)
    assert out == "2: beta\n3: gamma"

    missing = tool.execute(path=str(tmp_path / "nope.txt"))
    assert missing.startswith("Error:")

    bad_range = tool.execute(path=str(sample), start_line=4, end_line=2)
    assert bad_range.startswith("Error:")

    bad_type = tool.execute(path=str(sample), start_line="not_an_int")
    assert bad_type.startswith("Error:")


def test_read_file_tool_rejects_binary_file(tmp_path: Path) -> None:
    binary = tmp_path / "blob.bin"
    binary.write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR")

    tool = ReadFileTool()
    out = tool.execute(path=str(binary))
    assert "binary file" in out


def test_search_files_tool_finds_matches_and_prunes_ignored_dirs(tmp_path: Path) -> None:
    (tmp_path / "app.py").write_text("def hello():\n    return 'vaquita'\n", encoding="utf-8")
    git_dir = tmp_path / ".git"
    git_dir.mkdir()
    (git_dir / "config").write_text("vaquita\n", encoding="utf-8")
    nm_dir = tmp_path / "node_modules" / "pkg"
    nm_dir.mkdir(parents=True)
    (nm_dir / "index.js").write_text("vaquita\n", encoding="utf-8")

    tool = SearchFilesTool()
    found = tool.execute(pattern="vaquita", directory=str(tmp_path))
    assert "app.py:2: return 'vaquita'" in found
    assert ".git" not in found
    assert "node_modules" not in found

    with patch.object(Path, "rglob", side_effect=AssertionError("rglob should not be used")):
        assert "app.py:2:" in tool.execute(pattern="vaquita", directory=str(tmp_path))

    none_found = tool.execute(pattern="nonexistent_xyz", directory=str(tmp_path))
    assert none_found == "No matches found."
