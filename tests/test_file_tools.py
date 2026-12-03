from pathlib import Path
from unittest.mock import MagicMock, patch

from vaquita.tools.files import (
    EditFileTool,
    ReadFileTool,
    SearchFilesTool,
    WriteFileTool,
)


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


def test_write_file_tool_atomic_overwrite_protected_and_confirm(tmp_path: Path) -> None:
    target = tmp_path / "sub" / "hello.txt"
    confirm = MagicMock(return_value=True)
    tool = WriteFileTool(confirm_fn=confirm)

    assert "Execution blocked" in tool.execute(path="/etc/hosts", content="nope", overwrite=True)
    confirm.assert_not_called()

    created = tool.execute(path=str(target), content="hola mundo\n")
    assert "Wrote" in created
    assert target.read_text(encoding="utf-8") == "hola mundo\n"
    assert confirm.call_count == 1

    # Refuse overwrite unless overwrite=True
    refused = tool.execute(path=str(target), content="nuevo")
    assert "already exists" in refused

    # Rejection via confirm_fn
    reject_tool = WriteFileTool(confirm_fn=lambda _: False)
    cancelled = reject_tool.execute(path=str(target), content="nuevo", overwrite=True)
    assert "cancelled" in cancelled
    assert target.read_text(encoding="utf-8") == "hola mundo\n"

    # Explicit overwrite approved
    overwritten = tool.execute(path=str(target), content="nuevo\n", overwrite=True)
    assert "Wrote" in overwritten
    assert target.read_text(encoding="utf-8") == "nuevo\n"


def test_edit_file_tool_exact_ambiguous_replace_all_and_guards(tmp_path: Path) -> None:
    sample = tmp_path / "config.txt"
    sample.write_text("foo = 1\nbar = 2\nfoo = 3\n", encoding="utf-8")

    confirm = MagicMock(return_value=True)
    tool = EditFileTool(confirm_fn=confirm)

    assert "Execution blocked" in tool.execute(path="/etc/passwd", old_text="a", new_text="b")
    assert "not found" in tool.execute(path=str(sample), old_text="missing", new_text="x")

    ambiguous = tool.execute(path=str(sample), old_text="foo", new_text="baz")
    assert "matches 2 locations" in ambiguous

    unique_ok = tool.execute(path=str(sample), old_text="bar = 2", new_text="bar = 20")
    assert "1 replacement applied" in unique_ok
    assert "bar = 20" in sample.read_text(encoding="utf-8")

    all_ok = tool.execute(path=str(sample), old_text="foo", new_text="qux", replace_all=True)
    assert "2 replacements applied" in all_ok
    assert sample.read_text(encoding="utf-8") == "qux = 1\nbar = 20\nqux = 3\n"

    reject_tool = EditFileTool(confirm_fn=lambda _: False)
    cancelled = reject_tool.execute(path=str(sample), old_text="bar = 20", new_text="bar = 99")
    assert "cancelled" in cancelled
    assert "bar = 20" in sample.read_text(encoding="utf-8")
