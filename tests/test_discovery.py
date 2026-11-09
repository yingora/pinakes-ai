from pathlib import Path

import pytest

from pinakes import discovery
from pinakes.discovery import VaultReadError, discover_markdown_files, read_vault_file


def test_excludes_default_internal_directories(tmp_path: Path) -> None:
    (tmp_path / ".git").mkdir()
    (tmp_path / ".obsidian").mkdir()
    (tmp_path / "notes").mkdir()
    (tmp_path / ".git" / "hidden.md").write_text("no", encoding="utf-8")
    (tmp_path / ".obsidian" / "hidden.md").write_text("no", encoding="utf-8")
    (tmp_path / "notes" / "visible.md").write_text("yes", encoding="utf-8")

    assert discover_markdown_files(tmp_path) == [Path("notes/visible.md")]


def test_excluded_directories_are_pruned_before_descent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_walk(
        root: Path,
        *,
        topdown: bool,
        followlinks: bool,
    ):
        directories = [".git", "notes"]
        yield str(root), directories, []
        assert directories == ["notes"]
        yield str(Path(root) / "notes"), [], ["visible.md"]

    monkeypatch.setattr(discovery.os, "walk", fake_walk)

    assert discover_markdown_files(tmp_path) == [Path("notes/visible.md")]


def test_deterministic_path_ordering(tmp_path: Path) -> None:
    (tmp_path / "b.md").write_text("b", encoding="utf-8")
    (tmp_path / "a.md").write_text("a", encoding="utf-8")
    (tmp_path / "folder").mkdir()
    (tmp_path / "folder" / "c.md").write_text("c", encoding="utf-8")

    assert discover_markdown_files(tmp_path) == [Path("a.md"), Path("b.md"), Path("folder/c.md")]


def test_extensionless_files_are_optional(tmp_path: Path) -> None:
    (tmp_path / "README").write_text("# Read me", encoding="utf-8")

    assert discover_markdown_files(tmp_path) == []
    assert discover_markdown_files(tmp_path, include_extensionless=True) == [Path("README")]


def test_read_vault_file_reports_decode_errors(tmp_path: Path) -> None:
    bad = tmp_path / "bad.md"
    bad.write_bytes(b"\xff\xfe\x00")

    with pytest.raises(VaultReadError, match="bad.md"):
        read_vault_file(tmp_path, Path("bad.md"))


def test_valid_nested_vault_file_is_read(tmp_path: Path) -> None:
    nested = tmp_path / "notes" / "run.md"
    nested.parent.mkdir()
    nested.write_text("safe content", encoding="utf-8")

    assert read_vault_file(tmp_path, Path("notes/run.md")) == "safe content"


def test_parent_path_escape_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="escapes.*Vault root"):
        read_vault_file(tmp_path, Path("../secret.md"))


def test_absolute_external_path_is_rejected(tmp_path: Path) -> None:
    external = tmp_path.parent / "external.md"

    with pytest.raises(ValueError, match="must be relative"):
        read_vault_file(tmp_path, external.resolve())


def test_external_file_symlink_is_rejected(tmp_path: Path) -> None:
    external = tmp_path.parent / "external-target.md"
    external.write_text("external secret", encoding="utf-8")
    link = tmp_path / "external-link.md"
    try:
        link.symlink_to(external)
    except (NotImplementedError, OSError):
        pytest.skip("file symlinks are unavailable in this Windows environment")

    with pytest.raises(ValueError, match="escapes.*Vault root"):
        read_vault_file(tmp_path, Path("external-link.md"))
