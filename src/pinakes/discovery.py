"""File discovery and safe reading for Markdown vaults."""

from __future__ import annotations

import os
from pathlib import Path


DEFAULT_EXCLUDED_DIRS = frozenset({".git", ".obsidian", ".trash", "__pycache__"})


class VaultReadError(RuntimeError):
    """Raised when a discovered vault file cannot be read as UTF-8."""


def discover_markdown_files(
    vault_root: Path,
    *,
    include_extensionless: bool = False,
    excluded_dirs: frozenset[str] = DEFAULT_EXCLUDED_DIRS,
) -> list[Path]:
    """Return deterministic vault-relative Markdown paths."""

    root = vault_root.expanduser().resolve()
    if not root.exists():
        raise FileNotFoundError(f"Vault does not exist: {root}")
    if not root.is_dir():
        raise NotADirectoryError(f"Vault path is not a directory: {root}")

    results: list[Path] = []
    for current_root, directory_names, file_names in os.walk(
        root,
        topdown=True,
        followlinks=False,
    ):
        current_path = Path(current_root)
        directory_names[:] = sorted(
            (
                name
                for name in directory_names
                if name not in excluded_dirs
                and not (current_path / name).is_symlink()
            ),
            key=str.casefold,
        )
        for file_name in sorted(file_names, key=str.casefold):
            path = current_path / file_name
            if _is_markdown_path(path, include_extensionless=include_extensionless):
                results.append(path.relative_to(root))
    return sorted(results, key=lambda item: item.as_posix().lower())


def read_vault_file(vault_root: Path, relative_path: Path) -> str:
    """Read a vault-relative file as UTF-8 with a useful decode error."""

    root = vault_root.expanduser().resolve()
    if relative_path.is_absolute():
        raise ValueError(f"Vault file path must be relative: {relative_path}")

    full_path = (root / relative_path).resolve()
    try:
        full_path.relative_to(root)
    except ValueError as exc:
        raise ValueError(
            f"Vault file path escapes the configured Vault root: {relative_path}"
        ) from exc

    try:
        return full_path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise VaultReadError(f"Could not decode {relative_path.as_posix()} as UTF-8") from exc


def _is_markdown_path(path: Path, *, include_extensionless: bool) -> bool:
    if path.suffix.lower() == ".md":
        return True
    return include_extensionless and path.suffix == ""
