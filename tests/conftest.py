"""Project-wide pytest configuration."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Protocol

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class _PytestOption(Protocol):
    basetemp: Path | str | None


class _PytestConfig(Protocol):
    option: _PytestOption


def _new_session_basetemp(project_root: Path = PROJECT_ROOT) -> Path:
    """Return a unique, not-yet-created project-local pytest directory."""

    runs_root = project_root.resolve() / ".pytest-runs"
    runs_root.mkdir(parents=True, exist_ok=True)
    while True:
        candidate = runs_root / f"run-{uuid.uuid4()}"
        if not candidate.exists():
            return candidate


def _configure_session_basetemp(
    config: _PytestConfig,
    *,
    project_root: Path = PROJECT_ROOT,
) -> Path | str:
    """Set a unique default while preserving an explicit ``--basetemp``."""

    if config.option.basetemp is not None:
        return config.option.basetemp

    basetemp = _new_session_basetemp(project_root)
    config.option.basetemp = basetemp
    return basetemp


@pytest.hookimpl(tryfirst=True)
def pytest_configure(config: pytest.Config) -> None:
    """Choose basetemp before pytest's tmp-path factory is initialized."""

    _configure_session_basetemp(config)
