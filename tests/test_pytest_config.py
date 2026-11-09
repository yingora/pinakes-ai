from pathlib import Path
from types import SimpleNamespace
from uuid import UUID

import conftest
from conftest import _configure_session_basetemp, _new_session_basetemp


def _config(basetemp: Path | str | None = None) -> SimpleNamespace:
    return SimpleNamespace(option=SimpleNamespace(basetemp=basetemp))


def test_generated_paths_are_unique_and_under_project_runs_directory(
    tmp_path: Path,
) -> None:
    first = _new_session_basetemp(tmp_path)
    second = _new_session_basetemp(tmp_path)

    assert first != second
    assert first.parent == tmp_path.resolve() / ".pytest-runs"
    assert second.parent == first.parent
    assert first.name.startswith("run-")
    assert second.name.startswith("run-")
    assert not first.exists()
    assert not second.exists()


def test_explicit_basetemp_is_preserved_without_creating_runs_directory(
    tmp_path: Path,
) -> None:
    explicit = tmp_path / "custom-temp"
    config = _config(explicit)

    selected = _configure_session_basetemp(config, project_root=tmp_path)

    assert selected == explicit
    assert config.option.basetemp == explicit
    assert not (tmp_path / ".pytest-runs").exists()


def test_existing_run_directory_is_not_deleted(tmp_path: Path) -> None:
    existing_id = UUID(int=1)
    fresh_id = UUID(int=2)
    existing = tmp_path / ".pytest-runs" / f"run-{existing_id}"
    existing.mkdir(parents=True)
    marker = existing / "keep.txt"
    marker.write_text("keep", encoding="utf-8")
    generated_ids = iter((existing_id, fresh_id))

    config = _config()
    original_uuid4 = conftest.uuid.uuid4
    conftest.uuid.uuid4 = lambda: next(generated_ids)
    try:
        selected = _configure_session_basetemp(config, project_root=tmp_path)
    finally:
        conftest.uuid.uuid4 = original_uuid4

    assert marker.read_text(encoding="utf-8") == "keep"
    assert existing.exists()
    assert selected == tmp_path.resolve() / ".pytest-runs" / f"run-{fresh_id}"
    assert not Path(selected).exists()
