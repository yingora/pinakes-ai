import json
from dataclasses import replace
from pathlib import Path

import pytest

from pinakes import index_state
from pinakes.index_state import (
    INDEX_STATE_SCHEMA_VERSION,
    DocumentIndexState,
    IndexConfiguration,
    IndexState,
    IndexStateCompatibilityError,
    IndexStateError,
    load_index_state,
    save_index_state,
)


def make_configuration(**overrides: object) -> IndexConfiguration:
    values: dict[str, object] = {
        "index_schema_version": "2",
        "search_text_version": "1",
        "embedding_model": "fake-model",
        "collection_name": "test-collection",
        "max_chunk_chars": 2000,
        "overlap_chars": 250,
        "include_extensionless": False,
    }
    values.update(overrides)
    return IndexConfiguration.create(**values)  # type: ignore[arg-type]


def make_state() -> IndexState:
    return IndexState(
        configuration=make_configuration(),
        documents={
            "notes/a.md": DocumentIndexState(
                content_hash="hash-a",
                doc_id="doc-a",
                chunk_ids=("chunk-a1", "chunk-a2"),
            ),
            "empty.md": DocumentIndexState(
                content_hash="hash-empty",
                doc_id="doc-empty",
                chunk_ids=(),
            ),
        },
        last_successful_update="2026-08-18T12:00:00Z",
        vault_root="C:/vault",
    )


def test_state_serialization_round_trip_is_deterministic(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "index-state.json"
    state = make_state()

    save_index_state(state, path)
    first_text = path.read_text(encoding="utf-8")
    loaded = load_index_state(path)
    save_index_state(loaded, path)

    assert loaded == state
    assert path.read_text(encoding="utf-8") == first_text
    assert list(json.loads(first_text)["documents"]) == ["empty.md", "notes/a.md"]


def test_configuration_fingerprint_is_deterministic() -> None:
    first = make_configuration()
    second = make_configuration()

    assert first.config_fingerprint == second.config_fingerprint
    assert len(first.config_fingerprint) == 64


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("index_schema_version", "3"),
        ("search_text_version", "2"),
        ("embedding_model", "other-model"),
        ("collection_name", "other-collection"),
        ("max_chunk_chars", 1000),
        ("overlap_chars", 0),
        ("include_extensionless", True),
    ],
)
def test_fingerprint_changes_for_every_relevant_setting(field: str, value: object) -> None:
    assert (
        make_configuration(**{field: value}).config_fingerprint
        != make_configuration().config_fingerprint
    )


def test_corrupt_state_fails_clearly(tmp_path: Path) -> None:
    path = tmp_path / "index-state.json"
    path.write_text("{broken", encoding="utf-8")

    with pytest.raises(IndexStateError, match="Could not parse index-state"):
        load_index_state(path)


def test_tampered_configuration_fingerprint_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "index-state.json"
    payload = make_state().to_dict()
    payload["configuration"]["max_chunk_chars"] = 1000  # type: ignore[index]
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(IndexStateError, match="fingerprint.*invalid"):
        load_index_state(path)


def test_unsupported_state_schema_version_fails_clearly(tmp_path: Path) -> None:
    path = tmp_path / "index-state.json"
    payload = make_state().to_dict()
    payload["state_schema_version"] = "999"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(IndexStateCompatibilityError, match="Unsupported.*--rebuild"):
        load_index_state(path)


def test_atomic_write_failure_preserves_previous_complete_json(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "index-state.json"
    original = make_state()
    save_index_state(original, path)

    def fail_replace(source: Path, destination: Path) -> None:
        raise OSError("simulated replace failure")

    monkeypatch.setattr(index_state.os, "replace", fail_replace)
    updated = replace(original, last_successful_update="2026-08-18T13:00:00Z")

    with pytest.raises(OSError, match="simulated"):
        save_index_state(updated, path)

    assert load_index_state(path) == original
    assert list(tmp_path.glob("*.tmp")) == []
    assert json.loads(path.read_text(encoding="utf-8"))["state_schema_version"] == INDEX_STATE_SCHEMA_VERSION
