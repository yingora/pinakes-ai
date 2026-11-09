"""Versioned persistent state for document-level incremental indexing."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import dataclass
from json import JSONDecodeError
from pathlib import Path
from typing import Mapping


INDEX_STATE_SCHEMA_VERSION = "1"


class IndexStateError(ValueError):
    """Raised when an index-state manifest is missing required valid data."""


class IndexStateCompatibilityError(IndexStateError):
    """Raised when an index-state manifest cannot be incrementally reused."""


@dataclass(frozen=True)
class IndexConfiguration:
    """Retrieval and chunking settings that define one compatible index."""

    index_schema_version: str
    search_text_version: str
    embedding_model: str
    collection_name: str
    max_chunk_chars: int
    overlap_chars: int
    include_extensionless: bool
    config_fingerprint: str

    @classmethod
    def create(
        cls,
        *,
        index_schema_version: str,
        search_text_version: str,
        embedding_model: str,
        collection_name: str,
        max_chunk_chars: int,
        overlap_chars: int,
        include_extensionless: bool,
    ) -> "IndexConfiguration":
        """Create and fingerprint a validated configuration."""

        fields = _configuration_fields(
            index_schema_version=index_schema_version,
            search_text_version=search_text_version,
            embedding_model=embedding_model,
            collection_name=collection_name,
            max_chunk_chars=max_chunk_chars,
            overlap_chars=overlap_chars,
            include_extensionless=include_extensionless,
        )
        _validate_configuration_fields(fields)
        return cls(
            **fields,
            config_fingerprint=configuration_fingerprint(**fields),
        )

    def to_dict(self) -> dict[str, object]:
        """Return the deterministic JSON representation."""

        return {
            **self.fingerprint_fields(),
            "config_fingerprint": self.config_fingerprint,
        }

    def fingerprint_fields(self) -> dict[str, object]:
        """Return only fields covered by the configuration fingerprint."""

        return {
            "index_schema_version": self.index_schema_version,
            "search_text_version": self.search_text_version,
            "embedding_model": self.embedding_model,
            "collection_name": self.collection_name,
            "max_chunk_chars": self.max_chunk_chars,
            "overlap_chars": self.overlap_chars,
            "include_extensionless": self.include_extensionless,
        }

    @classmethod
    def from_dict(cls, value: object) -> "IndexConfiguration":
        """Strictly load a configuration and verify its stored fingerprint."""

        item = _object(value, "configuration")
        fields = _configuration_fields(
            index_schema_version=_string(item, "index_schema_version"),
            search_text_version=_string(item, "search_text_version"),
            embedding_model=_string(item, "embedding_model"),
            collection_name=_string(item, "collection_name"),
            max_chunk_chars=_integer(item, "max_chunk_chars"),
            overlap_chars=_integer(item, "overlap_chars"),
            include_extensionless=_boolean(item, "include_extensionless"),
        )
        _validate_configuration_fields(fields)
        stored_fingerprint = _string(item, "config_fingerprint")
        expected_fingerprint = configuration_fingerprint(**fields)
        if stored_fingerprint != expected_fingerprint:
            raise IndexStateError(
                "Index-state configuration fingerprint is invalid; the manifest "
                "may be corrupt. Perform a clean rebuild."
            )
        return cls(**fields, config_fingerprint=stored_fingerprint)

    def require_compatible(self, expected: "IndexConfiguration") -> None:
        """Reject settings that would change chunk or vector semantics."""

        current = self.fingerprint_fields()
        requested = expected.fingerprint_fields()
        mismatches = [
            key for key in current if current[key] != requested[key]
        ]
        if mismatches:
            details = ", ".join(
                f"{key} ({current[key]!r} -> {requested[key]!r})"
                for key in mismatches
            )
            raise IndexStateCompatibilityError(
                "The existing incremental index uses an incompatible "
                f"configuration: {details}. Perform a clean rebuild with --rebuild."
            )
        if self.config_fingerprint != expected.config_fingerprint:
            raise IndexStateCompatibilityError(
                "The existing incremental index has an incompatible configuration "
                "fingerprint. Perform a clean rebuild with --rebuild."
            )


@dataclass(frozen=True)
class DocumentIndexState:
    """The last successfully indexed snapshot for one source path."""

    content_hash: str
    doc_id: str
    chunk_ids: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "content_hash": self.content_hash,
            "doc_id": self.doc_id,
            "chunk_ids": list(self.chunk_ids),
        }

    @classmethod
    def from_dict(cls, value: object, *, source_path: str) -> "DocumentIndexState":
        item = _object(value, f"document state for {source_path!r}")
        raw_chunk_ids = item.get("chunk_ids")
        if not isinstance(raw_chunk_ids, list) or not all(
            isinstance(chunk_id, str) and chunk_id.strip()
            for chunk_id in raw_chunk_ids
        ):
            raise IndexStateError(
                f"Document state for {source_path!r} field 'chunk_ids' must be "
                "a list of non-empty strings"
            )
        if len(raw_chunk_ids) != len(set(raw_chunk_ids)):
            raise IndexStateError(
                f"Document state for {source_path!r} contains duplicate chunk IDs"
            )
        return cls(
            content_hash=_string(item, "content_hash"),
            doc_id=_string(item, "doc_id"),
            chunk_ids=tuple(raw_chunk_ids),
        )


@dataclass(frozen=True)
class IndexState:
    """Manifest representing the last fully successful index update."""

    configuration: IndexConfiguration
    documents: dict[str, DocumentIndexState]
    last_successful_update: str
    vault_root: str
    state_schema_version: str = INDEX_STATE_SCHEMA_VERSION

    def to_dict(self) -> dict[str, object]:
        return {
            "state_schema_version": self.state_schema_version,
            "configuration": self.configuration.to_dict(),
            "documents": {
                source_path: self.documents[source_path].to_dict()
                for source_path in sorted(
                    self.documents,
                    key=lambda value: (value.casefold(), value),
                )
            },
            "last_successful_update": self.last_successful_update,
            "vault_root": self.vault_root,
        }

    @classmethod
    def from_dict(cls, value: object) -> "IndexState":
        item = _object(value, "index state")
        schema_version = item.get("state_schema_version")
        if schema_version != INDEX_STATE_SCHEMA_VERSION:
            raise IndexStateCompatibilityError(
                "Unsupported index-state schema version "
                f"{schema_version!r}; expected {INDEX_STATE_SCHEMA_VERSION!r}. "
                "Perform a clean rebuild with --rebuild."
            )
        raw_documents = item.get("documents")
        if not isinstance(raw_documents, dict):
            raise IndexStateError("Index-state field 'documents' must be an object")
        documents: dict[str, DocumentIndexState] = {}
        for source_path, raw_document in raw_documents.items():
            if not isinstance(source_path, str) or not source_path.strip():
                raise IndexStateError(
                    "Index-state document keys must be non-empty source paths"
                )
            documents[source_path] = DocumentIndexState.from_dict(
                raw_document,
                source_path=source_path,
            )
        return cls(
            state_schema_version=schema_version,
            configuration=IndexConfiguration.from_dict(item.get("configuration")),
            documents=documents,
            last_successful_update=_string(item, "last_successful_update"),
            vault_root=_string(item, "vault_root"),
        )


def configuration_fingerprint(
    *,
    index_schema_version: str,
    search_text_version: str,
    embedding_model: str,
    collection_name: str,
    max_chunk_chars: int,
    overlap_chars: int,
    include_extensionless: bool,
) -> str:
    """Hash canonical JSON for all settings that define index compatibility."""

    payload = {
        "state_schema_version": INDEX_STATE_SCHEMA_VERSION,
        **_configuration_fields(
            index_schema_version=index_schema_version,
            search_text_version=search_text_version,
            embedding_model=embedding_model,
            collection_name=collection_name,
            max_chunk_chars=max_chunk_chars,
            overlap_chars=overlap_chars,
            include_extensionless=include_extensionless,
        ),
    }
    canonical = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def load_index_state(path: Path | str) -> IndexState:
    """Load and strictly validate an index-state manifest."""

    input_path = Path(path).expanduser()
    try:
        payload = json.loads(input_path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"Index-state manifest does not exist: {input_path}"
        ) from exc
    except JSONDecodeError as exc:
        raise IndexStateError(
            f"Could not parse index-state manifest: {exc.msg}. "
            "Perform a clean rebuild with --rebuild."
        ) from exc
    return IndexState.from_dict(payload)


def save_index_state(state: IndexState, path: Path | str) -> None:
    """Atomically write a deterministic index-state manifest."""

    atomic_write_json(path, state.to_dict())


def atomic_write_json(path: Path | str, payload: object) -> None:
    """Write formatted UTF-8 JSON via a same-directory atomic replace."""

    output = Path(path).expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    serialized = (
        json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n"
    )
    descriptor, temporary_name = tempfile.mkstemp(
        dir=output.parent,
        prefix=f".{output.name}.",
        suffix=".tmp",
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(serialized)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, output)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def _configuration_fields(
    *,
    index_schema_version: str,
    search_text_version: str,
    embedding_model: str,
    collection_name: str,
    max_chunk_chars: int,
    overlap_chars: int,
    include_extensionless: bool,
) -> dict[str, object]:
    return {
        "index_schema_version": index_schema_version,
        "search_text_version": search_text_version,
        "embedding_model": embedding_model,
        "collection_name": collection_name,
        "max_chunk_chars": max_chunk_chars,
        "overlap_chars": overlap_chars,
        "include_extensionless": include_extensionless,
    }


def _validate_configuration_fields(fields: Mapping[str, object]) -> None:
    for key in (
        "index_schema_version",
        "search_text_version",
        "embedding_model",
        "collection_name",
    ):
        value = fields[key]
        if not isinstance(value, str) or not value.strip():
            raise IndexStateError(f"Configuration field {key!r} cannot be empty")
    max_chunk_chars = fields["max_chunk_chars"]
    overlap_chars = fields["overlap_chars"]
    if not isinstance(max_chunk_chars, int) or isinstance(max_chunk_chars, bool):
        raise IndexStateError("Configuration field 'max_chunk_chars' must be an integer")
    if max_chunk_chars <= 0:
        raise IndexStateError("Configuration field 'max_chunk_chars' must be greater than zero")
    if not isinstance(overlap_chars, int) or isinstance(overlap_chars, bool):
        raise IndexStateError("Configuration field 'overlap_chars' must be an integer")
    if overlap_chars < 0:
        raise IndexStateError("Configuration field 'overlap_chars' cannot be negative")
    if not isinstance(fields["include_extensionless"], bool):
        raise IndexStateError("Configuration field 'include_extensionless' must be a boolean")


def _object(value: object, label: str) -> dict[object, object]:
    if not isinstance(value, dict):
        raise IndexStateError(f"{label.capitalize()} must be a JSON object")
    return value


def _string(value: Mapping[object, object], key: str) -> str:
    item = value.get(key)
    if not isinstance(item, str) or not item.strip():
        raise IndexStateError(f"Field {key!r} must be a non-empty string")
    return item


def _integer(value: Mapping[object, object], key: str) -> int:
    item = value.get(key)
    if not isinstance(item, int) or isinstance(item, bool):
        raise IndexStateError(f"Field {key!r} must be an integer")
    return item


def _boolean(value: Mapping[object, object], key: str) -> bool:
    item = value.get(key)
    if not isinstance(item, bool):
        raise IndexStateError(f"Field {key!r} must be a boolean")
    return item
