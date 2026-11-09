"""Application-owned vector store interface and Chroma implementation."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, runtime_checkable

from pinakes.models import Chunk, WikiLink
from pinakes.search_text import SEARCH_TEXT_VERSION


DEFAULT_COLLECTION_NAME = "pinakes_chunks"
INDEX_SCHEMA_VERSION = "3"
INDEX_SCHEMA_METADATA_KEY = "pinakes:index_schema_version"
SEARCH_TEXT_METADATA_KEY = "pinakes:search_text_version"
EMBEDDING_MODEL_METADATA_KEY = "pinakes:embedding_model"


class IndexCompatibilityError(ValueError):
    """Raised when a populated collection cannot safely be queried or updated."""


@dataclass(frozen=True)
class SearchResult:
    """A retrieval hit with its original chunk and a higher-is-better score.

    Scores are ranking values, not necessarily probabilities, and their scales
    depend on the retriever. For Chroma cosine distance, Pinakes exposes the
    score as ``1.0 - distance``.
    """

    chunk: Chunk
    score: float


@runtime_checkable
class VectorStore(Protocol):
    """Small interface for storing and searching embedded chunks."""

    def prepare_index(self, embedding_model: str, *, rebuild: bool = False) -> bool:
        """Initialize metadata, or rebuild only this store's collection."""
        ...

    def validate_compatibility(self, embedding_model: str) -> None:
        """Reject a populated index built with incompatible retrieval settings."""
        ...

    def upsert(self, chunks: Sequence[Chunk], embeddings: Sequence[Sequence[float]]) -> None:
        """Insert or replace chunk embeddings."""
        ...

    def delete(self, chunk_ids: Sequence[str]) -> None:
        """Delete chunk records by ID, ignoring IDs that are not present."""
        ...

    def list_ids(self) -> set[str]:
        """Return all chunk IDs in the selected collection."""
        ...

    def search(self, query_embedding: Sequence[float], *, top_k: int = 5) -> list[SearchResult]:
        """Return the best matching chunks for a query embedding."""
        ...

    def count(self) -> int:
        """Return the number of stored chunks."""
        ...


class ChromaVectorStore:
    """Persistent Chroma-backed vector store for Pinakes chunks."""

    def __init__(
        self,
        persist_directory: Path | str,
        *,
        collection_name: str = DEFAULT_COLLECTION_NAME,
    ) -> None:
        if not collection_name.strip():
            raise ValueError("collection_name cannot be empty")

        self.persist_directory = Path(persist_directory).expanduser()
        self.persist_directory.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name

        chromadb = _chromadb_module()
        self._client = chromadb.PersistentClient(path=str(self.persist_directory))
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    @property
    def collection_metadata(self) -> dict[str, str | int | float | bool]:
        """Return a copy of the selected collection's metadata."""

        return dict(self._collection.metadata or {})

    def prepare_index(self, embedding_model: str, *, rebuild: bool = False) -> bool:
        """Prepare the collection for current-format vectors.

        A rebuild deletes and recreates only the selected collection. Without a
        rebuild, an empty collection is initialized and a compatible populated
        collection retains normal upsert semantics.
        """

        _validate_model_name(embedding_model)
        if rebuild:
            self._client.delete_collection(name=self.collection_name)
            self._collection = self._client.create_collection(
                name=self.collection_name,
                metadata=_current_index_metadata(embedding_model),
            )
            return True

        if self.count() == 0:
            metadata = dict(self._collection.metadata or {})
            metadata.update(_current_index_metadata(embedding_model))
            # Chroma rejects hnsw:space in modify calls even when unchanged.
            metadata.pop("hnsw:space", None)
            self._collection.modify(metadata=metadata)
            return False

        self.validate_compatibility(embedding_model)
        return False

    def validate_compatibility(self, embedding_model: str) -> None:
        """Validate current schema, search text, and embedding model metadata."""

        _validate_model_name(embedding_model)
        if self.count() == 0:
            return

        metadata = self._collection.metadata or {}
        expected = {
            INDEX_SCHEMA_METADATA_KEY: INDEX_SCHEMA_VERSION,
            SEARCH_TEXT_METADATA_KEY: SEARCH_TEXT_VERSION,
            EMBEDDING_MODEL_METADATA_KEY: embedding_model,
        }
        mismatches = [
            key
            for key, expected_value in expected.items()
            if metadata.get(key) != expected_value
        ]
        if mismatches:
            details = ", ".join(mismatches)
            raise IndexCompatibilityError(
                "The existing index was built with an older or incompatible "
                f"retrieval configuration ({details}). Run the index command "
                "again with --rebuild."
            )

    def upsert(self, chunks: Sequence[Chunk], embeddings: Sequence[Sequence[float]]) -> None:
        """Insert or replace chunks and their embeddings."""

        if len(chunks) != len(embeddings):
            raise ValueError("chunk count and embedding count must match")
        if not chunks:
            return

        prepared_embeddings = _validate_embeddings(embeddings)
        ids = [_chunk_id(chunk) for chunk in chunks]
        documents = [chunk.text for chunk in chunks]
        metadatas = [_chunk_to_metadata(chunk, index) for index, chunk in enumerate(chunks)]

        self._collection.upsert(
            ids=ids,
            embeddings=prepared_embeddings,
            documents=documents,
            metadatas=metadatas,
        )

    def delete(self, chunk_ids: Sequence[str]) -> None:
        """Delete selected IDs without affecting unrelated collection records."""

        ids = list(dict.fromkeys(chunk_ids))
        if not ids:
            return
        self._collection.delete(ids=ids)

    def list_ids(self) -> set[str]:
        """Return the complete record ID set for integrity checks."""

        result = self._collection.get(include=[])
        raw_ids = result.get("ids", [])
        if not isinstance(raw_ids, list):
            raise ValueError("Chroma returned an invalid ID collection")
        return {str(chunk_id) for chunk_id in raw_ids}

    def search(self, query_embedding: Sequence[float], *, top_k: int = 5) -> list[SearchResult]:
        """Search by vector and return best-first chunk results."""

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero")
        if not query_embedding:
            raise ValueError("query_embedding cannot be empty")

        result = self._collection.query(
            query_embeddings=[list(query_embedding)],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )
        ids = _first_result_list(result.get("ids"))
        documents = _first_result_list(result.get("documents"))
        metadatas = _first_result_list(result.get("metadatas"))
        distances = _first_result_list(result.get("distances"))

        search_results: list[SearchResult] = []
        for chunk_id, document, metadata, distance in zip(ids, documents, metadatas, distances, strict=True):
            chunk = _chunk_from_record(str(chunk_id), str(document), metadata)
            search_results.append(SearchResult(chunk=chunk, score=_cosine_distance_to_score(float(distance))))
        return search_results

    def count(self) -> int:
        """Return the current Chroma collection size."""

        return int(self._collection.count())


def _chromadb_module():
    import chromadb

    return chromadb


def _validate_model_name(model_name: str) -> None:
    if not model_name.strip():
        raise ValueError("embedding_model cannot be empty")


def _current_index_metadata(embedding_model: str) -> dict[str, str]:
    return {
        "hnsw:space": "cosine",
        INDEX_SCHEMA_METADATA_KEY: INDEX_SCHEMA_VERSION,
        SEARCH_TEXT_METADATA_KEY: SEARCH_TEXT_VERSION,
        EMBEDDING_MODEL_METADATA_KEY: embedding_model,
    }


def _validate_embeddings(embeddings: Sequence[Sequence[float]]) -> list[list[float]]:
    prepared: list[list[float]] = []
    expected_dimension: int | None = None
    for index, embedding in enumerate(embeddings):
        vector = [float(value) for value in embedding]
        if not vector:
            raise ValueError(f"embedding at index {index} cannot be empty")
        if expected_dimension is None:
            expected_dimension = len(vector)
        elif len(vector) != expected_dimension:
            raise ValueError("all embeddings must have the same dimension")
        prepared.append(vector)
    return prepared


def _chunk_id(chunk: Chunk) -> str:
    if chunk.chunk_id.strip():
        return chunk.chunk_id
    return _stable_chunk_id(chunk)


def _stable_chunk_id(chunk: Chunk) -> str:
    digest = hashlib.sha256(
        "\n".join(
            [
                chunk.source_path,
                " > ".join(chunk.heading_path),
                str(chunk.start_line),
                str(chunk.end_line),
                chunk.content_hash,
                chunk.text,
            ]
        ).encode("utf-8")
    ).hexdigest()[:16]
    return f"chunk_{digest}"


def _chunk_to_metadata(chunk: Chunk, chunk_order: int) -> dict[str, str | int | bool]:
    return {
        "chunk_id": _chunk_id(chunk),
        "doc_id": chunk.doc_id,
        "source_path": chunk.source_path,
        "title": chunk.title,
        "heading_path": json.dumps(chunk.heading_path, ensure_ascii=False),
        "start_line": chunk.start_line,
        "end_line": chunk.end_line,
        "vault_section": chunk.vault_section,
        "doc_type": chunk.doc_type,
        "is_template": chunk.is_template,
        "content_hash": chunk.content_hash,
        "wikilinks": json.dumps([{"target": link.target, "alias": link.alias} for link in chunk.wikilinks], ensure_ascii=False),
        "has_table": chunk.has_table,
        "has_code_block": chunk.has_code_block,
        "has_list": chunk.has_list,
        "chunk_order": chunk_order,
    }


def _chunk_from_record(chunk_id: str, document: str, metadata: object) -> Chunk:
    if not isinstance(metadata, dict):
        raise ValueError("Chroma result metadata must be a dictionary")

    return Chunk(
        chunk_id=_metadata_str(metadata, "chunk_id", default=chunk_id),
        doc_id=_metadata_str(metadata, "doc_id"),
        text=document,
        source_path=_metadata_str(metadata, "source_path"),
        title=_metadata_str(metadata, "title"),
        heading_path=_metadata_json_list(metadata, "heading_path"),
        start_line=_metadata_int(metadata, "start_line"),
        end_line=_metadata_int(metadata, "end_line"),
        vault_section=_metadata_str(metadata, "vault_section"),
        doc_type=_metadata_str(metadata, "doc_type"),
        is_template=_metadata_bool(metadata, "is_template"),
        content_hash=_metadata_str(metadata, "content_hash"),
        wikilinks=_metadata_wikilinks(metadata),
        has_table=_metadata_bool(metadata, "has_table"),
        has_code_block=_metadata_bool(metadata, "has_code_block"),
        has_list=_metadata_bool(metadata, "has_list"),
    )


def _metadata_str(metadata: dict[object, object], key: str, *, default: str | None = None) -> str:
    value = metadata.get(key, default)
    if not isinstance(value, str):
        raise ValueError(f"metadata field {key!r} must be a string")
    return value


def _metadata_int(metadata: dict[object, object], key: str) -> int:
    value = metadata.get(key)
    if not isinstance(value, int):
        raise ValueError(f"metadata field {key!r} must be an integer")
    return value


def _metadata_bool(metadata: dict[object, object], key: str) -> bool:
    value = metadata.get(key)
    if not isinstance(value, bool):
        raise ValueError(f"metadata field {key!r} must be a boolean")
    return value


def _metadata_json_list(metadata: dict[object, object], key: str) -> list[str]:
    value = _metadata_str(metadata, key)
    parsed = json.loads(value)
    if not isinstance(parsed, list) or not all(isinstance(item, str) for item in parsed):
        raise ValueError(f"metadata field {key!r} must contain a JSON string list")
    return parsed


def _metadata_wikilinks(metadata: dict[object, object]) -> list[WikiLink]:
    value = _metadata_str(metadata, "wikilinks")
    parsed = json.loads(value)
    if not isinstance(parsed, list):
        raise ValueError("metadata field 'wikilinks' must contain a JSON list")

    links: list[WikiLink] = []
    for item in parsed:
        if not isinstance(item, dict) or not isinstance(item.get("target"), str):
            raise ValueError("metadata field 'wikilinks' contains an invalid wikilink")
        alias = item.get("alias")
        if alias is not None and not isinstance(alias, str):
            raise ValueError("metadata field 'wikilinks' contains an invalid alias")
        links.append(WikiLink(target=item["target"], alias=alias))
    return links


def _first_result_list(value: object) -> list[object]:
    if not isinstance(value, list) or not value:
        return []
    first = value[0]
    if not isinstance(first, list):
        return []
    return first


def _cosine_distance_to_score(distance: float) -> float:
    return 1.0 - distance
