"""Indexing and semantic search services for Pinakes chunks."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from json import JSONDecodeError
from pathlib import Path
from typing import TYPE_CHECKING

from pinakes.embeddings import EmbeddingProvider
from pinakes.models import Chunk, WikiLink
from pinakes.search_text import RetrievalTextMode, SEARCH_TEXT_VERSION, build_search_text
from pinakes.vector_store import INDEX_SCHEMA_VERSION, SearchResult, VectorStore

if TYPE_CHECKING:
    from pinakes.latency import LatencyTrace


@dataclass(frozen=True)
class IndexingReport:
    """Summary returned after indexing chunks."""

    input_chunks: int
    indexed_chunks: int
    collection_size: int
    embedding_model: str
    search_text_version: str
    index_schema_version: str
    rebuilt: bool


class ChunkLoadError(ValueError):
    """Raised when a Sprint 1 chunks JSON file cannot be loaded."""


def load_chunks(path: Path | str) -> list[Chunk]:
    """Load chunks from the JSON shape exported by the Sprint 1 scan command."""

    input_path = Path(path).expanduser()
    try:
        payload = json.loads(input_path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Chunk JSON file does not exist: {input_path}") from exc
    except JSONDecodeError as exc:
        raise ChunkLoadError(f"Could not parse chunk JSON: {exc.msg}") from exc

    if not isinstance(payload, dict):
        raise ChunkLoadError("Chunk JSON must be an object with a 'chunks' list")
    raw_chunks = payload.get("chunks")
    if not isinstance(raw_chunks, list):
        raise ChunkLoadError("Chunk JSON must contain a 'chunks' list")

    return [_chunk_from_json(item, index) for index, item in enumerate(raw_chunks)]


class Indexer:
    """Coordinate document embedding and vector-store upsert."""

    def __init__(
        self,
        embedding_provider: EmbeddingProvider,
        vector_store: VectorStore,
        *,
        retrieval_text_mode: RetrievalTextMode | str = RetrievalTextMode.BASELINE,
    ) -> None:
        self._embedding_provider = embedding_provider
        self._vector_store = vector_store
        self._retrieval_text_mode = RetrievalTextMode(retrieval_text_mode)

    def index(
        self,
        chunks: Sequence[Chunk],
        *,
        rebuild: bool = False,
    ) -> IndexingReport:
        """Embed and upsert chunks, preserving their original order."""

        rebuilt = self._vector_store.prepare_index(
            self._embedding_provider.model_name,
            rebuild=rebuild,
        )
        if not chunks:
            return IndexingReport(
                input_chunks=0,
                indexed_chunks=0,
                collection_size=self._vector_store.count(),
                embedding_model=self._embedding_provider.model_name,
                search_text_version=SEARCH_TEXT_VERSION,
                index_schema_version=INDEX_SCHEMA_VERSION,
                rebuilt=rebuilt,
            )

        texts = [
            build_search_text(chunk, mode=self._retrieval_text_mode)
            for chunk in chunks
        ]
        embeddings = self._embedding_provider.embed_documents(texts)
        if len(embeddings) != len(chunks):
            raise ValueError("embedding count must match chunk count")

        self._vector_store.upsert(chunks, embeddings)
        return IndexingReport(
            input_chunks=len(chunks),
            indexed_chunks=len(chunks),
            collection_size=self._vector_store.count(),
            embedding_model=self._embedding_provider.model_name,
            search_text_version=SEARCH_TEXT_VERSION,
            index_schema_version=INDEX_SCHEMA_VERSION,
            rebuilt=rebuilt,
        )


class SemanticSearcher:
    """Coordinate query embedding and vector-store search."""

    def __init__(self, embedding_provider: EmbeddingProvider, vector_store: VectorStore) -> None:
        self._embedding_provider = embedding_provider
        self._vector_store = vector_store

    def search(self, query: str, *, top_k: int = 5) -> list[SearchResult]:
        """Search for chunks semantically related to a non-empty query."""

        if not query.strip():
            raise ValueError("query cannot be empty")
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero")

        query_embedding = self._embedding_provider.embed_query(query)
        return self._vector_store.search(query_embedding, top_k=top_k)

    def search_with_trace(
        self,
        query: str,
        *,
        top_k: int = 5,
        trace: "LatencyTrace",
    ) -> list[SearchResult]:
        """Search while separating query encoding from the vector lookup."""

        if not query.strip():
            raise ValueError("query cannot be empty")
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero")
        if "query_embedding" not in trace.stage_seconds:
            trace.embedding_model_reused = bool(
                getattr(self._embedding_provider, "is_loaded", False)
            )
        with trace.measure("query_embedding"):
            query_embedding = self._embedding_provider.embed_query(query)
        with trace.measure("dense_retrieval"):
            return self._vector_store.search(query_embedding, top_k=top_k)


def _chunk_from_json(value: object, index: int) -> Chunk:
    if not isinstance(value, dict):
        raise ChunkLoadError(f"chunk at index {index} must be an object")

    try:
        return Chunk(
            chunk_id=_required_str(value, "chunk_id", index),
            doc_id=_required_str(value, "doc_id", index),
            text=_required_str(value, "text", index),
            source_path=_required_str(value, "source_path", index),
            title=_required_str(value, "title", index),
            heading_path=_required_str_list(value, "heading_path", index),
            start_line=_required_int(value, "start_line", index),
            end_line=_required_int(value, "end_line", index),
            vault_section=_required_str(value, "vault_section", index),
            doc_type=_required_str(value, "doc_type", index),
            is_template=_required_bool(value, "is_template", index),
            content_hash=_required_str(value, "content_hash", index),
            wikilinks=_required_wikilinks(value, index),
            has_table=_required_bool(value, "has_table", index),
            has_code_block=_required_bool(value, "has_code_block", index),
            has_list=_required_bool(value, "has_list", index),
        )
    except KeyError as exc:
        raise ChunkLoadError(f"chunk at index {index} is missing required field {exc.args[0]!r}") from exc


def _required_str(value: dict[object, object], key: str, index: int) -> str:
    item = value[key]
    if not isinstance(item, str):
        raise ChunkLoadError(f"chunk at index {index} field {key!r} must be a string")
    return item


def _required_int(value: dict[object, object], key: str, index: int) -> int:
    item = value[key]
    if not isinstance(item, int):
        raise ChunkLoadError(f"chunk at index {index} field {key!r} must be an integer")
    return item


def _required_bool(value: dict[object, object], key: str, index: int) -> bool:
    item = value[key]
    if not isinstance(item, bool):
        raise ChunkLoadError(f"chunk at index {index} field {key!r} must be a boolean")
    return item


def _required_str_list(value: dict[object, object], key: str, index: int) -> list[str]:
    item = value[key]
    if not isinstance(item, list) or not all(isinstance(entry, str) for entry in item):
        raise ChunkLoadError(f"chunk at index {index} field {key!r} must be a list of strings")
    return item


def _required_wikilinks(value: dict[object, object], index: int) -> list[WikiLink]:
    item = value["wikilinks"]
    if not isinstance(item, list):
        raise ChunkLoadError(f"chunk at index {index} field 'wikilinks' must be a list")

    links: list[WikiLink] = []
    for link_index, raw_link in enumerate(item):
        if not isinstance(raw_link, dict) or not isinstance(raw_link.get("target"), str):
            raise ChunkLoadError(f"chunk at index {index} wikilink {link_index} must include a string target")
        alias = raw_link.get("alias")
        if alias is not None and not isinstance(alias, str):
            raise ChunkLoadError(f"chunk at index {index} wikilink {link_index} alias must be a string or null")
        links.append(WikiLink(target=raw_link["target"], alias=alias))
    return links
