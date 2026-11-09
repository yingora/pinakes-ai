"""Document-level incremental indexing orchestration."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from json import JSONDecodeError
from pathlib import Path

from pinakes.chunker import (
    DEFAULT_MAX_CHUNK_CHARS,
    DEFAULT_OVERLAP_CHARS,
    chunk_document,
)
from pinakes.discovery import discover_markdown_files, read_vault_file
from pinakes.embeddings import EmbeddingProvider
from pinakes.graph import KnowledgeGraphBuilder, load_graph, save_graph
from pinakes.graph_models import GraphDocument, GraphDocumentLink
from pinakes.index_state import (
    DocumentIndexState,
    IndexConfiguration,
    IndexState,
    atomic_write_json,
    load_index_state,
    save_index_state,
)
from pinakes.indexing import ChunkLoadError, load_chunks
from pinakes.markdown_parser import parse_document
from pinakes.models import Chunk, ParsedDocument, to_jsonable
from pinakes.search_text import SEARCH_TEXT_VERSION, build_search_text
from pinakes.vector_store import INDEX_SCHEMA_VERSION, VectorStore


UPDATE_JOURNAL_SCHEMA_VERSION = "1"


class IncrementalIndexError(RuntimeError):
    """Raised when an incremental update cannot proceed safely."""


class InterruptedUpdateError(IncrementalIndexError):
    """Raised when a previous update journal requires conservative recovery."""


@dataclass(frozen=True)
class IncrementalPlan:
    """Pure document-path diff between successful and current Vault states."""

    added: tuple[str, ...]
    modified: tuple[str, ...]
    deleted: tuple[str, ...]
    unchanged: tuple[str, ...]


@dataclass(frozen=True)
class UpdateReport:
    """Typed result suitable for CLI reporting and a future UI."""

    added_documents: tuple[str, ...]
    modified_documents: tuple[str, ...]
    deleted_documents: tuple[str, ...]
    unchanged_documents: tuple[str, ...]
    removed_chunks: int
    embedded_chunks: int
    total_documents: int
    total_chunks: int
    graph_nodes: int
    graph_edges: int
    unresolved_links: int
    rebuild: bool

    @property
    def mode(self) -> str:
        return "full rebuild" if self.rebuild else "incremental"


@dataclass(frozen=True)
class _CanonicalSnapshot:
    documents: dict[str, dict[str, object]]
    chunks: dict[str, tuple[Chunk, ...]]


def plan_incremental_update(
    previous_documents: Mapping[str, DocumentIndexState],
    current_hashes: Mapping[str, str],
) -> IncrementalPlan:
    """Calculate an mtime-independent deterministic document diff."""

    previous_paths = set(previous_documents)
    current_paths = set(current_hashes)
    added = current_paths - previous_paths
    deleted = previous_paths - current_paths
    shared = previous_paths & current_paths
    modified = {
        source_path
        for source_path in shared
        if previous_documents[source_path].content_hash
        != current_hashes[source_path]
    }
    unchanged = shared - modified
    return IncrementalPlan(
        added=_ordered_paths(added),
        modified=_ordered_paths(modified),
        deleted=_ordered_paths(deleted),
        unchanged=_ordered_paths(unchanged),
    )


class IncrementalIndexer:
    """Safely update all Pinakes artifacts from one complete Vault snapshot."""

    def __init__(
        self,
        embedding_provider: EmbeddingProvider,
        vector_store: VectorStore,
        *,
        collection_name: str,
        max_chunk_chars: int = DEFAULT_MAX_CHUNK_CHARS,
        overlap_chars: int = DEFAULT_OVERLAP_CHARS,
        include_extensionless: bool = False,
    ) -> None:
        self._embedding_provider = embedding_provider
        self._vector_store = vector_store
        self.configuration = IndexConfiguration.create(
            index_schema_version=INDEX_SCHEMA_VERSION,
            search_text_version=SEARCH_TEXT_VERSION,
            embedding_model=embedding_provider.model_name,
            collection_name=collection_name,
            max_chunk_chars=max_chunk_chars,
            overlap_chars=overlap_chars,
            include_extensionless=include_extensionless,
        )

    def update(
        self,
        vault_root: Path | str,
        *,
        chunks_path: Path | str = Path("output/chunks.json"),
        graph_path: Path | str = Path(".pinakes/graph.json"),
        state_path: Path | str = Path(".pinakes/index-state.json"),
        journal_path: Path | str = Path(".pinakes/update-journal.json"),
        rebuild: bool = False,
    ) -> UpdateReport:
        """Apply an incremental update or an explicitly requested clean rebuild."""

        vault = Path(vault_root).expanduser().resolve()
        chunks_output = Path(chunks_path).expanduser()
        graph_output = Path(graph_path).expanduser()
        state_output = Path(state_path).expanduser()
        journal_output = Path(journal_path).expanduser()

        if journal_output.exists() and not rebuild:
            raise InterruptedUpdateError(
                "An incomplete update journal exists at "
                f"{journal_output}. A previous update may have been interrupted; "
                "perform a clean rebuild with --rebuild."
            )

        previous_state: IndexState | None = None
        previous_snapshot = _CanonicalSnapshot({}, {})
        if not rebuild and state_output.exists():
            previous_state = load_index_state(state_output)
            previous_state.configuration.require_compatible(self.configuration)
            previous_snapshot = _load_canonical_snapshot(
                chunks_output,
                previous_state,
            )
            self._vector_store.validate_compatibility(
                self._embedding_provider.model_name
            )
            _require_vector_snapshot(
                self._vector_store.list_ids(),
                previous_state,
            )
        elif not rebuild and self._vector_store.count() != 0:
            raise IncrementalIndexError(
                "The index-state manifest is missing, but the selected Chroma "
                "collection already contains records. Pinakes cannot determine "
                "their origin; perform a clean rebuild with --rebuild."
            )

        relative_paths = discover_markdown_files(
            vault,
            include_extensionless=self.configuration.include_extensionless,
        )
        current_texts: dict[str, str] = {}
        current_hashes: dict[str, str] = {}
        for relative_path in relative_paths:
            source_path = relative_path.as_posix()
            text = read_vault_file(vault, relative_path)
            current_texts[source_path] = text
            current_hashes[source_path] = hashlib.sha256(
                text.encode("utf-8")
            ).hexdigest()

        previous_documents = (
            previous_state.documents if previous_state is not None and not rebuild else {}
        )
        plan = plan_incremental_update(previous_documents, current_hashes)
        if (
            not rebuild
            and previous_state is not None
            and not plan.added
            and not plan.modified
            and not plan.deleted
        ):
            # A normal unchanged readiness check must not rebuild the graph or
            # rewrite canonical artifacts.  Compatibility and vector IDs were
            # already validated above, and the graph is parsed here so a bad
            # artifact still becomes a visible maintenance state.
            graph = load_graph(graph_output)
            return UpdateReport(
                added_documents=(),
                modified_documents=(),
                deleted_documents=(),
                unchanged_documents=plan.unchanged,
                removed_chunks=0,
                embedded_chunks=0,
                total_documents=len(previous_state.documents),
                total_chunks=sum(
                    len(document.chunk_ids)
                    for document in previous_state.documents.values()
                ),
                graph_nodes=len(graph.nodes),
                graph_edges=len(graph.edges),
                unresolved_links=len(graph.unresolved_links),
                rebuild=False,
            )
        documents, chunks_by_path, changed_chunks = self._compose_snapshot(
            plan,
            current_texts,
            previous_snapshot,
        )
        all_chunks = tuple(
            chunk
            for source_path in _ordered_paths(chunks_by_path)
            for chunk in chunks_by_path[source_path]
        )
        graph = KnowledgeGraphBuilder().build(
            all_chunks,
            documents=_graph_documents(documents),
        )
        canonical_payload = {
            "chunking": {
                "max_chunk_chars": self.configuration.max_chunk_chars,
                "overlap_chars": self.configuration.overlap_chars,
            },
            "documents": [
                documents[source_path] for source_path in _ordered_paths(documents)
            ],
            "chunks": [to_jsonable(chunk) for chunk in all_chunks],
        }
        completed_at = _utc_now()
        new_state = IndexState(
            configuration=self.configuration,
            documents={
                source_path: DocumentIndexState(
                    content_hash=current_hashes[source_path],
                    doc_id=_required_document_string(
                        documents[source_path],
                        "doc_id",
                        source_path,
                    ),
                    chunk_ids=tuple(
                        chunk.chunk_id for chunk in chunks_by_path[source_path]
                    ),
                )
                for source_path in _ordered_paths(documents)
            },
            last_successful_update=completed_at,
            vault_root=str(vault),
        )

        stale_chunk_ids = _stale_chunk_ids(plan, previous_documents)
        old_vector_ids = self._vector_store.list_ids()
        journal_payload = {
            "journal_schema_version": UPDATE_JOURNAL_SCHEMA_VERSION,
            "started_at": _utc_now(),
            "operation": "full_rebuild" if rebuild else "incremental_update",
            "status": "in_progress",
            "base_config_fingerprint": (
                previous_state.configuration.config_fingerprint
                if previous_state is not None
                else None
            ),
            "target_config_fingerprint": self.configuration.config_fingerprint,
        }
        atomic_write_json(journal_output, journal_payload)

        if rebuild:
            self._vector_store.prepare_index(
                self._embedding_provider.model_name,
                rebuild=True,
            )
            embedded_chunks = self._embed_and_upsert(all_chunks)
            removed_chunks = len(old_vector_ids)
        else:
            self._vector_store.prepare_index(
                self._embedding_provider.model_name,
                rebuild=False,
            )
            self._vector_store.delete(stale_chunk_ids)
            embedded_chunks = self._embed_and_upsert(changed_chunks)
            removed_chunks = len(stale_chunk_ids)

        expected_ids = {chunk.chunk_id for chunk in all_chunks}
        actual_ids = self._vector_store.list_ids()
        if actual_ids != expected_ids:
            raise IncrementalIndexError(
                "The Chroma collection did not reach the expected complete chunk "
                "state. The update journal was retained; perform a clean rebuild."
            )

        atomic_write_json(chunks_output, canonical_payload)
        save_graph(graph, graph_output)
        save_index_state(new_state, state_output)
        journal_output.unlink(missing_ok=True)

        return UpdateReport(
            added_documents=plan.added,
            modified_documents=plan.modified,
            deleted_documents=plan.deleted,
            unchanged_documents=plan.unchanged,
            removed_chunks=removed_chunks,
            embedded_chunks=embedded_chunks,
            total_documents=len(documents),
            total_chunks=len(all_chunks),
            graph_nodes=len(graph.nodes),
            graph_edges=len(graph.edges),
            unresolved_links=len(graph.unresolved_links),
            rebuild=rebuild,
        )

    def _compose_snapshot(
        self,
        plan: IncrementalPlan,
        current_texts: Mapping[str, str],
        previous: _CanonicalSnapshot,
    ) -> tuple[
        dict[str, dict[str, object]],
        dict[str, tuple[Chunk, ...]],
        tuple[Chunk, ...],
    ]:
        documents: dict[str, dict[str, object]] = {}
        chunks_by_path: dict[str, tuple[Chunk, ...]] = {}
        for source_path in plan.unchanged:
            try:
                documents[source_path] = previous.documents[source_path]
                chunks_by_path[source_path] = previous.chunks[source_path]
            except KeyError as exc:
                raise IncrementalIndexError(
                    "The canonical chunks snapshot is incomplete for unchanged "
                    f"document {source_path!r}. Perform a clean rebuild."
                ) from exc

        changed_chunks: list[Chunk] = []
        for source_path in _ordered_paths((*plan.added, *plan.modified)):
            document = parse_document(Path(source_path), current_texts[source_path])
            document_chunks = tuple(
                chunk_document(
                    document,
                    max_chunk_chars=self.configuration.max_chunk_chars,
                    overlap_chars=self.configuration.overlap_chars,
                )
            )
            documents[source_path] = _document_metadata(document)
            chunks_by_path[source_path] = document_chunks
            changed_chunks.extend(document_chunks)
        return documents, chunks_by_path, tuple(changed_chunks)

    def _embed_and_upsert(self, chunks: Sequence[Chunk]) -> int:
        if not chunks:
            return 0
        texts = [build_search_text(chunk) for chunk in chunks]
        embeddings = self._embedding_provider.embed_documents(texts)
        if len(embeddings) != len(chunks):
            raise ValueError("embedding count must match chunk count")
        self._vector_store.upsert(chunks, embeddings)
        return len(chunks)


def _load_canonical_snapshot(
    path: Path,
    state: IndexState,
) -> _CanonicalSnapshot:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise IncrementalIndexError(
            f"Canonical chunks snapshot does not exist: {path}. "
            "Perform a clean rebuild with --rebuild."
        ) from exc
    except JSONDecodeError as exc:
        raise IncrementalIndexError(
            f"Could not parse canonical chunks snapshot: {exc.msg}. "
            "Perform a clean rebuild with --rebuild."
        ) from exc
    if not isinstance(payload, dict):
        raise IncrementalIndexError(
            "Canonical chunks snapshot must be a JSON object. Perform a clean rebuild."
        )
    chunking = payload.get("chunking")
    expected_chunking = {
        "max_chunk_chars": state.configuration.max_chunk_chars,
        "overlap_chars": state.configuration.overlap_chars,
    }
    if chunking != expected_chunking:
        raise IncrementalIndexError(
            "Canonical chunks snapshot has incompatible chunking settings. "
            "Perform a clean rebuild with --rebuild."
        )
    raw_documents = payload.get("documents")
    if not isinstance(raw_documents, list):
        raise IncrementalIndexError(
            "Canonical chunks snapshot field 'documents' must be a list. "
            "Perform a clean rebuild."
        )
    documents: dict[str, dict[str, object]] = {}
    for index, value in enumerate(raw_documents):
        if not isinstance(value, dict):
            raise IncrementalIndexError(
                f"Canonical document at index {index} must be an object. "
                "Perform a clean rebuild."
            )
        source_path = _required_document_string(
            value,
            "source_path",
            f"index {index}",
        )
        if source_path in documents:
            raise IncrementalIndexError(
                f"Canonical chunks snapshot has duplicate document {source_path!r}. "
                "Perform a clean rebuild."
            )
        documents[source_path] = dict(value)
    try:
        loaded_chunks = load_chunks(path)
    except (ChunkLoadError, FileNotFoundError) as exc:
        raise IncrementalIndexError(
            f"Canonical chunks snapshot is invalid: {exc}. Perform a clean rebuild."
        ) from exc
    chunk_groups: dict[str, list[Chunk]] = {source_path: [] for source_path in documents}
    all_chunk_ids: set[str] = set()
    for chunk in loaded_chunks:
        if chunk.source_path not in chunk_groups:
            raise IncrementalIndexError(
                f"Chunk {chunk.chunk_id!r} references unknown document "
                f"{chunk.source_path!r}. Perform a clean rebuild."
            )
        if chunk.chunk_id in all_chunk_ids:
            raise IncrementalIndexError(
                f"Canonical chunks snapshot has duplicate chunk ID {chunk.chunk_id!r}. "
                "Perform a clean rebuild."
            )
        all_chunk_ids.add(chunk.chunk_id)
        chunk_groups[chunk.source_path].append(chunk)

    if set(documents) != set(state.documents):
        raise IncrementalIndexError(
            "Canonical document inventory does not match the index-state manifest. "
            "Perform a clean rebuild with --rebuild."
        )
    for source_path, document_state in state.documents.items():
        metadata = documents[source_path]
        if (
            metadata.get("content_hash") != document_state.content_hash
            or metadata.get("doc_id") != document_state.doc_id
        ):
            raise IncrementalIndexError(
                f"Canonical metadata for {source_path!r} does not match the "
                "index-state manifest. Perform a clean rebuild."
            )
        document_chunks = chunk_groups[source_path]
        if tuple(chunk.chunk_id for chunk in document_chunks) != document_state.chunk_ids:
            raise IncrementalIndexError(
                f"Canonical chunk IDs for {source_path!r} do not match the "
                "index-state manifest. Perform a clean rebuild."
            )
        if any(chunk.doc_id != document_state.doc_id for chunk in document_chunks):
            raise IncrementalIndexError(
                f"Canonical chunks for {source_path!r} have inconsistent document IDs. "
                "Perform a clean rebuild."
            )
    return _CanonicalSnapshot(
        documents=documents,
        chunks={key: tuple(value) for key, value in chunk_groups.items()},
    )


def _require_vector_snapshot(actual_ids: set[str], state: IndexState) -> None:
    expected_ids = {
        chunk_id
        for document in state.documents.values()
        for chunk_id in document.chunk_ids
    }
    if actual_ids != expected_ids:
        raise IncrementalIndexError(
            "The selected Chroma collection does not match the last successful "
            "index-state manifest. Perform a clean rebuild with --rebuild."
        )


def _stale_chunk_ids(
    plan: IncrementalPlan,
    previous_documents: Mapping[str, DocumentIndexState],
) -> tuple[str, ...]:
    return tuple(
        chunk_id
        for source_path in _ordered_paths((*plan.deleted, *plan.modified))
        for chunk_id in previous_documents[source_path].chunk_ids
    )


def _document_metadata(document: ParsedDocument) -> dict[str, object]:
    metadata = asdict(document)
    metadata.pop("text")
    metadata.pop("heading_spans")
    return metadata


def _graph_documents(
    documents: Mapping[str, Mapping[str, object]],
) -> tuple[GraphDocument, ...]:
    inventory: list[GraphDocument] = []
    for source_path in _ordered_paths(documents):
        metadata = documents[source_path]
        raw_links = metadata.get("wikilinks", [])
        if not isinstance(raw_links, list):
            raise IncrementalIndexError(
                f"Document {source_path!r} has invalid Wikilink metadata"
            )
        links: list[GraphDocumentLink] = []
        for raw_link in raw_links:
            if not isinstance(raw_link, dict) or not isinstance(
                raw_link.get("target"), str
            ):
                raise IncrementalIndexError(
                    f"Document {source_path!r} has invalid Wikilink metadata"
                )
            alias = raw_link.get("alias")
            if alias is not None and not isinstance(alias, str):
                raise IncrementalIndexError(
                    f"Document {source_path!r} has invalid Wikilink alias metadata"
                )
            links.append(GraphDocumentLink(raw_link["target"], alias))
        inventory.append(
            GraphDocument(
                source_path=source_path,
                title=_required_document_string(metadata, "title", source_path),
                wikilinks=tuple(links),
            )
        )
    return tuple(inventory)


def _required_document_string(
    metadata: Mapping[str, object],
    key: str,
    source_path: str,
) -> str:
    value = metadata.get(key)
    if not isinstance(value, str) or not value.strip():
        raise IncrementalIndexError(
            f"Document {source_path!r} field {key!r} must be a non-empty string"
        )
    return value


def _ordered_paths(values: Sequence[str] | Mapping[str, object] | set[str]) -> tuple[str, ...]:
    return tuple(sorted(values, key=lambda value: (value.casefold(), value)))


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
