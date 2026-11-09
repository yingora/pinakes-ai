import hashlib
import json
import os
import shutil
from dataclasses import dataclass
from pathlib import Path

import pytest

from pinakes import incremental
from pinakes.graph import load_graph
from pinakes.index_state import (
    IndexConfiguration,
    IndexStateCompatibilityError,
    load_index_state,
    save_index_state,
)
from pinakes.incremental import (
    IncrementalIndexError,
    IncrementalIndexer,
    InterruptedUpdateError,
)
from pinakes.vector_store import ChromaVectorStore


class RecordingEmbeddingProvider:
    def __init__(self, model_name: str = "fake-model") -> None:
        self.model_name = model_name
        self.document_calls: list[list[str]] = []

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        prepared = list(texts)
        self.document_calls.append(prepared)
        return [_vector(text) for text in prepared]

    def embed_query(self, text: str) -> list[float]:
        return _vector(text)


def _vector(text: str) -> list[float]:
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return [float(value + 1) for value in digest[:8]]


@dataclass(frozen=True)
class Harness:
    root: Path
    vault: Path
    persist: Path
    chunks: Path
    graph: Path
    state: Path
    journal: Path
    collection: str = "incremental_test"

    @classmethod
    def create(cls, root: Path, *, vault: Path | None = None) -> "Harness":
        actual_vault = vault or root / "vault"
        actual_vault.mkdir(parents=True, exist_ok=True)
        return cls(
            root=root,
            vault=actual_vault,
            persist=root / "index",
            chunks=root / "output" / "chunks.json",
            graph=root / ".pinakes" / "graph.json",
            state=root / ".pinakes" / "index-state.json",
            journal=root / ".pinakes" / "update-journal.json",
        )

    def store(self, *, collection: str | None = None) -> ChromaVectorStore:
        return ChromaVectorStore(
            self.persist,
            collection_name=collection or self.collection,
        )

    def update(
        self,
        provider: RecordingEmbeddingProvider,
        *,
        rebuild: bool = False,
        max_chunk_chars: int = 2000,
        overlap_chars: int = 250,
        include_extensionless: bool = False,
        collection: str | None = None,
    ):
        selected_collection = collection or self.collection
        return IncrementalIndexer(
            provider,
            self.store(collection=selected_collection),
            collection_name=selected_collection,
            max_chunk_chars=max_chunk_chars,
            overlap_chars=overlap_chars,
            include_extensionless=include_extensionless,
        ).update(
            self.vault,
            chunks_path=self.chunks,
            graph_path=self.graph,
            state_path=self.state,
            journal_path=self.journal,
            rebuild=rebuild,
        )


def write_note(vault: Path, source_path: str, text: str) -> None:
    path = vault / source_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def load_snapshot(harness: Harness) -> dict[str, object]:
    return json.loads(harness.chunks.read_text(encoding="utf-8"))


def chunks_for(snapshot: dict[str, object], source_path: str) -> list[dict[str, object]]:
    return [
        chunk
        for chunk in snapshot["chunks"]  # type: ignore[index]
        if chunk["source_path"] == source_path
    ]


def document_paths(snapshot: dict[str, object]) -> set[str]:
    return {
        document["source_path"]
        for document in snapshot["documents"]  # type: ignore[index]
    }


def test_add_file_embeds_only_added_document_and_rebuilds_graph(tmp_path: Path) -> None:
    harness = Harness.create(tmp_path)
    write_note(harness.vault, "A.md", "# A\n\nAlpha")
    write_note(harness.vault, "B.md", "# B\n\nBeta")
    provider = RecordingEmbeddingProvider()
    harness.update(provider)
    provider.document_calls.clear()

    write_note(harness.vault, "C.md", "# C\n\nGamma links to [[A]].")
    report = harness.update(provider)
    snapshot = load_snapshot(harness)
    c_chunks = chunks_for(snapshot, "C.md")
    graph = load_graph(harness.graph)

    assert report.added_documents == ("C.md",)
    assert report.unchanged_documents == ("A.md", "B.md")
    assert report.embedded_chunks == len(c_chunks)
    assert sum(map(len, provider.document_calls)) == len(c_chunks)
    assert document_paths(snapshot) == {"A.md", "B.md", "C.md"}
    assert {chunk["chunk_id"] for chunk in c_chunks} <= harness.store().list_ids()
    assert {node.source_path for node in graph.nodes} == {"A.md", "B.md", "C.md"}
    assert len(graph.edges) == 1


def test_modify_replaces_all_old_chunks_and_can_change_chunk_count(tmp_path: Path) -> None:
    harness = Harness.create(tmp_path)
    write_note(harness.vault, "A.md", "# A\n\nshort")
    write_note(harness.vault, "B.md", "# B\n\nstable")
    provider = RecordingEmbeddingProvider()
    harness.update(provider, max_chunk_chars=80, overlap_chars=0)
    old_snapshot = load_snapshot(harness)
    old_ids = {chunk["chunk_id"] for chunk in chunks_for(old_snapshot, "A.md")}
    provider.document_calls.clear()

    write_note(
        harness.vault,
        "A.md",
        "# A\n\n" + "\n\n".join(f"Paragraph {index} " + "x" * 45 for index in range(6)),
    )
    report = harness.update(provider, max_chunk_chars=80, overlap_chars=0)
    new_snapshot = load_snapshot(harness)
    new_ids = {chunk["chunk_id"] for chunk in chunks_for(new_snapshot, "A.md")}
    store_ids = harness.store().list_ids()

    assert report.modified_documents == ("A.md",)
    assert report.unchanged_documents == ("B.md",)
    assert len(new_ids) > len(old_ids)
    assert report.removed_chunks == len(old_ids)
    assert report.embedded_chunks == len(new_ids)
    assert sum(map(len, provider.document_calls)) == len(new_ids)
    assert old_ids.isdisjoint(store_ids)
    assert new_ids <= store_ids


def test_delete_removes_document_chunks_and_graph_edges(tmp_path: Path) -> None:
    harness = Harness.create(tmp_path)
    write_note(harness.vault, "A.md", "# A\n\nLinks [[B]].")
    write_note(harness.vault, "B.md", "# B\n\nBeta")
    provider = RecordingEmbeddingProvider()
    harness.update(provider)
    old_b_ids = {
        chunk["chunk_id"]
        for chunk in chunks_for(load_snapshot(harness), "B.md")
    }
    provider.document_calls.clear()

    (harness.vault / "B.md").unlink()
    report = harness.update(provider)
    snapshot = load_snapshot(harness)
    graph = load_graph(harness.graph)

    assert report.deleted_documents == ("B.md",)
    assert report.embedded_chunks == 0
    assert provider.document_calls == []
    assert document_paths(snapshot) == {"A.md"}
    assert old_b_ids.isdisjoint(harness.store().list_ids())
    assert {node.source_path for node in graph.nodes} == {"A.md"}
    assert len(graph.edges) == 0
    assert len(graph.unresolved_links) == 1


def test_rename_is_delete_plus_add(tmp_path: Path) -> None:
    harness = Harness.create(tmp_path)
    write_note(harness.vault, "A.md", "# A\n\nAlpha")
    provider = RecordingEmbeddingProvider()
    harness.update(provider)
    old_ids = harness.store().list_ids()
    provider.document_calls.clear()

    (harness.vault / "A.md").rename(harness.vault / "Renamed.md")
    report = harness.update(provider)
    snapshot = load_snapshot(harness)

    assert report.added_documents == ("Renamed.md",)
    assert report.deleted_documents == ("A.md",)
    assert report.modified_documents == ()
    assert report.unchanged_documents == ()
    assert document_paths(snapshot) == {"Renamed.md"}
    assert old_ids.isdisjoint(harness.store().list_ids())
    assert report.embedded_chunks == len(snapshot["chunks"])  # type: ignore[arg-type]


def test_mtime_only_change_reuses_snapshot_without_parse_or_embedding(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    harness = Harness.create(tmp_path)
    write_note(harness.vault, "A.md", "# A\n\nAlpha")
    provider = RecordingEmbeddingProvider()
    harness.update(provider)
    previous_snapshot = load_snapshot(harness)
    provider.document_calls.clear()
    path = harness.vault / "A.md"
    stat = path.stat()
    os.utime(path, (stat.st_atime + 100, stat.st_mtime + 100))

    monkeypatch.setattr(
        incremental,
        "parse_document",
        lambda *args, **kwargs: pytest.fail("unchanged documents must not be parsed"),
    )
    report = harness.update(provider)

    assert report.unchanged_documents == ("A.md",)
    assert report.embedded_chunks == 0
    assert provider.document_calls == []
    assert load_snapshot(harness) == previous_snapshot


def test_changed_wikilink_and_global_resolution_are_reflected(tmp_path: Path) -> None:
    harness = Harness.create(tmp_path)
    write_note(harness.vault, "Source.md", "# Source\n\n[[Shared]]")
    write_note(harness.vault, "one.md", "# Shared\n\nFirst")
    provider = RecordingEmbeddingProvider()
    harness.update(provider)
    initial = load_graph(harness.graph)
    assert len(initial.edges) == 1
    assert len(initial.unresolved_links) == 0

    write_note(harness.vault, "two.md", "# Shared\n\nSecond")
    added = harness.update(provider)
    ambiguous = load_graph(harness.graph)
    assert added.added_documents == ("two.md",)
    assert len(ambiguous.edges) == 0
    assert [link.reason for link in ambiguous.unresolved_links] == ["ambiguous"]

    write_note(harness.vault, "Source.md", "# Source\n\n[[Missing]]")
    modified = harness.update(provider)
    changed = load_graph(harness.graph)
    assert modified.modified_documents == ("Source.md",)
    assert len(changed.edges) == 0
    assert [link.reason for link in changed.unresolved_links] == ["not_found"]


@pytest.mark.parametrize(
    ("setting", "value", "expected_message"),
    [
        ("model_name", "other-model", "embedding_model"),
        ("max_chunk_chars", 1000, "max_chunk_chars"),
        ("overlap_chars", 0, "overlap_chars"),
        ("include_extensionless", True, "include_extensionless"),
        ("collection", "other-collection", "collection_name"),
    ],
)
def test_runtime_configuration_mismatch_requires_clean_rebuild(
    tmp_path: Path,
    setting: str,
    value: object,
    expected_message: str,
) -> None:
    harness = Harness.create(tmp_path)
    write_note(harness.vault, "A.md", "# A\n\nAlpha")
    harness.update(RecordingEmbeddingProvider())
    options: dict[str, object] = {}
    model_name = "fake-model"
    if setting == "model_name":
        model_name = str(value)
    else:
        options[setting] = value

    with pytest.raises(IndexStateCompatibilityError, match=expected_message):
        harness.update(RecordingEmbeddingProvider(model_name), **options)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("field", "value"),
    [("index_schema_version", "old-index"), ("search_text_version", "old-search")],
)
def test_persisted_schema_version_mismatch_requires_rebuild(
    tmp_path: Path,
    field: str,
    value: str,
) -> None:
    harness = Harness.create(tmp_path)
    write_note(harness.vault, "A.md", "# A\n\nAlpha")
    harness.update(RecordingEmbeddingProvider())
    state = load_index_state(harness.state)
    fields = state.configuration.fingerprint_fields()
    fields[field] = value
    incompatible = IndexConfiguration.create(**fields)  # type: ignore[arg-type]
    save_index_state(
        type(state)(
            configuration=incompatible,
            documents=state.documents,
            last_successful_update=state.last_successful_update,
            vault_root=state.vault_root,
        ),
        harness.state,
    )

    with pytest.raises(IndexStateCompatibilityError, match=field):
        harness.update(RecordingEmbeddingProvider())


def test_unsupported_state_schema_is_rejected(tmp_path: Path) -> None:
    harness = Harness.create(tmp_path)
    write_note(harness.vault, "A.md", "# A\n\nAlpha")
    harness.update(RecordingEmbeddingProvider())
    payload = json.loads(harness.state.read_text(encoding="utf-8"))
    payload["state_schema_version"] = "999"
    harness.state.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(IndexStateCompatibilityError, match="Unsupported.*--rebuild"):
        harness.update(RecordingEmbeddingProvider())


def test_interrupted_update_refuses_normal_run_and_rebuild_recovers(tmp_path: Path) -> None:
    harness = Harness.create(tmp_path)
    write_note(harness.vault, "A.md", "# A\n\nAlpha")
    provider = RecordingEmbeddingProvider()
    harness.update(provider)
    harness.journal.write_text('{"status":"in_progress"}', encoding="utf-8")
    provider.document_calls.clear()

    with pytest.raises(InterruptedUpdateError, match="interrupted.*--rebuild"):
        harness.update(provider)

    report = harness.update(provider, rebuild=True)
    assert report.rebuild is True
    assert report.added_documents == ("A.md",)
    assert report.embedded_chunks > 0
    assert not harness.journal.exists()


def test_missing_manifest_with_populated_collection_fails_safely(tmp_path: Path) -> None:
    harness = Harness.create(tmp_path)
    write_note(harness.vault, "A.md", "# A\n\nAlpha")
    provider = RecordingEmbeddingProvider()
    harness.update(provider)
    harness.state.unlink()

    with pytest.raises(IncrementalIndexError, match="manifest is missing.*--rebuild"):
        harness.update(provider)


def test_incremental_final_state_equals_clean_full_rebuild(tmp_path: Path) -> None:
    incremental_harness = Harness.create(tmp_path / "incremental")
    write_note(incremental_harness.vault, "A.md", "# A\n\nLinks [[B]].")
    write_note(incremental_harness.vault, "B.md", "# B\n\nBeta")
    write_note(incremental_harness.vault, "C.md", "# C\n\nGamma")
    write_note(incremental_harness.vault, "Rename.md", "# Rename\n\nOriginal")
    incremental_provider = RecordingEmbeddingProvider()
    incremental_harness.update(incremental_provider, max_chunk_chars=120, overlap_chars=10)
    incremental_provider.document_calls.clear()

    write_note(incremental_harness.vault, "A.md", "# A\n\nLinks [[D]]. Changed.")
    (incremental_harness.vault / "B.md").unlink()
    (incremental_harness.vault / "Rename.md").rename(
        incremental_harness.vault / "Renamed.md"
    )
    write_note(incremental_harness.vault, "D.md", "# D\n\nDelta links [[C]].")
    incremental_report = incremental_harness.update(
        incremental_provider,
        max_chunk_chars=120,
        overlap_chars=10,
    )

    clean_root = tmp_path / "clean"
    clean_vault = clean_root / "vault"
    shutil.copytree(incremental_harness.vault, clean_vault)
    clean_harness = Harness.create(clean_root, vault=clean_vault)
    clean_provider = RecordingEmbeddingProvider()
    clean_report = clean_harness.update(
        clean_provider,
        rebuild=True,
        max_chunk_chars=120,
        overlap_chars=10,
    )

    assert incremental_report.added_documents == ("D.md", "Renamed.md")
    assert incremental_report.modified_documents == ("A.md",)
    assert incremental_report.deleted_documents == ("B.md", "Rename.md")
    assert incremental_report.unchanged_documents == ("C.md",)
    assert load_snapshot(incremental_harness) == load_snapshot(clean_harness)
    assert load_graph(incremental_harness.graph) == load_graph(clean_harness.graph)
    assert incremental_harness.store().list_ids() == clean_harness.store().list_ids()
    assert incremental_report.total_documents == clean_report.total_documents
    assert incremental_report.total_chunks == clean_report.total_chunks

    query = incremental_provider.embed_query("Delta Gamma relationship")
    incremental_results = incremental_harness.store().search(query, top_k=10)
    clean_results = clean_harness.store().search(query, top_k=10)
    assert [result.chunk.chunk_id for result in incremental_results] == [
        result.chunk.chunk_id for result in clean_results
    ]
    assert [result.score for result in incremental_results] == pytest.approx(
        [result.score for result in clean_results]
    )


def test_parser_schema_upgrade_requires_explicit_rebuild(tmp_path, monkeypatch):
    from pinakes import vector_store
    harness = Harness.create(tmp_path)
    write_note(harness.vault, 'note.md', '---\ntitle: Metadata\n---\n# Aurora\nOwner is Mira.')
    provider = RecordingEmbeddingProvider()
    monkeypatch.setattr(incremental, 'INDEX_SCHEMA_VERSION', '2')
    monkeypatch.setattr(vector_store, 'INDEX_SCHEMA_VERSION', '2')
    harness.update(provider)
    previous = harness.state.read_bytes()
    monkeypatch.setattr(incremental, 'INDEX_SCHEMA_VERSION', '3')
    monkeypatch.setattr(vector_store, 'INDEX_SCHEMA_VERSION', '3')
    with pytest.raises(IndexStateCompatibilityError):
        harness.update(provider)
    assert harness.state.read_bytes() == previous
    assert not harness.journal.exists()
    harness.update(provider, rebuild=True)
    chunks = load_snapshot(harness)['chunks']
    assert chunks[0]['title'] == 'Aurora'
    assert chunks[0]['start_line'] == 4
