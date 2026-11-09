from pathlib import Path

import pytest

chromadb = pytest.importorskip("chromadb")

from pinakes.models import Chunk, WikiLink
from pinakes.search_text import SEARCH_TEXT_VERSION
from pinakes.vector_store import (
    EMBEDDING_MODEL_METADATA_KEY,
    INDEX_SCHEMA_METADATA_KEY,
    INDEX_SCHEMA_VERSION,
    SEARCH_TEXT_METADATA_KEY,
    ChromaVectorStore,
    IndexCompatibilityError,
)


def make_chunk(chunk_id: str, text: str, source_path: str = "notes/example.md") -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        doc_id=f"doc_{chunk_id}",
        text=text,
        source_path=source_path,
        title="Example",
        heading_path=["Example", "Methods"],
        start_line=10,
        end_line=12,
        vault_section="notes",
        doc_type="general",
        is_template=False,
        content_hash=f"hash_{chunk_id}",
        wikilinks=[WikiLink(target="Sample", alias=None)],
        has_table=True,
        has_code_block=False,
        has_list=True,
    )


def test_persistent_directory_creation(tmp_path: Path) -> None:
    persist_dir = tmp_path / "nested" / "index"

    ChromaVectorStore(persist_dir, collection_name="pinakes_test")

    assert persist_dir.exists()


def test_empty_upsert_is_noop(tmp_path: Path) -> None:
    store = ChromaVectorStore(tmp_path / "index", collection_name="pinakes_test")

    store.upsert([], [])

    assert store.count() == 0


def test_empty_collection_is_initialized_with_version_metadata(tmp_path: Path) -> None:
    store = ChromaVectorStore(tmp_path / "index", collection_name="pinakes_test")

    rebuilt = store.prepare_index("fake-model")

    assert rebuilt is False
    assert store.collection_metadata[INDEX_SCHEMA_METADATA_KEY] == INDEX_SCHEMA_VERSION
    assert store.collection_metadata[SEARCH_TEXT_METADATA_KEY] == SEARCH_TEXT_VERSION
    assert store.collection_metadata[EMBEDDING_MODEL_METADATA_KEY] == "fake-model"


def test_compatible_collection_validates_and_keeps_upsert_semantics(tmp_path: Path) -> None:
    store = ChromaVectorStore(tmp_path / "index", collection_name="pinakes_test")
    chunk = make_chunk("chunk_1", "alpha")
    store.prepare_index("fake-model")
    store.upsert([chunk], [[1.0, 0.0]])

    assert store.prepare_index("fake-model") is False
    store.upsert([chunk], [[1.0, 0.0]])

    assert store.count() == 1


def test_missing_versions_on_nonempty_old_collection_are_incompatible(tmp_path: Path) -> None:
    store = ChromaVectorStore(tmp_path / "index", collection_name="pinakes_test")
    store.upsert([make_chunk("chunk_1", "old")], [[1.0, 0.0]])

    with pytest.raises(IndexCompatibilityError, match=r"--rebuild"):
        store.validate_compatibility("fake-model")


def test_embedding_model_mismatch_is_incompatible(tmp_path: Path) -> None:
    store = ChromaVectorStore(tmp_path / "index", collection_name="pinakes_test")
    store.prepare_index("first-model")
    store.upsert([make_chunk("chunk_1", "alpha")], [[1.0, 0.0]])

    with pytest.raises(IndexCompatibilityError, match="embedding_model"):
        store.validate_compatibility("second-model")


def test_rebuild_resets_only_selected_collection(tmp_path: Path) -> None:
    persist_dir = tmp_path / "index"
    selected = ChromaVectorStore(persist_dir, collection_name="selected")
    unrelated = ChromaVectorStore(persist_dir, collection_name="unrelated")
    selected.prepare_index("fake-model")
    unrelated.prepare_index("fake-model")
    selected.upsert([make_chunk("selected", "selected")], [[1.0, 0.0]])
    unrelated.upsert([make_chunk("unrelated", "unrelated")], [[1.0, 0.0]])

    assert selected.prepare_index("fake-model", rebuild=True) is True

    assert selected.count() == 0
    assert unrelated.count() == 1
    assert selected.collection_metadata[INDEX_SCHEMA_METADATA_KEY] == INDEX_SCHEMA_VERSION


def test_chunk_embedding_count_mismatch_raises(tmp_path: Path) -> None:
    store = ChromaVectorStore(tmp_path / "index", collection_name="pinakes_test")

    with pytest.raises(ValueError, match="chunk count and embedding count must match"):
        store.upsert([make_chunk("chunk_1", "alpha")], [])


def test_empty_embedding_is_rejected(tmp_path: Path) -> None:
    store = ChromaVectorStore(tmp_path / "index", collection_name="pinakes_test")

    with pytest.raises(ValueError, match="embedding at index 0 cannot be empty"):
        store.upsert([make_chunk("chunk_1", "alpha")], [[]])


def test_inconsistent_dimensions_are_rejected(tmp_path: Path) -> None:
    store = ChromaVectorStore(tmp_path / "index", collection_name="pinakes_test")

    with pytest.raises(ValueError, match="same dimension"):
        store.upsert(
            [make_chunk("chunk_1", "alpha"), make_chunk("chunk_2", "beta")],
            [[1.0, 0.0], [1.0, 0.0, 0.0]],
        )


def test_upsert_count_and_reindex_without_duplicates(tmp_path: Path) -> None:
    store = ChromaVectorStore(tmp_path / "index", collection_name="pinakes_test")
    chunk = make_chunk("chunk_1", "alpha")

    store.upsert([chunk], [[1.0, 0.0]])
    store.upsert([chunk], [[1.0, 0.0]])

    assert store.count() == 1


def test_delete_existing_ids_preserves_unrelated_chunks(tmp_path: Path) -> None:
    store = ChromaVectorStore(tmp_path / "index", collection_name="pinakes_test")
    first = make_chunk("chunk_1", "alpha")
    second = make_chunk("chunk_2", "beta")
    store.upsert([first, second], [[1.0, 0.0], [0.0, 1.0]])

    store.delete([first.chunk_id])

    assert store.count() == 1
    assert store.list_ids() == {second.chunk_id}


def test_empty_and_nonexistent_deletions_are_safe(tmp_path: Path) -> None:
    store = ChromaVectorStore(tmp_path / "index", collection_name="pinakes_test")
    chunk = make_chunk("chunk_1", "alpha")
    store.upsert([chunk], [[1.0, 0.0]])

    store.delete([])
    store.delete(["missing-id"])

    assert store.list_ids() == {chunk.chunk_id}


def test_deletion_persists_across_store_instances(tmp_path: Path) -> None:
    persist_dir = tmp_path / "index"
    first_store = ChromaVectorStore(persist_dir, collection_name="pinakes_test")
    first_store.upsert(
        [make_chunk("chunk_1", "alpha"), make_chunk("chunk_2", "beta")],
        [[1.0, 0.0], [0.0, 1.0]],
    )

    first_store.delete(["chunk_1"])
    second_store = ChromaVectorStore(persist_dir, collection_name="pinakes_test")

    assert second_store.list_ids() == {"chunk_2"}
    assert second_store.count() == 1


def test_search_reconstructs_chunk_metadata_and_text(tmp_path: Path) -> None:
    store = ChromaVectorStore(tmp_path / "index", collection_name="pinakes_test")
    chunk = make_chunk("chunk_1", "alpha text", "project/a.md")
    store.upsert([chunk], [[1.0, 0.0]])

    results = store.search([1.0, 0.0], top_k=1)

    assert len(results) == 1
    assert results[0].chunk == chunk
    assert results[0].score == pytest.approx(1.0)


def test_search_returns_best_first_and_higher_score_is_better(tmp_path: Path) -> None:
    store = ChromaVectorStore(tmp_path / "index", collection_name="pinakes_test")
    first = make_chunk("chunk_1", "near")
    second = make_chunk("chunk_2", "far")
    store.upsert([first, second], [[1.0, 0.0], [0.0, 1.0]])

    results = store.search([1.0, 0.0], top_k=2)

    assert [result.chunk.chunk_id for result in results] == ["chunk_1", "chunk_2"]
    assert results[0].score > results[1].score


def test_search_validates_top_k_and_query_vector(tmp_path: Path) -> None:
    store = ChromaVectorStore(tmp_path / "index", collection_name="pinakes_test")

    with pytest.raises(ValueError, match="top_k must be greater than zero"):
        store.search([1.0], top_k=0)

    with pytest.raises(ValueError, match="query_embedding cannot be empty"):
        store.search([], top_k=1)


def test_persistence_across_store_instances(tmp_path: Path) -> None:
    persist_dir = tmp_path / "index"
    first_store = ChromaVectorStore(persist_dir, collection_name="pinakes_test")
    first_store.upsert([make_chunk("chunk_1", "persistent")], [[1.0, 0.0]])

    second_store = ChromaVectorStore(persist_dir, collection_name="pinakes_test")

    assert second_store.count() == 1
    assert second_store.search([1.0, 0.0], top_k=1)[0].chunk.text == "persistent"


def test_empty_collection_name_raises(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="collection_name cannot be empty"):
        ChromaVectorStore(tmp_path / "index", collection_name=" ")
