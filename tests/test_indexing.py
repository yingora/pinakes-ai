import json
from pathlib import Path

import pytest

from pinakes.indexing import ChunkLoadError, Indexer, IndexingReport, SemanticSearcher, load_chunks
from pinakes.models import Chunk, WikiLink
from pinakes.search_text import SEARCH_TEXT_VERSION, build_search_text
from pinakes.vector_store import INDEX_SCHEMA_VERSION, SearchResult


def make_chunk(chunk_id: str = "chunk_1", text: str = "alpha text") -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        doc_id="doc_1",
        text=text,
        source_path="notes/example.md",
        title="Example",
        heading_path=["Example", "Section"],
        start_line=3,
        end_line=6,
        vault_section="notes",
        doc_type="general",
        is_template=False,
        content_hash="abc123",
        wikilinks=[WikiLink(target="Target", alias="alias")],
        has_table=False,
        has_code_block=False,
        has_list=True,
    )


class FakeEmbeddingProvider:
    model_name = "fake-model"

    def __init__(self, embeddings: list[list[float]] | None = None) -> None:
        self.embeddings = embeddings or [[1.0, 0.0]]
        self.document_calls: list[list[str]] = []
        self.query_calls: list[str] = []

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.document_calls.append(texts)
        return self.embeddings

    def embed_query(self, text: str) -> list[float]:
        self.query_calls.append(text)
        return [0.5, 0.5]


class FakeVectorStore:
    def __init__(self) -> None:
        self.prepare_calls: list[tuple[str, bool]] = []
        self.upsert_calls: list[tuple[list[Chunk], list[list[float]]]] = []
        self.search_calls: list[tuple[list[float], int]] = []
        self.results = [SearchResult(chunk=make_chunk(), score=0.9)]

    def prepare_index(self, embedding_model: str, *, rebuild: bool = False) -> bool:
        self.prepare_calls.append((embedding_model, rebuild))
        return rebuild

    def validate_compatibility(self, embedding_model: str) -> None:
        return None

    def upsert(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        self.upsert_calls.append((chunks, embeddings))

    def search(self, query_embedding: list[float], *, top_k: int = 5) -> list[SearchResult]:
        self.search_calls.append((query_embedding, top_k))
        return self.results

    def count(self) -> int:
        return len(self.upsert_calls)


def test_valid_sprint_1_json_loads_into_chunks(tmp_path: Path) -> None:
    chunk = make_chunk()
    payload = {
        "documents": [],
        "chunks": [
            {
                "chunk_id": chunk.chunk_id,
                "doc_id": chunk.doc_id,
                "text": chunk.text,
                "source_path": chunk.source_path,
                "title": chunk.title,
                "heading_path": chunk.heading_path,
                "start_line": chunk.start_line,
                "end_line": chunk.end_line,
                "vault_section": chunk.vault_section,
                "doc_type": chunk.doc_type,
                "is_template": chunk.is_template,
                "content_hash": chunk.content_hash,
                "wikilinks": [{"target": "Target", "alias": "alias"}],
                "has_table": chunk.has_table,
                "has_code_block": chunk.has_code_block,
                "has_list": chunk.has_list,
            }
        ],
    }
    path = tmp_path / "chunks.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    loaded = load_chunks(path)

    assert loaded == [chunk]


def test_malformed_json_gives_clear_error(tmp_path: Path) -> None:
    path = tmp_path / "chunks.json"
    path.write_text("{not json", encoding="utf-8")

    with pytest.raises(ChunkLoadError, match="Could not parse chunk JSON"):
        load_chunks(path)


def test_invalid_top_level_json_structure_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "chunks.json"
    path.write_text(json.dumps([]), encoding="utf-8")

    with pytest.raises(ChunkLoadError, match="object with a 'chunks' list"):
        load_chunks(path)


def test_missing_required_chunk_fields_are_rejected(tmp_path: Path) -> None:
    path = tmp_path / "chunks.json"
    path.write_text(json.dumps({"chunks": [{"chunk_id": "chunk_1"}]}), encoding="utf-8")

    with pytest.raises(ChunkLoadError, match="missing required field 'doc_id'"):
        load_chunks(path)


def test_indexer_preserves_order_and_sends_vectors_to_store() -> None:
    chunks = [make_chunk("chunk_1", "first"), make_chunk("chunk_2", "second")]
    provider = FakeEmbeddingProvider([[1.0, 0.0], [0.0, 1.0]])
    store = FakeVectorStore()

    report = Indexer(provider, store).index(chunks)

    assert provider.document_calls == [
        [build_search_text(chunks[0]), build_search_text(chunks[1])]
    ]
    assert store.upsert_calls == [(chunks, [[1.0, 0.0], [0.0, 1.0]])]
    assert store.upsert_calls[0][0][0] is chunks[0]
    assert store.prepare_calls == [("fake-model", False)]
    assert report == IndexingReport(
        input_chunks=2,
        indexed_chunks=2,
        collection_size=1,
        embedding_model="fake-model",
        search_text_version=SEARCH_TEXT_VERSION,
        index_schema_version=INDEX_SCHEMA_VERSION,
        rebuilt=False,
    )


def test_indexer_empty_input_does_not_embed_or_upsert() -> None:
    provider = FakeEmbeddingProvider()
    store = FakeVectorStore()

    report = Indexer(provider, store).index([])

    assert provider.document_calls == []
    assert store.upsert_calls == []
    assert store.prepare_calls == [("fake-model", False)]
    assert report.input_chunks == 0
    assert report.indexed_chunks == 0


def test_indexer_rejects_embedding_count_mismatch() -> None:
    provider = FakeEmbeddingProvider([[1.0, 0.0]])
    store = FakeVectorStore()

    with pytest.raises(ValueError, match="embedding count must match chunk count"):
        Indexer(provider, store).index([make_chunk("chunk_1"), make_chunk("chunk_2")])

    assert store.upsert_calls == []


def test_indexer_forwards_rebuild_and_reports_it() -> None:
    provider = FakeEmbeddingProvider()
    store = FakeVectorStore()

    report = Indexer(provider, store).index([make_chunk()], rebuild=True)

    assert store.prepare_calls == [("fake-model", True)]
    assert report.rebuilt is True


def test_compatible_reindex_retains_upsert_semantics() -> None:
    chunk = make_chunk()
    provider = FakeEmbeddingProvider()
    store = FakeVectorStore()
    indexer = Indexer(provider, store)

    indexer.index([chunk])
    indexer.index([chunk])

    assert store.prepare_calls == [
        ("fake-model", False),
        ("fake-model", False),
    ]
    assert len(store.upsert_calls) == 2


def test_search_embeds_query_once_and_passes_top_k() -> None:
    provider = FakeEmbeddingProvider()
    store = FakeVectorStore()

    results = SemanticSearcher(provider, store).search("find science", top_k=7)

    assert results == store.results
    assert provider.query_calls == ["find science"]
    assert store.search_calls == [([0.5, 0.5], 7)]


def test_search_validates_query_and_top_k() -> None:
    searcher = SemanticSearcher(FakeEmbeddingProvider(), FakeVectorStore())

    with pytest.raises(ValueError, match="query cannot be empty"):
        searcher.search("   ")

    with pytest.raises(ValueError, match="top_k must be greater than zero"):
        searcher.search("query", top_k=0)
