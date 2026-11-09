from pinakes.bm25 import BM25Retriever, build_searchable_text, tokenize
from pinakes.models import Chunk
from pinakes.retrieval import HybridRetriever
from pinakes.search_text import build_search_text
from pinakes.vector_store import SearchResult

import pytest


def make_chunk(
    chunk_id: str,
    text: str,
    *,
    title: str = "Example",
    heading_path: list[str] | None = None,
    source_path: str = "notes/example.md",
) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        doc_id=f"doc_{chunk_id}",
        text=text,
        source_path=source_path,
        title=title,
        heading_path=heading_path or [title],
        start_line=1,
        end_line=2,
        vault_section="notes",
        doc_type="general",
        is_template=False,
        content_hash=f"hash_{chunk_id}",
        wikilinks=[],
        has_table=False,
        has_code_block=False,
        has_list=False,
    )


def test_tokenizer_lowercases_words() -> None:
    assert tokenize("ZEPHYR aurora PyTorch") == ["zephyr", "aurora", "pytorch"]


def test_tokenizer_preserves_and_splits_technical_identifiers() -> None:
    tokens = tokenize("CALIBRA-2 v2.1 camera_calibration O*NET all-MiniLM-L6-v2 DEMO-LAB")

    assert "calibra-2" in tokens
    assert {"calibra", "2"} <= set(tokens)
    assert "v2.1" in tokens
    assert {"v2", "1"} <= set(tokens)
    assert "camera_calibration" in tokens
    assert {"camera", "calibration"} <= set(tokens)
    assert "o*net" in tokens
    assert {"o", "net"} <= set(tokens)
    assert "all-minilm-l6-v2" in tokens
    assert {"all", "minilm", "l6", "v2"} <= set(tokens)
    assert "demo-lab" in tokens


def test_searchable_text_contains_general_context_without_mutating_text() -> None:
    chunk = make_chunk(
        "chunk_1",
        "Original body.",
        title="ZEPHYR",
        heading_path=["ZEPHYR", "Current State"],
        source_path=r"10-projects\ZEPHYR\overview.md",
    )

    searchable = build_searchable_text(chunk)

    assert "Title: ZEPHYR" in searchable
    assert "Section: ZEPHYR > Current State" in searchable
    assert "Source: 10-projects/ZEPHYR/overview.md" in searchable
    assert "Filename: overview.md" in searchable
    assert searchable.endswith("Original body.")
    assert chunk.text == "Original body."


def test_bm25_uses_the_shared_canonical_search_text_helper() -> None:
    assert build_searchable_text is build_search_text


def test_empty_corpus_search_returns_empty_list() -> None:
    retriever = BM25Retriever([])

    assert retriever.search("query") == []


@pytest.mark.parametrize("query", ["", "   "])
def test_empty_query_is_rejected(query: str) -> None:
    with pytest.raises(ValueError, match="query cannot be empty"):
        BM25Retriever([]).search(query)


@pytest.mark.parametrize("top_k", [0, -1])
def test_invalid_top_k_is_rejected(top_k: int) -> None:
    with pytest.raises(ValueError, match="top_k must be greater than zero"):
        BM25Retriever([]).search("query", top_k=top_k)


def test_search_returns_best_first_and_respects_result_count() -> None:
    chunks = [
        make_chunk("chunk_c", "generic optics"),
        make_chunk("chunk_a", "zephyr resonant illumination"),
        make_chunk("chunk_b", "aurora microscopy"),
    ]

    results = BM25Retriever(chunks).search("zephyr", top_k=2)

    assert [result.chunk.chunk_id for result in results] == ["chunk_a"]
    assert results[0].score > 0


@pytest.mark.parametrize(
    ("query", "chunks", "expected_id"),
    [
        (
            "ZEPHYR",
            [
                make_chunk("chunk_a", "body", title="ZEPHYR"),
                make_chunk("chunk_b", "body", title="Other"),
                make_chunk("chunk_c", "body", title="Third"),
            ],
            "chunk_a",
        ),
        (
            "calibration",
            [
                make_chunk("chunk_a", "body", heading_path=["Instrument", "Calibration"]),
                make_chunk("chunk_b", "body", heading_path=["Instrument", "Use"]),
                make_chunk("chunk_c", "body", heading_path=["Instrument", "Repair"]),
            ],
            "chunk_a",
        ),
        (
            "calibra",
            [
                make_chunk("chunk_a", "body", source_path="equipment/CALIBRA-BEAM.md"),
                make_chunk("chunk_b", "body", source_path="equipment/camera.md"),
                make_chunk("chunk_c", "body", source_path="equipment/stage.md"),
            ],
            "chunk_a",
        ),
    ],
)
def test_context_fields_contribute_to_retrieval(
    query: str,
    chunks: list[Chunk],
    expected_id: str,
) -> None:
    assert BM25Retriever(chunks).search(query, top_k=1)[0].chunk.chunk_id == expected_id


def test_original_chunk_objects_and_text_are_preserved() -> None:
    chunk = make_chunk("chunk_1", "Unique original body")
    others = [
        make_chunk("chunk_2", "unrelated alpha"),
        make_chunk("chunk_3", "unrelated beta"),
    ]

    result = BM25Retriever([chunk, *others]).search("unique", top_k=1)[0]

    assert result.chunk is chunk
    assert result.chunk.text == "Unique original body"


def test_duplicate_text_with_different_ids_remains_distinguishable() -> None:
    first = make_chunk("chunk_a", "same text")
    second = make_chunk("chunk_b", "same text")
    others = [
        make_chunk("chunk_c", "alpha"),
        make_chunk("chunk_d", "beta"),
        make_chunk("chunk_e", "gamma"),
    ]

    results = BM25Retriever([second, first, *others]).search("same", top_k=2)

    assert [result.chunk.chunk_id for result in results] == ["chunk_a", "chunk_b"]
    assert results[0].chunk is first
    assert results[1].chunk is second


def test_no_match_returns_empty_results() -> None:
    chunks = [
        make_chunk("chunk_b", "beta"),
        make_chunk("chunk_a", "alpha"),
    ]

    results = BM25Retriever(chunks).search("unmatched-token", top_k=5)

    assert results == []


def test_zero_score_candidates_are_excluded() -> None:
    chunks = [
        make_chunk("chunk_a", "needle"),
        make_chunk("chunk_b", "haystack"),
    ]

    assert BM25Retriever(chunks).search("needle", top_k=5) == []


def test_one_positive_match_does_not_return_zero_evidence_chunks() -> None:
    chunks = [
        make_chunk("chunk_a", "zephyr resonant illumination"),
        make_chunk("chunk_b", "aurora microscopy"),
        make_chunk("chunk_c", "camera calibration"),
    ]

    results = BM25Retriever(chunks).search("zephyr", top_k=5)

    assert [result.chunk.chunk_id for result in results] == ["chunk_a"]
    assert results[0].score > 0


def test_no_match_bm25_contributes_no_sparse_rrf_candidates() -> None:
    dense_chunk = make_chunk("dense", "semantic evidence")

    class DenseOnlyRetriever:
        def search(self, query: str, *, top_k: int = 5) -> list[SearchResult]:
            return [SearchResult(dense_chunk, 0.8)]

    sparse = BM25Retriever(
        [
            make_chunk("sparse_a", "alpha"),
            make_chunk("sparse_b", "beta"),
        ]
    )

    found = HybridRetriever(DenseOnlyRetriever(), sparse).search(
        "unmatched-token",
        top_k=5,
    )

    assert [result.chunk.chunk_id for result in found] == ["dense"]
    assert found[0].score == pytest.approx(1 / 61)
