from collections.abc import Sequence

import pytest

from pinakes.models import Chunk
from pinakes.retrieval import DenseRetriever, HybridRetriever, RerankedRetriever, Retriever
from pinakes.vector_store import SearchResult


def make_chunk(chunk_id: str) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        doc_id=f"doc_{chunk_id}",
        text=chunk_id,
        source_path=f"notes/{chunk_id}.md",
        title=chunk_id,
        heading_path=[chunk_id],
        start_line=1,
        end_line=1,
        vault_section="notes",
        doc_type="general",
        is_template=False,
        content_hash=f"hash_{chunk_id}",
        wikilinks=[],
        has_table=False,
        has_code_block=False,
        has_list=False,
    )


def results(*chunk_ids: str) -> list[SearchResult]:
    return [
        SearchResult(chunk=make_chunk(chunk_id), score=float(len(chunk_ids) - index))
        for index, chunk_id in enumerate(chunk_ids)
    ]


class FakeRetriever:
    def __init__(self, search_results: Sequence[SearchResult]) -> None:
        self.results = list(search_results)
        self.calls: list[tuple[str, int]] = []

    def search(self, query: str, *, top_k: int = 5) -> list[SearchResult]:
        self.calls.append((query, top_k))
        return self.results[:top_k]


class FakeReranker:
    model_name = "fake-reranker"

    def __init__(self, reranked_results: Sequence[SearchResult]) -> None:
        self.results = list(reranked_results)
        self.calls: list[tuple[str, list[SearchResult], int]] = []

    def rerank(
        self,
        query: str,
        candidates: Sequence[SearchResult],
        *,
        top_k: int,
    ) -> list[SearchResult]:
        self.calls.append((query, list(candidates), top_k))
        return self.results[:top_k]


def test_retriever_protocol_runtime_compatibility() -> None:
    assert isinstance(FakeRetriever([]), Retriever)


def test_dense_retriever_delegates_and_returns_underlying_results() -> None:
    searcher = FakeRetriever(results("chunk_a"))
    retriever = DenseRetriever(searcher)  # type: ignore[arg-type]

    found = retriever.search("science", top_k=7)

    assert found == searcher.results
    assert searcher.calls == [("science", 7)]


def test_reranked_retriever_calls_each_stage_once_with_distinct_k_values() -> None:
    candidates = results("candidate_a", "candidate_b")
    first_stage = FakeRetriever(candidates)
    reranked = results("candidate_b", "candidate_a")
    reranker = FakeReranker(reranked)

    found = RerankedRetriever(
        first_stage,
        reranker,
        candidate_k=8,
    ).search("query", top_k=3)

    assert first_stage.calls == [("query", 8)]
    assert reranker.calls == [("query", candidates, 3)]
    assert found == reranked


def test_reranked_retriever_requests_at_least_final_top_k() -> None:
    first_stage = FakeRetriever([])
    reranker = FakeReranker([])

    RerankedRetriever(first_stage, reranker, candidate_k=2).search(
        "query",
        top_k=5,
    )

    assert first_stage.calls == [("query", 5)]
    assert reranker.calls == [("query", [], 5)]


def test_reranked_retriever_supports_zero_candidates() -> None:
    reranker = FakeReranker([])

    found = RerankedRetriever(FakeRetriever([]), reranker).search("query")

    assert found == []
    assert len(reranker.calls) == 1


def test_reranked_retriever_preserves_reranker_order_and_chunk_objects() -> None:
    first = make_chunk("first")
    second = make_chunk("second")
    reranked = [SearchResult(second, 2.0), SearchResult(first, 1.0)]

    found = RerankedRetriever(
        FakeRetriever([SearchResult(first, 9.0), SearchResult(second, 8.0)]),
        FakeReranker(reranked),
    ).search("query", top_k=2)

    assert found == reranked
    assert found[0].chunk is second


@pytest.mark.parametrize("candidate_k", [0, -1])
def test_reranked_retriever_rejects_invalid_candidate_k(candidate_k: int) -> None:
    with pytest.raises(ValueError, match="candidate_k must be greater than zero"):
        RerankedRetriever(
            FakeRetriever([]),
            FakeReranker([]),
            candidate_k=candidate_k,
        )


@pytest.mark.parametrize("query", ["", "  "])
def test_reranked_retriever_rejects_empty_query(query: str) -> None:
    with pytest.raises(ValueError, match="query cannot be empty"):
        RerankedRetriever(FakeRetriever([]), FakeReranker([])).search(query)


def test_reranked_retriever_rejects_invalid_top_k() -> None:
    with pytest.raises(ValueError, match="top_k must be greater than zero"):
        RerankedRetriever(FakeRetriever([]), FakeReranker([])).search(
            "query",
            top_k=0,
        )


def test_hybrid_queries_each_retriever_once_with_candidate_k() -> None:
    dense = FakeRetriever(results("chunk_a"))
    sparse = FakeRetriever(results("chunk_b"))

    HybridRetriever(dense, sparse, candidate_k=8).search("query", top_k=3)

    assert dense.calls == [("query", 8)]
    assert sparse.calls == [("query", 8)]


def test_hybrid_requests_at_least_top_k_candidates() -> None:
    dense = FakeRetriever([])
    sparse = FakeRetriever([])

    HybridRetriever(dense, sparse, candidate_k=2).search("query", top_k=5)

    assert dense.calls == [("query", 5)]
    assert sparse.calls == [("query", 5)]


def test_rrf_uses_one_based_ranks_and_combines_duplicate_chunk_ids() -> None:
    dense = FakeRetriever(results("shared", "dense"))
    sparse = FakeRetriever(results("sparse", "shared"))

    found = HybridRetriever(dense, sparse, candidate_k=2, rrf_k=60).search(
        "query",
        top_k=3,
    )

    by_id = {result.chunk.chunk_id: result.score for result in found}
    assert by_id["shared"] == pytest.approx(1 / 61 + 1 / 62)
    assert by_id["dense"] == pytest.approx(1 / 62)
    assert by_id["sparse"] == pytest.approx(1 / 61)
    assert found[0].chunk.chunk_id == "shared"


def test_weights_change_rrf_contributions() -> None:
    dense = FakeRetriever(results("dense"))
    sparse = FakeRetriever(results("sparse"))

    found = HybridRetriever(
        dense,
        sparse,
        rrf_k=10,
        dense_weight=2.0,
        bm25_weight=0.5,
    ).search("query", top_k=2)

    assert [result.chunk.chunk_id for result in found] == ["dense", "sparse"]
    assert found[0].score == pytest.approx(2.0 / 11)
    assert found[1].score == pytest.approx(0.5 / 11)


def test_same_chunk_preserves_first_original_chunk_object() -> None:
    dense_chunk = make_chunk("shared")
    sparse_chunk = make_chunk("shared")
    dense = FakeRetriever([SearchResult(dense_chunk, 0.9)])
    sparse = FakeRetriever([SearchResult(sparse_chunk, 5.0)])

    found = HybridRetriever(dense, sparse).search("query", top_k=1)

    assert found[0].chunk is dense_chunk


@pytest.mark.parametrize(
    ("dense_ids", "sparse_ids", "expected"),
    [
        (("chunk_a",), (), ["chunk_a"]),
        ((), ("chunk_b",), ["chunk_b"]),
        ((), (), []),
    ],
)
def test_empty_retriever_results_are_supported(
    dense_ids: tuple[str, ...],
    sparse_ids: tuple[str, ...],
    expected: list[str],
) -> None:
    found = HybridRetriever(
        FakeRetriever(results(*dense_ids)),
        FakeRetriever(results(*sparse_ids)),
    ).search("query")

    assert [result.chunk.chunk_id for result in found] == expected


def test_deterministic_ties_use_chunk_id_and_results_are_truncated() -> None:
    found = HybridRetriever(
        FakeRetriever(results("chunk_b")),
        FakeRetriever(results("chunk_a")),
        rrf_k=60,
    ).search("query", top_k=1)

    assert [result.chunk.chunk_id for result in found] == ["chunk_a"]


@pytest.mark.parametrize("query", ["", "  "])
def test_hybrid_rejects_empty_query(query: str) -> None:
    with pytest.raises(ValueError, match="query cannot be empty"):
        HybridRetriever(FakeRetriever([]), FakeRetriever([])).search(query)


def test_hybrid_rejects_invalid_top_k() -> None:
    with pytest.raises(ValueError, match="top_k must be greater than zero"):
        HybridRetriever(FakeRetriever([]), FakeRetriever([])).search("query", top_k=0)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"candidate_k": 0}, "candidate_k must be greater than zero"),
        ({"rrf_k": 0}, "rrf_k must be greater than zero"),
        ({"dense_weight": -1.0}, "dense_weight cannot be negative"),
        ({"bm25_weight": -1.0}, "bm25_weight cannot be negative"),
        ({"dense_weight": float("nan")}, "dense_weight must be finite"),
        ({"bm25_weight": float("inf")}, "bm25_weight must be finite"),
        (
            {"dense_weight": 0.0, "bm25_weight": 0.0},
            "dense_weight and bm25_weight cannot both be zero",
        ),
    ],
)
def test_hybrid_rejects_invalid_configuration(
    kwargs: dict[str, float | int],
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        HybridRetriever(FakeRetriever([]), FakeRetriever([]), **kwargs)
