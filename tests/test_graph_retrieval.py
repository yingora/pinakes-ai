from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import pytest

from pinakes.graph import GraphIndex, KnowledgeGraphBuilder
from pinakes.graph_retrieval import GraphAugmentedRetriever
from pinakes.models import Chunk, WikiLink
from pinakes.retrieval import RerankedRetriever
from pinakes.vector_store import SearchResult


def chunk(
    chunk_id: str,
    source_path: str,
    *,
    start_line: int = 1,
    links: list[WikiLink] | None = None,
    doc_type: str = "general",
    vault_section: str = "notes",
    is_template: bool = False,
) -> Chunk:
    title = Path(source_path).stem
    return Chunk(
        chunk_id,
        f"doc_{source_path}",
        chunk_id,
        source_path,
        title,
        [title],
        start_line,
        start_line,
        vault_section,
        doc_type,
        is_template,
        f"hash_{chunk_id}",
        links or [],
        False,
        False,
        False,
    )


class FakeRetriever:
    def __init__(self, results: Sequence[SearchResult]) -> None:
        self.results = list(results)
        self.calls: list[tuple[str, int]] = []

    def search(self, query: str, *, top_k: int = 5) -> list[SearchResult]:
        self.calls.append((query, top_k))
        return self.results[:top_k]


class FakeReranker:
    model_name = "fake"

    def __init__(self) -> None:
        self.calls: list[tuple[str, list[SearchResult], int]] = []

    def rerank(
        self,
        query: str,
        candidates: Sequence[SearchResult],
        *,
        top_k: int,
    ) -> list[SearchResult]:
        self.calls.append((query, list(candidates), top_k))
        return [
            SearchResult(result.chunk, float(index))
            for index, result in enumerate(reversed(candidates[:top_k]), start=1)
        ]


def fixture() -> tuple[list[Chunk], GraphIndex]:
    chunks = [
        chunk("a1", "a.md", links=[WikiLink("b")]),
        chunk("a2", "a.md", start_line=2),
        chunk("b1", "b.md", links=[WikiLink("c")]),
        chunk("b2", "b.md", start_line=2),
        chunk("b3", "b.md", start_line=3),
        chunk("c1", "c.md"),
        chunk("d1", "d.md", links=[WikiLink("a")]),
    ]
    return chunks, GraphIndex(KnowledgeGraphBuilder().build(chunks))


def retriever(
    seed_results: Sequence[SearchResult],
    *,
    chunks: list[Chunk] | None = None,
    index: GraphIndex | None = None,
    **kwargs: object,
) -> tuple[GraphAugmentedRetriever, FakeRetriever]:
    if chunks is None or index is None:
        chunks, index = fixture()
    seed = FakeRetriever(seed_results)
    return (
        GraphAugmentedRetriever(seed, index, chunks, **kwargs),  # type: ignore[arg-type]
        seed,
    )


def test_seed_retriever_called_once_with_at_least_seed_k_and_top_k() -> None:
    chunks, index = fixture()
    graph_retriever, seed = retriever(
        [SearchResult(chunks[0], 99.0)],
        chunks=chunks,
        index=index,
        seed_k=3,
    )

    graph_retriever.search("query", top_k=5)

    assert seed.calls == [("query", 5)]


@pytest.mark.parametrize(
    ("direction", "expected"),
    [
        ("outgoing", {"a1", "b1", "b2"}),
        ("incoming", {"a1", "d1"}),
        ("both", {"a1", "b1", "b2", "d1"}),
    ],
)
def test_directional_expansion(direction: str, expected: set[str]) -> None:
    chunks, index = fixture()
    found, _ = retriever(
        [SearchResult(chunks[0], 1.0)],
        chunks=chunks,
        index=index,
        direction=direction,
        max_chunks_per_graph_node=2,
    )

    results = found.search("query", top_k=10)

    assert {result.chunk.chunk_id for result in results} == expected


def test_depth_two_reaches_second_hop_and_depth_zero_preserves_seeds_only() -> None:
    chunks, index = fixture()
    depth_two, _ = retriever(
        [SearchResult(chunks[0], 1.0)],
        chunks=chunks,
        index=index,
        direction="outgoing",
        max_depth=2,
        max_chunks_per_graph_node=1,
    )
    depth_zero, _ = retriever(
        [SearchResult(chunks[0], 1.0)],
        chunks=chunks,
        index=index,
        max_depth=0,
    )

    assert [result.chunk.chunk_id for result in depth_two.search("q", top_k=10)] == [
        "a1",
        "b1",
        "c1",
    ]
    assert [result.chunk.chunk_id for result in depth_zero.search("q")] == ["a1"]


def test_template_seed_and_graph_candidate_are_excluded() -> None:
    values = [
        chunk("a", "a.md", links=[WikiLink("template")]),
        chunk("template", "template.md", is_template=True),
    ]
    index = GraphIndex(KnowledgeGraphBuilder().build(values))
    found, _ = retriever(
        [SearchResult(values[1], 10.0), SearchResult(values[0], 9.0)],
        chunks=values,
        index=index,
        direction="outgoing",
    )

    results = found.search("q", top_k=10)

    assert [result.chunk.chunk_id for result in results] == ["a"]
    assert found.last_summary.template_candidates_filtered == 1


def test_template_node_does_not_propagate_to_its_neighbors() -> None:
    values = [
        chunk("a", "a.md", links=[WikiLink("template")]),
        chunk(
            "template",
            "template.md",
            links=[WikiLink("hidden")],
            is_template=True,
        ),
        chunk("hidden", "hidden.md"),
    ]
    index = GraphIndex(KnowledgeGraphBuilder().build(values))
    found, _ = retriever(
        [SearchResult(values[0], 1.0)],
        chunks=values,
        index=index,
        direction="outgoing",
        max_depth=2,
    )

    assert [result.chunk.chunk_id for result in found.search("q", top_k=10)] == [
        "a"
    ]


def test_reached_navigation_node_is_evidence_but_not_a_bridge() -> None:
    values = [
        chunk("seed", "seed.md", links=[WikiLink("equipment-index")]),
        chunk(
            "navigation",
            "equipment-index.md",
            links=[WikiLink("unrelated")],
        ),
        chunk("unrelated", "unrelated.md"),
    ]
    index = GraphIndex(KnowledgeGraphBuilder().build(values))
    found, _ = retriever(
        [SearchResult(values[0], 1.0)],
        chunks=values,
        index=index,
        direction="outgoing",
        max_depth=2,
    )

    results = found.search("q", top_k=10)

    assert [result.chunk.chunk_id for result in results] == ["seed", "navigation"]
    diagnostic = next(
        item for item in found.last_diagnostics if item.chunk_id == "navigation"
    )
    assert diagnostic.document_role == "navigation"


def test_navigation_seed_neighbors_are_penalized_capped_and_do_not_propagate() -> None:
    links = [WikiLink(name) for name in ("a", "b", "c", "d", "e")]
    values = [
        chunk("navigation", "directory.md", links=links, doc_type="navigation"),
        chunk("a", "a.md", links=[WikiLink("deep")]),
        chunk("b", "b.md"),
        chunk("c", "c.md"),
        chunk("d", "d.md"),
        chunk("e", "e.md"),
        chunk("deep", "deep.md"),
    ]
    index = GraphIndex(KnowledgeGraphBuilder().build(values))
    found, _ = retriever(
        [SearchResult(values[0], 1.0)],
        chunks=values,
        index=index,
        direction="outgoing",
        max_depth=2,
        navigation_penalty=0.25,
    )

    results = found.search("q", top_k=20)
    by_id = {result.chunk.chunk_id: result for result in results}

    assert set(by_id) == {"navigation", "a", "b", "c", "d"}
    assert by_id["a"].score == pytest.approx((1 / 61) * 0.25)
    assert found.last_summary.navigation_origin_candidates == 4
    assert all(
        diagnostic.navigation_origin
        for diagnostic in found.last_diagnostics
        if diagnostic.introduced_by_graph
    )


def test_graph_scores_decay_with_depth() -> None:
    values = [
        chunk("a", "a.md", links=[WikiLink("b")]),
        chunk("b", "b.md", links=[WikiLink("c")]),
        chunk("c", "c.md"),
    ]
    index = GraphIndex(KnowledgeGraphBuilder().build(values))
    found, _ = retriever(
        [SearchResult(values[0], 1000.0)],
        chunks=values,
        index=index,
        direction="outgoing",
        max_depth=2,
        distance_decay=0.25,
        max_chunks_per_graph_node=1,
    )

    by_id = {
        result.chunk.chunk_id: result.score
        for result in found.search("q", top_k=10)
    }

    assert by_id["b"] == pytest.approx(1 / 61)
    assert by_id["c"] == pytest.approx(
        0.5 * (1 / 61) * (1 + 1 / (2**0.5)) * 0.25
    )
    assert by_id["b"] > by_id["c"]


def test_equal_distance_neighbor_from_stronger_seed_scores_higher() -> None:
    values = [
        chunk("strong", "strong.md", links=[WikiLink("x")]),
        chunk("weak", "weak.md", links=[WikiLink("y")]),
        chunk("x", "x.md"),
        chunk("y", "y.md"),
    ]
    index = GraphIndex(KnowledgeGraphBuilder().build(values))
    found, _ = retriever(
        [SearchResult(values[0], -999.0), SearchResult(values[1], 999.0)],
        chunks=values,
        index=index,
        direction="outgoing",
        max_chunks_per_graph_node=1,
    )

    by_id = {
        result.chunk.chunk_id: result.score
        for result in found.search("q", top_k=10)
    }

    assert by_id["x"] == pytest.approx(1 / 61)
    assert by_id["y"] == pytest.approx(1 / 62)
    assert by_id["x"] > by_id["y"]


def test_cross_section_neighbor_order_promotes_document_diversity() -> None:
    values = [
        chunk(
            "seed",
            "projects/seed.md",
            links=[WikiLink("same"), WikiLink("equipment/cross")],
            vault_section="projects",
        ),
        chunk("same", "projects/same.md", vault_section="projects"),
        chunk("cross", "equipment/cross.md", vault_section="equipment"),
    ]
    index = GraphIndex(KnowledgeGraphBuilder().build(values))
    found, _ = retriever(
        [SearchResult(values[0], 1.0)],
        chunks=values,
        index=index,
        direction="outgoing",
    )

    by_id = {
        result.chunk.chunk_id: result.score
        for result in found.search("q", top_k=10)
    }

    assert by_id["cross"] > by_id["same"]


def test_cycles_are_safe_and_duplicate_neighbor_uses_best_seed_provenance() -> None:
    values = [
        chunk("a", "a.md", links=[WikiLink("shared")]),
        chunk("b", "b.md", links=[WikiLink("shared")]),
        chunk("shared", "shared.md", links=[WikiLink("a")]),
    ]
    index = GraphIndex(KnowledgeGraphBuilder().build(values))
    found, _ = retriever(
        [SearchResult(values[0], 1.0), SearchResult(values[1], 0.5)],
        chunks=values,
        index=index,
        direction="outgoing",
        max_depth=5,
    )

    first = found.search("q", top_k=20)
    second = found.search("q", top_k=20)
    diagnostic = next(
        item for item in found.last_diagnostics if item.chunk_id == "shared"
    )

    assert [result.chunk.chunk_id for result in first] == [
        result.chunk.chunk_id for result in second
    ]
    assert [result.score for result in first] == [result.score for result in second]
    assert len([result for result in first if result.chunk.chunk_id == "shared"]) == 1
    assert diagnostic.originating_seed_source_path == "a.md"
    assert diagnostic.originating_seed_rank == 1


def test_representative_chunks_are_bounded_in_source_order() -> None:
    chunks, index = fixture()
    found, _ = retriever(
        [SearchResult(chunks[0], 1.0)],
        chunks=list(reversed(chunks)),
        index=index,
        direction="outgoing",
        max_chunks_per_graph_node=2,
    )

    results = found.search("q", top_k=10)

    assert [result.chunk.chunk_id for result in results] == ["a1", "b1", "b2"]


def test_seed_and_graph_candidates_are_deduplicated_and_seed_object_is_preserved() -> None:
    chunks, index = fixture()
    original = replace(chunks[2])
    found, _ = retriever(
        [SearchResult(chunks[0], 5.0), SearchResult(original, 4.0)],
        chunks=chunks,
        index=index,
        direction="outgoing",
    )

    results = found.search("q", top_k=10)
    b = next(result for result in results if result.chunk.chunk_id == "b1")

    assert len({result.chunk.chunk_id for result in results}) == len(results)
    assert b.chunk is original
    assert b.score == pytest.approx(1 / 62)


def test_rank_fusion_does_not_add_raw_seed_scores_and_weight_changes_graph_score() -> None:
    chunks, index = fixture()
    low, _ = retriever(
        [SearchResult(chunks[0], 1000.0)],
        chunks=chunks,
        index=index,
        direction="outgoing",
        graph_weight=0.25,
        max_chunks_per_graph_node=1,
    )
    high, _ = retriever(
        [SearchResult(chunks[0], -1000.0)],
        chunks=chunks,
        index=index,
        direction="outgoing",
        graph_weight=2.0,
        max_chunks_per_graph_node=1,
    )

    low_results = low.search("q", top_k=2)
    high_results = high.search("q", top_k=2)

    assert low_results[0].score == pytest.approx(1 / 61)
    assert high_results[0].chunk.chunk_id == "b1"
    assert high_results[0].score == pytest.approx(4 / 61)


def test_no_resolvable_seed_empty_graph_and_unresolved_links_do_not_crash() -> None:
    orphan = chunk("orphan", "orphan.md")
    empty_index = GraphIndex(KnowledgeGraphBuilder().build([]))
    found, _ = retriever(
        [SearchResult(orphan, 1.0)],
        chunks=[orphan],
        index=empty_index,
    )

    assert found.search("q")[0].chunk is orphan

    unresolved = chunk("a", "a.md", links=[WikiLink("missing")])
    index = GraphIndex(KnowledgeGraphBuilder().build([unresolved]))
    found, _ = retriever(
        [SearchResult(unresolved, 1.0)],
        chunks=[unresolved],
        index=index,
    )
    assert [result.chunk.chunk_id for result in found.search("q")] == ["a"]


def test_max_graph_nodes_top_k_deterministic_ties_and_diagnostics() -> None:
    chunks, index = fixture()
    found, _ = retriever(
        [SearchResult(chunks[0], 1.0)],
        chunks=chunks,
        index=index,
        direction="both",
        max_graph_nodes=1,
        max_chunks_per_graph_node=2,
    )

    results = found.search("q", top_k=2)

    assert len(results) == 2
    assert len(found.last_diagnostics) >= 2
    graph_diagnostic = next(
        diagnostic
        for diagnostic in found.last_diagnostics
        if diagnostic.introduced_by_graph
    )
    assert graph_diagnostic.graph_depth == 1
    assert graph_diagnostic.originating_seed_source_path == "a.md"


def test_graph_candidates_can_be_passed_to_reranked_retriever() -> None:
    chunks, index = fixture()
    graph_retriever, _ = retriever(
        [SearchResult(chunks[0], 1.0)],
        chunks=chunks,
        index=index,
        direction="outgoing",
    )

    reranker = FakeReranker()
    wrapper = RerankedRetriever(
        graph_retriever,
        reranker,
        candidate_k=4,
    )
    found = wrapper.search("q", top_k=2)

    assert len(found) == 2
    assert "b1" in {
        candidate.chunk.chunk_id for candidate in reranker.calls[0][1]
    }
    assert len(wrapper.graph_diagnostics) > 0
    assert wrapper.graph_summary == graph_retriever.last_summary


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"seed_k": 0}, "seed_k"),
        ({"max_depth": -1}, "max_depth"),
        ({"direction": "sideways"}, "direction"),
        ({"max_graph_nodes": 0}, "max_graph_nodes"),
        ({"max_chunks_per_graph_node": 0}, "max_chunks"),
        ({"graph_weight": -1}, "graph_weight"),
        ({"graph_weight": float("nan")}, "finite"),
        ({"distance_decay": -0.1}, "distance_decay"),
        ({"distance_decay": 1.1}, "distance_decay"),
        ({"navigation_penalty": float("nan")}, "finite"),
        ({"navigation_penalty": 1.1}, "navigation_penalty"),
        ({"rrf_k": 0}, "rrf_k"),
    ],
)
def test_configuration_validation(kwargs: dict[str, object], message: str) -> None:
    chunks, index = fixture()

    with pytest.raises(ValueError, match=message):
        GraphAugmentedRetriever(FakeRetriever([]), index, chunks, **kwargs)  # type: ignore[arg-type]


def test_query_and_top_k_validation() -> None:
    found, _ = retriever([])

    with pytest.raises(ValueError, match="query"):
        found.search(" ")
    with pytest.raises(ValueError, match="top_k"):
        found.search("q", top_k=0)
