import json
from dataclasses import replace
from pathlib import Path

import pytest

from pinakes.graph import (
    GraphIndex,
    GraphLoadError,
    KnowledgeGraphBuilder,
    load_graph,
    save_graph,
)
from pinakes.graph_models import (
    GRAPH_SCHEMA_VERSION,
    GraphDocument,
    GraphDocumentLink,
    GraphEdge,
    GraphNode,
    KnowledgeGraph,
)
from pinakes.models import Chunk, WikiLink
from pinakes.wikilinks import document_node_id


def chunk(
    chunk_id: str,
    source_path: str,
    *,
    title: str | None = None,
    start_line: int = 1,
    links: list[WikiLink] | None = None,
) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        doc_id=f"doc_{source_path}",
        text=chunk_id,
        source_path=source_path,
        title=title or Path(source_path).stem,
        heading_path=[title or Path(source_path).stem],
        start_line=start_line,
        end_line=start_line,
        vault_section="notes",
        doc_type="general",
        is_template=False,
        content_hash=f"hash_{chunk_id}",
        wikilinks=links or [],
        has_table=False,
        has_code_block=False,
        has_list=False,
    )


def simple_graph() -> KnowledgeGraph:
    nodes = tuple(
        GraphNode(document_node_id(f"{name}.md"), f"{name}.md", name)
        for name in ("a", "b", "c", "d")
    )
    by_path = {node.source_path: node for node in nodes}
    edges = (
        GraphEdge(by_path["a.md"].node_id, by_path["b.md"].node_id, "links_to", "b"),
        GraphEdge(by_path["b.md"].node_id, by_path["c.md"].node_id, "links_to", "c"),
        GraphEdge(by_path["c.md"].node_id, by_path["a.md"].node_id, "links_to", "a"),
        GraphEdge(by_path["d.md"].node_id, by_path["b.md"].node_id, "links_to", "b"),
    )
    return KnowledgeGraph(nodes, edges)


def test_empty_input_and_inventory_only_document() -> None:
    assert KnowledgeGraphBuilder().build([]) == KnowledgeGraph()

    graph = KnowledgeGraphBuilder().build(
        [],
        documents=(GraphDocument("empty.md", "Empty"),),
    )

    assert len(graph.nodes) == 1
    assert graph.nodes[0].chunk_ids == ()


def test_build_groups_chunks_links_documents_and_backlinks() -> None:
    source_second = chunk(
        "source_2",
        "source.md",
        start_line=10,
        links=[WikiLink("target")],
    )
    source_first = chunk(
        "source_1",
        "source.md",
        start_line=1,
        links=[WikiLink("target"), WikiLink("target")],
    )
    target = chunk("target_1", "target.md")
    snapshots = [replace(value) for value in (source_second, source_first, target)]

    graph = KnowledgeGraphBuilder().build([source_second, target, source_first])
    index = GraphIndex(graph)
    source_node = index.lookup("source.md")
    target_node = index.lookup("target.md")

    assert source_node.chunk_ids == ("source_1", "source_2")
    assert len(graph.edges) == 1
    assert graph.edges[0].relation == "links_to"
    assert graph.edges[0].source_chunk_id == "source_1"
    assert index.neighbors(source_node.node_id, direction="outgoing") == (
        target_node.node_id,
    )
    assert index.neighbors(target_node.node_id, direction="incoming") == (
        source_node.node_id,
    )
    assert [source_second, source_first, target] == snapshots


def test_links_from_multiple_chunks_deduplicate_at_document_pair_level() -> None:
    graph = KnowledgeGraphBuilder().build(
        [
            chunk("a1", "a.md", links=[WikiLink("b")]),
            chunk("a2", "a.md", start_line=2, links=[WikiLink("b")]),
            chunk("b1", "b.md"),
        ]
    )

    assert len(graph.edges) == 1
    assert graph.edges[0].source_chunk_id == "a1"


def test_document_inventory_links_cover_preamble_without_fake_chunk_provenance() -> None:
    graph = KnowledgeGraphBuilder().build(
        [chunk("target", "target.md")],
        documents=(
            GraphDocument(
                "source.md",
                "Source",
                wikilinks=(GraphDocumentLink("target"),),
            ),
            GraphDocument("target.md", "target"),
        ),
    )

    assert len(graph.edges) == 1
    assert graph.edges[0].source_chunk_id is None


def test_unresolved_and_ambiguous_links_remain_visible() -> None:
    graph = KnowledgeGraphBuilder().build(
        [
            chunk(
                "source",
                "source.md",
                links=[WikiLink("missing"), WikiLink("same")],
            ),
            chunk("same_a", "a/same.md"),
            chunk("same_b", "b/same.md"),
        ]
    )

    assert [link.reason for link in graph.unresolved_links] == [
        "ambiguous",
        "not_found",
    ]
    ambiguous = graph.unresolved_links[0]
    assert len(ambiguous.candidate_node_ids) == 2


def test_relative_heading_link_resolves_without_heading_node() -> None:
    graph = KnowledgeGraphBuilder().build(
        [
            chunk("source", "folder/source.md", links=[WikiLink("./target#Result")]),
            chunk("target", "folder/target.md"),
        ]
    )

    assert len(graph.nodes) == 2
    assert len(graph.edges) == 1
    assert graph.edges[0].raw_target == "./target#Result"


def test_builder_rejects_inconsistent_duplicate_document_metadata() -> None:
    first = chunk("a", "same.md", title="First")
    second = replace(chunk("b", "same.md", title="Second"), doc_id=first.doc_id)

    with pytest.raises(ValueError, match="inconsistent"):
        KnowledgeGraphBuilder().build([first, second])


def test_builder_order_is_stable_across_input_order() -> None:
    values = [
        chunk("b", "B.md", links=[WikiLink("a")]),
        chunk("a", "a.md"),
    ]

    first = KnowledgeGraphBuilder().build(values)
    second = KnowledgeGraphBuilder().build(list(reversed(values)))

    assert first == second
    assert [node.source_path for node in first.nodes] == ["a.md", "B.md"]


@pytest.mark.parametrize(
    ("direction", "seed", "expected_paths"),
    [
        ("outgoing", "a.md", ("b.md",)),
        ("incoming", "b.md", ("a.md", "d.md")),
        ("both", "b.md", ("a.md", "c.md", "d.md")),
    ],
)
def test_neighbor_directions(
    direction: str,
    seed: str,
    expected_paths: tuple[str, ...],
) -> None:
    index = GraphIndex(simple_graph())
    node = index.lookup(seed)

    paths = tuple(
        index.nodes_by_id[node_id].source_path
        for node_id in index.neighbors(node.node_id, direction=direction)
    )

    assert set(paths) == set(expected_paths)


def test_traversal_depth_cycle_prevention_and_determinism() -> None:
    index = GraphIndex(simple_graph())
    seed = index.lookup("a.md")

    depth_zero = index.traverse([seed.node_id], max_depth=0)
    depth_two = index.traverse(
        [seed.node_id],
        max_depth=2,
        direction="outgoing",
    )

    assert [(result.node_id, result.depth) for result in depth_zero] == [
        (seed.node_id, 0)
    ]
    assert [index.nodes_by_id[result.node_id].source_path for result in depth_two] == [
        "a.md",
        "b.md",
        "c.md",
    ]
    assert [result.depth for result in depth_two] == [0, 1, 2]
    assert len({result.node_id for result in depth_two}) == len(depth_two)


def test_traversal_max_nodes_multiple_seeds_and_empty_seeds() -> None:
    index = GraphIndex(simple_graph())
    seeds = [index.lookup("d.md").node_id, index.lookup("a.md").node_id]

    traversed = index.traverse(seeds, max_depth=3, max_nodes=3)

    assert len(traversed) == 3
    assert [result.node_id for result in traversed[:2]] == seeds
    assert index.traverse([]) == ()


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"direction": "sideways"}, ValueError),
        ({"max_depth": -1}, ValueError),
        ({"max_nodes": 0}, ValueError),
    ],
)
def test_traversal_validation(kwargs: dict[str, object], error: type[Exception]) -> None:
    index = GraphIndex(simple_graph())
    seed = index.lookup("a.md").node_id

    with pytest.raises(error):
        index.traverse([seed], **kwargs)  # type: ignore[arg-type]
    with pytest.raises(KeyError):
        index.traverse(["unknown"])


def test_persistence_round_trip_deterministic_utf8_and_parent_creation(
    tmp_path: Path,
) -> None:
    graph = KnowledgeGraphBuilder().build(
        [chunk("café", "notes/café.md", title="Café")]
    )
    first = tmp_path / "one" / "graph.json"
    second = tmp_path / "two" / "graph.json"

    save_graph(graph, first)
    save_graph(graph, second)

    assert first.read_bytes() == second.read_bytes()
    assert "Café" in first.read_text(encoding="utf-8")
    assert load_graph(first) == graph
    assert json.loads(first.read_text(encoding="utf-8"))["schema_version"] == GRAPH_SCHEMA_VERSION


def test_persistence_rejects_malformed_schema_duplicates_and_bad_edges(
    tmp_path: Path,
) -> None:
    path = tmp_path / "graph.json"
    path.write_text("{bad", encoding="utf-8")
    with pytest.raises(GraphLoadError, match="parse"):
        load_graph(path)

    path.write_text(
        json.dumps(
            {
                "schema_version": "999",
                "nodes": [],
                "edges": [],
                "unresolved_links": [],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(GraphLoadError, match="schema"):
        load_graph(path)

    node_payload = {
        "node_id": "a",
        "source_path": "a.md",
        "title": "A",
        "aliases": [],
        "resolved": True,
        "chunk_ids": [],
    }
    path.write_text(
        json.dumps(
            {
                "schema_version": GRAPH_SCHEMA_VERSION,
                "nodes": [node_payload, node_payload],
                "edges": [],
                "unresolved_links": [],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(GraphLoadError, match="duplicate"):
        load_graph(path)

    path.write_text(
        json.dumps(
            {
                "schema_version": GRAPH_SCHEMA_VERSION,
                "nodes": [node_payload],
                "edges": [
                    {
                        "source_node_id": "a",
                        "target_node_id": "missing",
                        "relation": "links_to",
                        "raw_target": "missing",
                        "source_chunk_id": None,
                    }
                ],
                "unresolved_links": [],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(GraphLoadError, match="unknown target"):
        load_graph(path)
