from dataclasses import FrozenInstanceError

import pytest

from pinakes.graph_models import (
    GraphEdge,
    GraphNode,
    KnowledgeGraph,
    UnresolvedLink,
)
from pinakes.wikilinks import document_node_id


def node(node_id: str = "node_a") -> GraphNode:
    return GraphNode(node_id, "notes/a.md", "A", ("Alias",), True, ("chunk_a",))


def test_models_are_immutable_and_tuple_based() -> None:
    value = node()

    with pytest.raises(FrozenInstanceError):
        value.title = "Changed"  # type: ignore[misc]
    assert isinstance(value.aliases, tuple)
    assert isinstance(value.chunk_ids, tuple)


def test_document_node_identity_ignores_content_and_normalizes_separators() -> None:
    assert document_node_id(r"notes\a.md") == document_node_id("notes/a.md")
    assert document_node_id("notes/a.md") == document_node_id("notes/a.md")


def test_only_links_to_edge_relation_is_accepted() -> None:
    with pytest.raises(ValueError, match="links_to"):
        GraphEdge("a", "b", "uses", "b")


def test_unresolved_diagnostics_represent_missing_and_ambiguous_targets() -> None:
    missing = UnresolvedLink("a", "Missing", "Missing", "not_found")
    ambiguous = UnresolvedLink(
        "a",
        "Same",
        "Same",
        "ambiguous",
        candidate_node_ids=("b", "c"),
    )

    assert missing.reason == "not_found"
    assert ambiguous.candidate_node_ids == ("b", "c")
    with pytest.raises(ValueError, match="at least two"):
        UnresolvedLink("a", "Same", "Same", "ambiguous", candidate_node_ids=("b",))


def test_graph_rejects_duplicate_nodes_and_invalid_edge_references() -> None:
    with pytest.raises(ValueError, match="duplicate"):
        KnowledgeGraph((node(), node()), (), ())
    with pytest.raises(ValueError, match="unknown target"):
        KnowledgeGraph(
            (node(),),
            (GraphEdge("node_a", "missing", "links_to", "Missing"),),
            (),
        )


def test_unresolved_placeholder_nodes_are_not_used_in_this_design() -> None:
    with pytest.raises(ValueError, match="must be resolved"):
        GraphNode("placeholder", "missing.md", "Missing", resolved=False)
