"""Immutable typed models for the Pinakes document-link graph."""

from __future__ import annotations

from dataclasses import dataclass


GRAPH_SCHEMA_VERSION = "1"
LINK_RELATION = "links_to"
UNRESOLVED_REASONS = frozenset({"not_found", "ambiguous", "invalid_target"})


def _require_non_empty(value: str, field: str) -> None:
    if not value.strip():
        raise ValueError(f"{field} cannot be empty")


@dataclass(frozen=True)
class GraphNode:
    """One Markdown document represented without duplicating chunk bodies."""

    node_id: str
    source_path: str
    title: str
    aliases: tuple[str, ...] = ()
    resolved: bool = True
    chunk_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _require_non_empty(self.node_id, "node_id")
        _require_non_empty(self.source_path, "source_path")
        _require_non_empty(self.title, "title")
        if not self.resolved:
            raise ValueError("document graph nodes must be resolved")
        if len(self.aliases) != len(set(self.aliases)):
            raise ValueError("aliases cannot contain duplicates")
        if len(self.chunk_ids) != len(set(self.chunk_ids)):
            raise ValueError("chunk_ids cannot contain duplicates")
        if any(not value.strip() for value in self.aliases):
            raise ValueError("aliases cannot contain empty values")
        if any(not value.strip() for value in self.chunk_ids):
            raise ValueError("chunk_ids cannot contain empty values")


@dataclass(frozen=True)
class GraphDocumentLink:
    """Minimal document-level Wikilink from chunks export metadata."""

    target: str
    alias: str | None = None

    def __post_init__(self) -> None:
        _require_non_empty(self.target, "target")
        if self.alias is not None:
            _require_non_empty(self.alias, "alias")


@dataclass(frozen=True)
class GraphDocument:
    """Minimal document inventory entry used when a page has no chunks."""

    source_path: str
    title: str
    aliases: tuple[str, ...] = ()
    wikilinks: tuple[GraphDocumentLink, ...] = ()

    def __post_init__(self) -> None:
        _require_non_empty(self.source_path, "source_path")
        _require_non_empty(self.title, "title")
        if len(self.aliases) != len(set(self.aliases)):
            raise ValueError("aliases cannot contain duplicates")
        if any(not value.strip() for value in self.aliases):
            raise ValueError("aliases cannot contain empty values")


@dataclass(frozen=True)
class GraphEdge:
    """A neutral directed document link with optional chunk provenance."""

    source_node_id: str
    target_node_id: str
    relation: str
    raw_target: str
    source_chunk_id: str | None = None

    def __post_init__(self) -> None:
        _require_non_empty(self.source_node_id, "source_node_id")
        _require_non_empty(self.target_node_id, "target_node_id")
        _require_non_empty(self.raw_target, "raw_target")
        if self.relation != LINK_RELATION:
            raise ValueError(f"relation must be {LINK_RELATION!r}")
        if self.source_chunk_id is not None:
            _require_non_empty(self.source_chunk_id, "source_chunk_id")


@dataclass(frozen=True)
class UnresolvedLink:
    """A visible unresolved or ambiguous Wikilink diagnostic."""

    source_node_id: str
    raw_target: str
    normalized_target: str
    reason: str
    source_chunk_id: str | None = None
    candidate_node_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _require_non_empty(self.source_node_id, "source_node_id")
        _require_non_empty(self.raw_target, "raw_target")
        if self.reason not in UNRESOLVED_REASONS:
            raise ValueError(
                "reason must be one of: " + ", ".join(sorted(UNRESOLVED_REASONS))
            )
        if self.reason != "invalid_target" and not self.normalized_target:
            raise ValueError(
                "normalized_target cannot be empty unless reason is invalid_target"
            )
        if self.source_chunk_id is not None:
            _require_non_empty(self.source_chunk_id, "source_chunk_id")
        if len(self.candidate_node_ids) != len(set(self.candidate_node_ids)):
            raise ValueError("candidate_node_ids cannot contain duplicates")
        if self.reason == "ambiguous" and len(self.candidate_node_ids) < 2:
            raise ValueError("ambiguous links must include at least two candidates")
        if self.reason != "ambiguous" and self.candidate_node_ids:
            raise ValueError("only ambiguous links may include candidates")


@dataclass(frozen=True)
class KnowledgeGraph:
    """A deterministic, immutable graph snapshot."""

    nodes: tuple[GraphNode, ...] = ()
    edges: tuple[GraphEdge, ...] = ()
    unresolved_links: tuple[UnresolvedLink, ...] = ()

    def __post_init__(self) -> None:
        node_ids = [node.node_id for node in self.nodes]
        if len(node_ids) != len(set(node_ids)):
            raise ValueError("graph contains duplicate node IDs")
        node_id_set = set(node_ids)
        for edge in self.edges:
            if edge.source_node_id not in node_id_set:
                raise ValueError(
                    f"edge references unknown source node {edge.source_node_id!r}"
                )
            if edge.target_node_id not in node_id_set:
                raise ValueError(
                    f"edge references unknown target node {edge.target_node_id!r}"
                )
        for link in self.unresolved_links:
            if link.source_node_id not in node_id_set:
                raise ValueError(
                    f"unresolved link references unknown source node "
                    f"{link.source_node_id!r}"
                )
            unknown = set(link.candidate_node_ids) - node_id_set
            if unknown:
                raise ValueError(
                    f"unresolved link references unknown candidates: "
                    f"{', '.join(sorted(unknown))}"
                )


@dataclass(frozen=True)
class GraphTraversalResult:
    """One node reached by deterministic breadth-first traversal."""

    node_id: str
    depth: int
    reached_from_seed: str

    def __post_init__(self) -> None:
        _require_non_empty(self.node_id, "node_id")
        _require_non_empty(self.reached_from_seed, "reached_from_seed")
        if self.depth < 0:
            raise ValueError("depth cannot be negative")
