"""Deterministic document graph construction, traversal, and JSON persistence."""

from __future__ import annotations

import json
from collections import deque
from collections.abc import Sequence
from dataclasses import asdict
from json import JSONDecodeError
from pathlib import Path, PurePosixPath

from pinakes.graph_models import (
    GRAPH_SCHEMA_VERSION,
    LINK_RELATION,
    GraphDocument,
    GraphDocumentLink,
    GraphEdge,
    GraphNode,
    GraphTraversalResult,
    KnowledgeGraph,
    UnresolvedLink,
)
from pinakes.index_state import atomic_write_json
from pinakes.models import Chunk
from pinakes.wikilinks import (
    WikilinkResolver,
    document_node_id,
    normalize_source_path,
)


class GraphLoadError(ValueError):
    """Raised when persisted graph JSON is malformed or incompatible."""


class KnowledgeGraphBuilder:
    """Build a neutral ``links_to`` graph from existing Pinakes chunks."""

    def build(
        self,
        chunks: Sequence[Chunk],
        *,
        documents: Sequence[GraphDocument] = (),
    ) -> KnowledgeGraph:
        grouped: dict[str, list[Chunk]] = {}
        for chunk in chunks:
            source_path = normalize_source_path(chunk.source_path)
            grouped.setdefault(source_path, []).append(chunk)

        inventory: dict[str, GraphDocument] = {}
        for document in documents:
            source_path = normalize_source_path(document.source_path)
            normalized = GraphDocument(
                source_path,
                document.title,
                document.aliases,
                document.wikilinks,
            )
            existing = inventory.get(source_path)
            if existing is not None and existing != normalized:
                raise ValueError(
                    f"inconsistent duplicate document inventory for {source_path!r}"
                )
            inventory[source_path] = normalized
        for source_path, document_chunks in grouped.items():
            title = document_chunks[0].title.strip() or PurePosixPath(source_path).stem
            derived = GraphDocument(source_path, title)
            existing = inventory.get(source_path)
            if existing is not None and existing.title != derived.title:
                raise ValueError(
                    f"document inventory disagrees with chunks for {source_path!r}"
                )
            inventory.setdefault(source_path, derived)

        nodes: list[GraphNode] = []
        ordered_chunks: dict[str, list[Chunk]] = {}
        for source_path in sorted(inventory, key=lambda value: (value.casefold(), value)):
            document_chunks = sorted(
                grouped.get(source_path, []),
                key=lambda chunk: (
                    chunk.start_line,
                    chunk.end_line,
                    chunk.chunk_id,
                ),
            )
            if document_chunks:
                self._validate_document_chunks(source_path, document_chunks)
            ordered_chunks[source_path] = document_chunks
            title = inventory[source_path].title
            aliases = tuple(
                sorted(
                    {
                        value
                        for value in (
                            *inventory[source_path].aliases,
                            PurePosixPath(source_path).stem,
                        )
                        if value and value != title
                    },
                    key=lambda value: (value.casefold(), value),
                )
            )
            nodes.append(
                GraphNode(
                    node_id=document_node_id(source_path),
                    source_path=source_path,
                    title=title,
                    aliases=aliases,
                    chunk_ids=tuple(chunk.chunk_id for chunk in document_chunks),
                )
            )

        resolver = WikilinkResolver(nodes)
        node_by_path = {node.source_path: node for node in nodes}
        edges_by_pair: dict[tuple[str, str], GraphEdge] = {}
        unresolved_by_key: dict[
            tuple[str, str, str, str, str | None], UnresolvedLink
        ] = {}
        for source_path in sorted(ordered_chunks, key=lambda value: (value.casefold(), value)):
            source_node = node_by_path[source_path]
            for chunk in ordered_chunks[source_path]:
                seen_in_chunk: set[tuple[str, str | None]] = set()
                for link in chunk.wikilinks:
                    link_key = (link.target, link.alias)
                    if link_key in seen_in_chunk:
                        continue
                    seen_in_chunk.add(link_key)
                    resolution = resolver.resolve(
                        source_path,
                        link.target,
                        alias=link.alias,
                    )
                    raw_target = link.target.strip()
                    if resolution.node_id is not None:
                        edge_key = (source_node.node_id, resolution.node_id)
                        edges_by_pair.setdefault(
                            edge_key,
                            GraphEdge(
                                source_node_id=source_node.node_id,
                                target_node_id=resolution.node_id,
                                relation=LINK_RELATION,
                                raw_target=raw_target,
                                source_chunk_id=chunk.chunk_id,
                            ),
                        )
                    else:
                        assert resolution.reason is not None
                        diagnostic = UnresolvedLink(
                            source_node_id=source_node.node_id,
                            raw_target=raw_target or link.target,
                            normalized_target=resolution.parsed_link.normalized_target,
                            reason=resolution.reason,
                            source_chunk_id=chunk.chunk_id,
                            candidate_node_ids=resolution.candidate_node_ids,
                        )
                        key = (
                            diagnostic.source_node_id,
                            diagnostic.raw_target,
                            diagnostic.normalized_target,
                            diagnostic.reason,
                            diagnostic.source_chunk_id,
                        )
                        unresolved_by_key.setdefault(key, diagnostic)

        for source_path in sorted(inventory, key=lambda value: (value.casefold(), value)):
            source_node = node_by_path[source_path]
            for link in inventory[source_path].wikilinks:
                resolution = resolver.resolve(
                    source_path,
                    link.target,
                    alias=link.alias,
                )
                raw_target = link.target.strip()
                if resolution.node_id is not None:
                    edge_key = (source_node.node_id, resolution.node_id)
                    edges_by_pair.setdefault(
                        edge_key,
                        GraphEdge(
                            source_node.node_id,
                            resolution.node_id,
                            LINK_RELATION,
                            raw_target,
                            None,
                        ),
                    )
                    continue
                assert resolution.reason is not None
                if any(
                    existing.source_node_id == source_node.node_id
                    and existing.raw_target == raw_target
                    and existing.reason == resolution.reason
                    for existing in unresolved_by_key.values()
                ):
                    continue
                diagnostic = UnresolvedLink(
                    source_node.node_id,
                    raw_target,
                    resolution.parsed_link.normalized_target,
                    resolution.reason,
                    None,
                    resolution.candidate_node_ids,
                )
                key = (
                    diagnostic.source_node_id,
                    diagnostic.raw_target,
                    diagnostic.normalized_target,
                    diagnostic.reason,
                    None,
                )
                unresolved_by_key.setdefault(key, diagnostic)

        return KnowledgeGraph(
            nodes=tuple(nodes),
            edges=tuple(
                sorted(
                    edges_by_pair.values(),
                    key=lambda edge: (
                        edge.source_node_id,
                        edge.target_node_id,
                        edge.raw_target.casefold(),
                        edge.raw_target,
                        edge.source_chunk_id or "",
                    ),
                )
            ),
            unresolved_links=tuple(
                sorted(
                    unresolved_by_key.values(),
                    key=lambda link: (
                        link.source_node_id,
                        link.reason,
                        link.normalized_target.casefold(),
                        link.normalized_target,
                        link.raw_target,
                        link.source_chunk_id or "",
                    ),
                )
            ),
        )

    @staticmethod
    def _validate_document_chunks(
        source_path: str,
        chunks: Sequence[Chunk],
    ) -> None:
        if len({chunk.chunk_id for chunk in chunks}) != len(chunks):
            raise ValueError(f"duplicate chunk ID within document {source_path!r}")
        fields = {
            (
                chunk.doc_id,
                chunk.title,
                chunk.vault_section,
                chunk.doc_type,
                chunk.is_template,
            )
            for chunk in chunks
        }
        if len(fields) != 1:
            raise ValueError(
                f"inconsistent duplicate document metadata for {source_path!r}"
            )


class GraphIndex:
    """Small immutable adjacency-map query API over a graph snapshot."""

    VALID_DIRECTIONS = frozenset({"outgoing", "incoming", "both"})

    def __init__(self, graph: KnowledgeGraph) -> None:
        self.graph = graph
        self.nodes_by_id = {node.node_id: node for node in graph.nodes}
        self.nodes_by_source_path = {
            normalize_source_path(node.source_path): node for node in graph.nodes
        }
        outgoing: dict[str, set[str]] = {node.node_id: set() for node in graph.nodes}
        incoming: dict[str, set[str]] = {node.node_id: set() for node in graph.nodes}
        for edge in graph.edges:
            outgoing[edge.source_node_id].add(edge.target_node_id)
            incoming[edge.target_node_id].add(edge.source_node_id)
        self._outgoing = {
            node_id: tuple(sorted(targets)) for node_id, targets in outgoing.items()
        }
        self._incoming = {
            node_id: tuple(sorted(sources)) for node_id, sources in incoming.items()
        }

    def neighbors(
        self,
        node_id: str,
        *,
        direction: str = "both",
    ) -> tuple[str, ...]:
        self._validate_direction(direction)
        if node_id not in self.nodes_by_id:
            raise KeyError(f"unknown graph node: {node_id}")
        if direction == "outgoing":
            return self._outgoing[node_id]
        if direction == "incoming":
            return self._incoming[node_id]
        return tuple(sorted(set(self._outgoing[node_id]) | set(self._incoming[node_id])))

    def traverse(
        self,
        seed_node_ids: Sequence[str],
        *,
        max_depth: int = 1,
        direction: str = "both",
        max_nodes: int = 50,
    ) -> tuple[GraphTraversalResult, ...]:
        self._validate_direction(direction)
        if max_depth < 0:
            raise ValueError("max_depth must be at least zero")
        if max_nodes <= 0:
            raise ValueError("max_nodes must be greater than zero")
        if not seed_node_ids:
            return ()
        unknown = [seed for seed in seed_node_ids if seed not in self.nodes_by_id]
        if unknown:
            raise KeyError(f"unknown graph node: {unknown[0]}")

        ordered_seeds = tuple(dict.fromkeys(seed_node_ids))
        queue: deque[GraphTraversalResult] = deque()
        visited: set[str] = set()
        results: list[GraphTraversalResult] = []
        for seed in ordered_seeds:
            if len(results) >= max_nodes:
                break
            visited.add(seed)
            result = GraphTraversalResult(seed, 0, seed)
            queue.append(result)
            results.append(result)

        while queue and len(results) < max_nodes:
            current = queue.popleft()
            if current.depth >= max_depth:
                continue
            for neighbor in self.neighbors(current.node_id, direction=direction):
                if neighbor in visited:
                    continue
                visited.add(neighbor)
                result = GraphTraversalResult(
                    neighbor,
                    current.depth + 1,
                    current.reached_from_seed,
                )
                results.append(result)
                queue.append(result)
                if len(results) >= max_nodes:
                    break
        return tuple(results)

    def lookup(self, value: str) -> GraphNode:
        """Find a node by normalized source path or unique title."""

        try:
            normalized = normalize_source_path(value)
        except ValueError:
            normalized = value.strip().replace("\\", "/")
        path_match = self.nodes_by_source_path.get(normalized)
        if path_match is not None:
            return path_match
        exact = [
            node
            for node in self.graph.nodes
            if node.title == value or value in node.aliases
        ]
        if len(exact) == 1:
            return exact[0]
        folded = [
            node
            for node in self.graph.nodes
            if node.title.casefold() == value.casefold()
            or any(alias.casefold() == value.casefold() for alias in node.aliases)
        ]
        if len(folded) == 1:
            return folded[0]
        matches = exact or folded
        if matches:
            paths = ", ".join(sorted(node.source_path for node in matches))
            raise ValueError(f"ambiguous graph node lookup {value!r}: {paths}")
        raise KeyError(f"graph node not found: {value}")

    @classmethod
    def _validate_direction(cls, direction: str) -> None:
        if direction not in cls.VALID_DIRECTIONS:
            raise ValueError(
                "direction must be one of: " + ", ".join(sorted(cls.VALID_DIRECTIONS))
            )


def save_graph(graph: KnowledgeGraph, path: Path | str) -> None:
    """Write a deterministic, portable UTF-8 graph snapshot."""

    payload = {
        "schema_version": GRAPH_SCHEMA_VERSION,
        "nodes": [asdict(node) for node in graph.nodes],
        "edges": [asdict(edge) for edge in graph.edges],
        "unresolved_links": [asdict(link) for link in graph.unresolved_links],
    }
    atomic_write_json(path, payload)


def load_graph(path: Path | str) -> KnowledgeGraph:
    """Load and strictly validate a graph JSON snapshot."""

    input_path = Path(path).expanduser()
    try:
        payload = json.loads(input_path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Graph JSON file does not exist: {input_path}") from exc
    except JSONDecodeError as exc:
        raise GraphLoadError(f"Could not parse graph JSON: {exc.msg}") from exc
    if not isinstance(payload, dict):
        raise GraphLoadError("Graph JSON must contain a top-level object")
    if payload.get("schema_version") != GRAPH_SCHEMA_VERSION:
        raise GraphLoadError(
            f"Unsupported graph schema version: {payload.get('schema_version')!r}"
        )
    try:
        raw_nodes = _required_list(payload, "nodes")
        raw_edges = _required_list(payload, "edges")
        raw_links = _required_list(payload, "unresolved_links")
        nodes = tuple(_node_from_json(item, index) for index, item in enumerate(raw_nodes))
        edges = tuple(_edge_from_json(item, index) for index, item in enumerate(raw_edges))
        links = tuple(_link_from_json(item, index) for index, item in enumerate(raw_links))
        return KnowledgeGraph(nodes, edges, links)
    except (KeyError, TypeError, ValueError) as exc:
        if isinstance(exc, GraphLoadError):
            raise
        raise GraphLoadError(f"Invalid graph JSON: {exc}") from exc


def load_document_inventory(path: Path | str) -> tuple[GraphDocument, ...]:
    """Load the document metadata portion of a Pinakes chunks export."""

    input_path = Path(path).expanduser()
    try:
        payload = json.loads(input_path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Chunk JSON file does not exist: {input_path}") from exc
    except JSONDecodeError as exc:
        raise GraphLoadError(f"Could not parse chunk JSON: {exc.msg}") from exc
    if not isinstance(payload, dict):
        raise GraphLoadError("Chunk JSON must contain a top-level object")
    raw_documents = payload.get("documents")
    if raw_documents is None:
        return ()
    if not isinstance(raw_documents, list):
        raise GraphLoadError("Chunk JSON field 'documents' must be a list")
    documents: list[GraphDocument] = []
    for index, value in enumerate(raw_documents):
        item = _object(value, "document", index)
        documents.append(
            GraphDocument(
                source_path=normalize_source_path(_string(item, "source_path")),
                title=_string(item, "title"),
                wikilinks=_document_links(item, index),
            )
        )
    return tuple(documents)


def _required_list(payload: dict[object, object], key: str) -> list[object]:
    value = payload.get(key)
    if not isinstance(value, list):
        raise GraphLoadError(f"Graph JSON field {key!r} must be a list")
    return value


def _object(value: object, kind: str, index: int) -> dict[object, object]:
    if not isinstance(value, dict):
        raise GraphLoadError(f"{kind} at index {index} must be an object")
    return value


def _tuple_of_strings(value: object, field: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise GraphLoadError(f"field {field!r} must be a list of strings")
    return tuple(value)


def _node_from_json(value: object, index: int) -> GraphNode:
    item = _object(value, "node", index)
    return GraphNode(
        node_id=_string(item, "node_id"),
        source_path=normalize_source_path(_string(item, "source_path")),
        title=_string(item, "title"),
        aliases=_tuple_of_strings(item.get("aliases"), "aliases"),
        resolved=_boolean(item, "resolved"),
        chunk_ids=_tuple_of_strings(item.get("chunk_ids"), "chunk_ids"),
    )


def _edge_from_json(value: object, index: int) -> GraphEdge:
    item = _object(value, "edge", index)
    source_chunk_id = item.get("source_chunk_id")
    if source_chunk_id is not None and not isinstance(source_chunk_id, str):
        raise GraphLoadError("field 'source_chunk_id' must be a string or null")
    return GraphEdge(
        source_node_id=_string(item, "source_node_id"),
        target_node_id=_string(item, "target_node_id"),
        relation=_string(item, "relation"),
        raw_target=_string(item, "raw_target"),
        source_chunk_id=source_chunk_id,
    )


def _link_from_json(value: object, index: int) -> UnresolvedLink:
    item = _object(value, "unresolved link", index)
    source_chunk_id = item.get("source_chunk_id")
    if source_chunk_id is not None and not isinstance(source_chunk_id, str):
        raise GraphLoadError("field 'source_chunk_id' must be a string or null")
    return UnresolvedLink(
        source_node_id=_string(item, "source_node_id"),
        raw_target=_string(item, "raw_target"),
        normalized_target=_string(item, "normalized_target", allow_empty=True),
        reason=_string(item, "reason"),
        source_chunk_id=source_chunk_id,
        candidate_node_ids=_tuple_of_strings(
            item.get("candidate_node_ids"), "candidate_node_ids"
        ),
    )


def _string(
    value: dict[object, object],
    key: str,
    *,
    allow_empty: bool = False,
) -> str:
    item = value.get(key)
    if not isinstance(item, str):
        raise GraphLoadError(f"field {key!r} must be a string")
    if not allow_empty and not item.strip():
        raise GraphLoadError(f"field {key!r} cannot be empty")
    return item


def _boolean(value: dict[object, object], key: str) -> bool:
    item = value.get(key)
    if not isinstance(item, bool):
        raise GraphLoadError(f"field {key!r} must be a boolean")
    return item


def _document_links(
    value: dict[object, object],
    document_index: int,
) -> tuple[GraphDocumentLink, ...]:
    raw_links = value.get("wikilinks", [])
    if not isinstance(raw_links, list):
        raise GraphLoadError(
            f"document at index {document_index} field 'wikilinks' must be a list"
        )
    links: list[GraphDocumentLink] = []
    for link_index, raw_link in enumerate(raw_links):
        if not isinstance(raw_link, dict) or not isinstance(
            raw_link.get("target"), str
        ):
            raise GraphLoadError(
                f"document at index {document_index} Wikilink at index "
                f"{link_index} must include a string target"
            )
        alias = raw_link.get("alias")
        if alias is not None and not isinstance(alias, str):
            raise GraphLoadError(
                f"document at index {document_index} Wikilink alias must be "
                "a string or null"
            )
        links.append(GraphDocumentLink(raw_link["target"], alias))
    return tuple(links)
