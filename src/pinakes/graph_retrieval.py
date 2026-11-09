"""Role-aware graph expansion as an optional retrieval candidate source."""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from pathlib import PurePosixPath

from pinakes.graph import GraphIndex
from pinakes.graph_models import GraphNode
from pinakes.models import Chunk
from pinakes.retrieval import Retriever
from pinakes.vector_store import SearchResult
from pinakes.wikilinks import normalize_source_path


DEFAULT_GRAPH_DISTANCE_DECAY = 0.5
DEFAULT_NAVIGATION_PENALTY = 0.25
NAVIGATION_MAX_NEIGHBORS = 4
GRAPH_CHUNK_POSITION_DECAY = 0.9


class GraphDocumentRole(str, Enum):
    """Small retrieval-only taxonomy; it does not change the persisted graph."""

    EVIDENCE = "evidence"
    NAVIGATION = "navigation"
    TEMPLATE = "template"


@dataclass(frozen=True)
class GraphCandidateDiagnostic:
    """Provenance for a seed or graph-expanded chunk from the latest search."""

    chunk_id: str
    source_path: str
    node_id: str | None
    introduced_by_graph: bool
    graph_depth: int
    originating_seed_node_id: str | None
    originating_seed_source_path: str | None
    document_role: str = GraphDocumentRole.EVIDENCE.value
    originating_seed_rank: int | None = None
    graph_discovery_rank: int | None = None
    navigation_origin: bool = False


@dataclass(frozen=True)
class GraphSearchSummary:
    """Optional aggregate diagnostics for the latest graph search."""

    template_candidates_filtered: int = 0
    graph_candidates_generated: int = 0
    graph_candidates_retained: int = 0
    navigation_origin_candidates: int = 0
    average_expansion_depth: float = 0.0


@dataclass(frozen=True)
class _GraphNodeCandidate:
    node_id: str
    depth: int
    originating_seed_node_id: str
    originating_seed_rank: int
    discovery_rank: int
    navigation_origin: bool
    score: float


class GraphAugmentedRetriever:
    """Fuse seed ranking and bounded graph expansion with rank-based scores.

    Seeds receive ``1 / (rrf_k + seed_rank)``. Graph candidates inherit only
    rank evidence from one seed; the score is capped at that seed's evidence
    with the default graph weight, weakened by discovery order and every hop
    after the first, and penalized when a navigation seed introduced it. Raw
    dense and BM25 scores are deliberately never mixed with graph scores.

    Templates are neither returned nor traversed. Navigation pages remain
    valid evidence, but a reached navigation page is a traversal endpoint. A
    navigation seed contributes at most ``NAVIGATION_MAX_NEIGHBORS`` direct
    neighbors and those candidates receive the navigation penalty.
    """

    def __init__(
        self,
        seed_retriever: Retriever,
        graph_index: GraphIndex,
        chunks: Sequence[Chunk],
        *,
        seed_k: int = 10,
        max_depth: int = 1,
        direction: str = "both",
        max_graph_nodes: int = 20,
        max_chunks_per_graph_node: int = 2,
        graph_weight: float = 0.5,
        distance_decay: float = DEFAULT_GRAPH_DISTANCE_DECAY,
        navigation_penalty: float = DEFAULT_NAVIGATION_PENALTY,
        rrf_k: int = 60,
    ) -> None:
        if seed_k <= 0:
            raise ValueError("seed_k must be greater than zero")
        if max_depth < 0:
            raise ValueError("max_depth must be at least zero")
        GraphIndex._validate_direction(direction)
        if max_graph_nodes <= 0:
            raise ValueError("max_graph_nodes must be greater than zero")
        if max_chunks_per_graph_node <= 0:
            raise ValueError("max_chunks_per_graph_node must be greater than zero")
        if not math.isfinite(graph_weight):
            raise ValueError("graph_weight must be finite")
        if graph_weight < 0:
            raise ValueError("graph_weight cannot be negative")
        self._validate_unit_interval(distance_decay, "distance_decay")
        self._validate_unit_interval(navigation_penalty, "navigation_penalty")
        if rrf_k <= 0:
            raise ValueError("rrf_k must be greater than zero")

        self._seed_retriever = seed_retriever
        self.graph_index = graph_index
        self._seed_k = seed_k
        self._max_depth = max_depth
        self._direction = direction
        self._max_graph_nodes = max_graph_nodes
        self._max_chunks_per_graph_node = max_chunks_per_graph_node
        self._graph_weight = graph_weight
        self._distance_decay = distance_decay
        self._navigation_penalty = navigation_penalty
        self._rrf_k = rrf_k
        self._chunks_by_id = {chunk.chunk_id: chunk for chunk in chunks}
        chunks_by_source: dict[str, list[Chunk]] = {}
        for chunk in chunks:
            chunks_by_source.setdefault(
                normalize_source_path(chunk.source_path), []
            ).append(chunk)
        self._chunks_by_source = {
            source: tuple(
                sorted(
                    values,
                    key=lambda chunk: (
                        chunk.start_line,
                        chunk.end_line,
                        chunk.chunk_id,
                    ),
                )
            )
            for source, values in chunks_by_source.items()
        }
        self._section_by_node_id = {
            node.node_id: _document_section(
                node,
                self._chunks_by_source.get(
                    normalize_source_path(node.source_path), ()
                ),
            )
            for node in graph_index.graph.nodes
        }
        self._role_by_node_id = {
            node.node_id: _document_role(
                node,
                self._chunks_by_source.get(
                    normalize_source_path(node.source_path), ()
                ),
            )
            for node in graph_index.graph.nodes
        }
        self.last_diagnostics: tuple[GraphCandidateDiagnostic, ...] = ()
        self.last_summary = GraphSearchSummary()

    def search(self, query: str, *, top_k: int = 5) -> list[SearchResult]:
        if not query.strip():
            raise ValueError("query cannot be empty")
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero")

        seeds = self._seed_retriever.search(
            query,
            top_k=max(self._seed_k, top_k),
        )
        return self.search_from_seeds(seeds, top_k=top_k)

    def search_from_seeds(
        self,
        seeds: Sequence[SearchResult],
        *,
        top_k: int = 5,
    ) -> list[SearchResult]:
        """Expand an existing fused seed ranking without retrieving it again.

        Adaptive retrieval already times dense, BM25, and fusion separately.
        Accepting those seeds avoids a second query embedding while retaining
        the existing bounded graph traversal and diagnostics.
        """

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero")

        chunks_by_id: dict[str, Chunk] = {}
        scores_by_id: dict[str, float] = {}
        diagnostics: dict[str, GraphCandidateDiagnostic] = {}
        seed_node_rank: dict[str, int] = {}
        seed_chunk_ids: set[str] = set()
        filtered_template_chunk_ids: set[str] = set()
        seen_seed_chunks: set[str] = set()
        for rank, result in enumerate(seeds, start=1):
            chunk_id = result.chunk.chunk_id
            if chunk_id in seen_seed_chunks:
                continue
            seen_seed_chunks.add(chunk_id)
            node = self.graph_index.nodes_by_source_path.get(
                normalize_source_path(result.chunk.source_path)
            )
            role = (
                self._role_by_node_id[node.node_id]
                if node is not None
                else _chunk_role(result.chunk)
            )
            if role is GraphDocumentRole.TEMPLATE:
                filtered_template_chunk_ids.add(chunk_id)
                continue

            seed_chunk_ids.add(chunk_id)
            chunks_by_id.setdefault(chunk_id, result.chunk)
            scores_by_id[chunk_id] = 1.0 / (self._rrf_k + rank)
            node_id = node.node_id if node is not None else None
            diagnostics[chunk_id] = GraphCandidateDiagnostic(
                chunk_id,
                result.chunk.source_path,
                node_id,
                False,
                0,
                node_id,
                node.source_path if node is not None else None,
                role.value,
                rank,
            )
            if node_id is not None and node_id not in seed_node_rank:
                seed_node_rank[node_id] = rank

        graph_generated_ids: set[str] = set()
        graph_scores_by_id: dict[str, float] = {}
        graph_chunks_by_id: dict[str, Chunk] = {}
        graph_diagnostics: dict[str, GraphCandidateDiagnostic] = {}
        if seed_node_rank and self._max_depth > 0 and self._graph_weight > 0:
            (
                candidates,
                generated_ids,
                traversal_template_ids,
            ) = self._expand(seed_node_rank)
            graph_generated_ids.update(generated_ids)
            filtered_template_chunk_ids.update(traversal_template_ids)
            retained_nodes = candidates[: self._max_graph_nodes]
            for candidate in retained_nodes:
                node = self.graph_index.nodes_by_id[candidate.node_id]
                role = self._role_by_node_id[candidate.node_id]
                for position, chunk in enumerate(
                    self._representative_chunks(node.source_path),
                    start=1,
                ):
                    chunk_id = chunk.chunk_id
                    if chunk_id in seed_chunk_ids:
                        continue
                    score = candidate.score * (
                        GRAPH_CHUNK_POSITION_DECAY ** (position - 1)
                    )
                    current = graph_scores_by_id.get(chunk_id)
                    if current is not None and current >= score:
                        continue
                    graph_scores_by_id[chunk_id] = score
                    graph_chunks_by_id[chunk_id] = chunk
                    graph_diagnostics[chunk_id] = GraphCandidateDiagnostic(
                        chunk_id,
                        chunk.source_path,
                        candidate.node_id,
                        True,
                        candidate.depth,
                        candidate.originating_seed_node_id,
                        self.graph_index.nodes_by_id[
                            candidate.originating_seed_node_id
                        ].source_path,
                        role.value,
                        candidate.originating_seed_rank,
                        candidate.discovery_rank,
                        candidate.navigation_origin,
                    )

        for chunk_id, score in graph_scores_by_id.items():
            chunks_by_id[chunk_id] = graph_chunks_by_id[chunk_id]
            scores_by_id[chunk_id] = score
            diagnostics[chunk_id] = graph_diagnostics[chunk_id]

        ranked_ids = sorted(
            scores_by_id,
            key=lambda chunk_id: (
                -scores_by_id[chunk_id],
                diagnostics[chunk_id].introduced_by_graph,
                normalize_source_path(chunks_by_id[chunk_id].source_path).casefold(),
                normalize_source_path(chunks_by_id[chunk_id].source_path),
                chunks_by_id[chunk_id].start_line,
                chunk_id,
            ),
        )
        self.last_diagnostics = tuple(
            diagnostics[chunk_id]
            for chunk_id in ranked_ids
            if chunk_id in diagnostics
        )
        retained_graph_diagnostics = tuple(graph_diagnostics.values())
        self.last_summary = GraphSearchSummary(
            template_candidates_filtered=len(filtered_template_chunk_ids),
            graph_candidates_generated=len(graph_generated_ids),
            graph_candidates_retained=len(retained_graph_diagnostics),
            navigation_origin_candidates=sum(
                diagnostic.navigation_origin
                for diagnostic in retained_graph_diagnostics
            ),
            average_expansion_depth=(
                sum(
                    diagnostic.graph_depth
                    for diagnostic in retained_graph_diagnostics
                )
                / len(retained_graph_diagnostics)
                if retained_graph_diagnostics
                else 0.0
            ),
        )
        return [
            SearchResult(chunks_by_id[chunk_id], scores_by_id[chunk_id])
            for chunk_id in ranked_ids[:top_k]
        ]

    def _expand(
        self,
        seed_node_rank: dict[str, int],
    ) -> tuple[
        list[_GraphNodeCandidate],
        set[str],
        set[str],
    ]:
        best_by_node: dict[str, _GraphNodeCandidate] = {}
        generated_chunk_ids: set[str] = set()
        filtered_template_chunk_ids: set[str] = set()
        seed_node_ids = set(seed_node_rank)
        ordered_seeds = sorted(
            seed_node_rank,
            key=lambda node_id: (seed_node_rank[node_id], self._node_sort_key(node_id)),
        )
        for seed_node_id in ordered_seeds:
            origin_rank = seed_node_rank[seed_node_id]
            queue: deque[tuple[str, int]] = deque([(seed_node_id, 0)])
            visited = {seed_node_id}
            discovery_rank = 0
            while queue:
                current_node_id, current_depth = queue.popleft()
                if current_depth >= self._max_depth:
                    continue
                current_role = self._role_by_node_id[current_node_id]
                if current_role is GraphDocumentRole.TEMPLATE:
                    continue

                navigation_source = current_role is GraphDocumentRole.NAVIGATION
                contributed = 0
                for neighbor_id in self._ordered_neighbors(current_node_id):
                    if neighbor_id in visited:
                        continue
                    visited.add(neighbor_id)
                    neighbor = self.graph_index.nodes_by_id[neighbor_id]
                    neighbor_role = self._role_by_node_id[neighbor_id]
                    if neighbor_role is GraphDocumentRole.TEMPLATE:
                        filtered_template_chunk_ids.update(
                            chunk.chunk_id
                            for chunk in self._available_chunks(neighbor.source_path)[
                                : self._max_chunks_per_graph_node
                            ]
                        )
                        continue
                    if neighbor_id in seed_node_ids:
                        continue
                    if (
                        navigation_source
                        and contributed >= NAVIGATION_MAX_NEIGHBORS
                    ):
                        break
                    contributed += 1
                    discovery_rank += 1
                    depth = current_depth + 1
                    candidate = _GraphNodeCandidate(
                        node_id=neighbor_id,
                        depth=depth,
                        originating_seed_node_id=seed_node_id,
                        originating_seed_rank=origin_rank,
                        discovery_rank=discovery_rank,
                        navigation_origin=navigation_source,
                        score=self._graph_score(
                            origin_rank,
                            discovery_rank,
                            depth,
                            navigation_origin=navigation_source,
                        ),
                    )
                    representative_chunks = self._representative_chunks(
                        neighbor.source_path
                    )
                    generated_chunk_ids.update(
                        chunk.chunk_id for chunk in representative_chunks
                    )
                    existing = best_by_node.get(neighbor_id)
                    if existing is None or self._candidate_sort_key(
                        candidate
                    ) < self._candidate_sort_key(existing):
                        best_by_node[neighbor_id] = candidate

                    # A navigation node contributes direct candidates only. It
                    # never acts as a bridge to a broad second neighborhood.
                    if (
                        depth < self._max_depth
                        and not navigation_source
                        and neighbor_role is GraphDocumentRole.EVIDENCE
                    ):
                        queue.append((neighbor_id, depth))

        return (
            sorted(best_by_node.values(), key=self._candidate_sort_key),
            generated_chunk_ids,
            filtered_template_chunk_ids,
        )

    def _graph_score(
        self,
        seed_rank: int,
        discovery_rank: int,
        depth: int,
        *,
        navigation_origin: bool,
    ) -> float:
        seed_evidence = 1.0 / (self._rrf_k + seed_rank)
        # Graph order needs a stronger decay than RRF's deliberately shallow
        # tail; otherwise dozens of siblings from one good seed crowd out the
        # remaining semantic/lexical seeds.
        order_factor = 1.0 / math.sqrt(discovery_rank)
        distance_factor = self._distance_decay ** (depth - 1)
        navigation_factor = (
            self._navigation_penalty if navigation_origin else 1.0
        )
        return (
            self._graph_weight
            * seed_evidence
            * (1.0 + order_factor)
            * distance_factor
            * navigation_factor
        )

    def _ordered_neighbors(self, node_id: str) -> tuple[str, ...]:
        if self._direction != "both":
            values = self.graph_index.neighbors(
                node_id,
                direction=self._direction,
            )
            return tuple(
                sorted(
                    values,
                    key=lambda neighbor_id: self._neighbor_sort_key(
                        node_id,
                        neighbor_id,
                    ),
                )
            )

        # Explicit links usually describe the seed document more directly than
        # backlinks, so consider outgoing links first while retaining both.
        outgoing = sorted(
            self.graph_index.neighbors(node_id, direction="outgoing"),
            key=lambda neighbor_id: self._neighbor_sort_key(
                node_id,
                neighbor_id,
            ),
        )
        outgoing_set = set(outgoing)
        incoming = sorted(
            (
                value
                for value in self.graph_index.neighbors(
                    node_id,
                    direction="incoming",
                )
                if value not in outgoing_set
            ),
            key=lambda neighbor_id: self._neighbor_sort_key(
                node_id,
                neighbor_id,
            ),
        )
        return tuple([*outgoing, *incoming])

    def _node_sort_key(self, node_id: str) -> tuple[str, str, str]:
        source_path = self.graph_index.nodes_by_id[node_id].source_path
        return (source_path.casefold(), source_path, node_id)

    def _neighbor_sort_key(
        self,
        source_node_id: str,
        neighbor_node_id: str,
    ) -> tuple[bool, str, str, str]:
        source_section = self._section_by_node_id[source_node_id]
        neighbor_section = self._section_by_node_id[neighbor_node_id]
        same_section = bool(source_section) and source_section == neighbor_section
        return (same_section, *self._node_sort_key(neighbor_node_id))

    def _candidate_sort_key(
        self,
        candidate: _GraphNodeCandidate,
    ) -> tuple[float, int, int, int, bool, tuple[str, str, str], str]:
        return (
            -candidate.score,
            candidate.originating_seed_rank,
            candidate.depth,
            candidate.discovery_rank,
            candidate.navigation_origin,
            self._node_sort_key(candidate.node_id),
            candidate.originating_seed_node_id,
        )

    def _available_chunks(self, source_path: str) -> tuple[Chunk, ...]:
        node = self.graph_index.nodes_by_source_path[
            normalize_source_path(source_path)
        ]
        ordered = tuple(
            self._chunks_by_id[chunk_id]
            for chunk_id in node.chunk_ids
            if chunk_id in self._chunks_by_id
        )
        if ordered:
            return ordered
        return self._chunks_by_source.get(
            normalize_source_path(source_path),
            (),
        )

    def _representative_chunks(self, source_path: str) -> tuple[Chunk, ...]:
        node = self.graph_index.nodes_by_source_path[
            normalize_source_path(source_path)
        ]
        if self._role_by_node_id[node.node_id] is GraphDocumentRole.TEMPLATE:
            return ()
        return tuple(
            chunk
            for chunk in self._available_chunks(source_path)
            if not chunk.is_template
        )[: self._max_chunks_per_graph_node]

    @staticmethod
    def _validate_unit_interval(value: float, field: str) -> None:
        if not math.isfinite(value):
            raise ValueError(f"{field} must be finite")
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"{field} must be between zero and one")


def _document_role(
    node: GraphNode,
    chunks: Sequence[Chunk],
) -> GraphDocumentRole:
    if any(chunk.is_template for chunk in chunks):
        return GraphDocumentRole.TEMPLATE

    normalized_types = {
        value.strip().casefold().replace("-", "_")
        for chunk in chunks
        for value in (chunk.doc_type, chunk.vault_section)
        if value.strip()
    }
    if normalized_types & {"template", "templates"}:
        return GraphDocumentRole.TEMPLATE
    if normalized_types & {"index", "navigation", "directory"}:
        return GraphDocumentRole.NAVIGATION

    stem = PurePosixPath(node.source_path).stem.casefold().replace("_", "-")
    if stem.startswith("tpl-"):
        return GraphDocumentRole.TEMPLATE
    if (
        stem in {
            "index",
            "contents",
            "directory",
            "navigation",
            "lab-map",
            "vault-map",
            "site-map",
        }
        or stem.endswith("-index")
    ):
        return GraphDocumentRole.NAVIGATION

    title = " ".join(node.title.casefold().split())
    if title.endswith(" index") or title in {
        "index",
        "contents",
        "directory",
        "navigation",
        "lab map",
        "vault map",
        "site map",
    }:
        return GraphDocumentRole.NAVIGATION
    return GraphDocumentRole.EVIDENCE


def _chunk_role(chunk: Chunk) -> GraphDocumentRole:
    if chunk.is_template:
        return GraphDocumentRole.TEMPLATE
    normalized_type = chunk.doc_type.strip().casefold().replace("-", "_")
    normalized_section = chunk.vault_section.strip().casefold().replace("-", "_")
    if normalized_type in {"template", "templates"} or normalized_section in {
        "template",
        "templates",
    }:
        return GraphDocumentRole.TEMPLATE
    if normalized_type in {"index", "navigation", "directory"} or (
        normalized_section in {"index", "navigation", "directory"}
    ):
        return GraphDocumentRole.NAVIGATION
    return GraphDocumentRole.EVIDENCE


def _document_section(node: GraphNode, chunks: Sequence[Chunk]) -> str:
    sections = {
        chunk.vault_section.strip().casefold()
        for chunk in chunks
        if chunk.vault_section.strip()
    }
    if len(sections) == 1:
        return next(iter(sections))
    parts = PurePosixPath(node.source_path).parts
    return parts[0].casefold() if len(parts) > 1 else ""
