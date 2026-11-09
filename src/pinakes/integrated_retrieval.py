"""Bounded flat-plus-hierarchical candidate retrieval."""

from __future__ import annotations

import time
from dataclasses import dataclass
from enum import Enum
from typing import Sequence

from pinakes.retrieval import Retriever
from pinakes.vector_store import SearchResult


class CandidateProvenance(str, Enum):
    """The retrieval channel or channels that produced a canonical chunk."""

    FLAT_ONLY = "flat_only"
    HIERARCHICAL_ONLY = "hierarchical_only"
    BOTH = "both"


@dataclass(frozen=True)
class IntegratedRetrievalDiagnostics:
    """Observable bounds and timings for one integrated retrieval call."""

    flat_candidate_count: int
    hierarchical_candidate_count: int
    union_candidate_count: int
    flat_only_count: int
    hierarchical_only_count: int
    both_count: int
    flat_retrieval_seconds: float
    hierarchical_retrieval_seconds: float
    union_seconds: float


class IntegratedRetriever:
    """Preserve a flat ranking and admit a bounded hierarchical complement.

    The candidate union keeps every requested flat candidate in its original
    order, deduplicates on canonical ``chunk_id``, and appends at most
    ``hierarchical_candidate_k`` unique hierarchical candidates.  A separate
    CrossEncoder admission hook exposes only a much smaller hierarchy-only
    complement, so the union cannot silently replace the flat rerank pool.
    """

    trace_stage_name = "integrated_retrieval"

    def __init__(
        self,
        flat_retriever: Retriever,
        hierarchical_retriever: Retriever,
        *,
        hierarchical_candidate_k: int = 9,
        crossencoder_complement_k: int = 3,
    ) -> None:
        if hierarchical_candidate_k <= 0:
            raise ValueError("hierarchical_candidate_k must be positive")
        if crossencoder_complement_k < 0:
            raise ValueError("crossencoder_complement_k cannot be negative")
        if crossencoder_complement_k > hierarchical_candidate_k:
            raise ValueError(
                "crossencoder_complement_k cannot exceed hierarchical_candidate_k"
            )
        self._flat = flat_retriever
        self._hierarchical = hierarchical_retriever
        self.hierarchical_candidate_k = hierarchical_candidate_k
        self.crossencoder_complement_k = crossencoder_complement_k
        self.last_flat_results: tuple[SearchResult, ...] = ()
        self.last_hierarchical_results: tuple[SearchResult, ...] = ()
        self.last_union_results: tuple[SearchResult, ...] = ()
        self.last_provenance: dict[str, CandidateProvenance] = {}
        self.last_diagnostics = IntegratedRetrievalDiagnostics(
            0, 0, 0, 0, 0, 0, 0.0, 0.0, 0.0
        )

    def search(self, query: str, *, top_k: int = 5) -> list[SearchResult]:
        return self._search(query, plan=None, top_k=top_k)

    def search_with_plan(
        self,
        query: str,
        *,
        plan: object,
        top_k: int = 5,
    ) -> list[SearchResult]:
        return self._search(query, plan=plan, top_k=top_k)

    def _search(
        self,
        query: str,
        *,
        plan: object | None,
        top_k: int,
    ) -> list[SearchResult]:
        if not query.strip():
            raise ValueError("query cannot be empty")
        if top_k <= 0:
            raise ValueError("top_k must be positive")

        started = time.perf_counter()
        flat = self._flat.search(query, top_k=top_k)[:top_k]
        flat_seconds = time.perf_counter() - started

        started = time.perf_counter()
        planned_search = getattr(self._hierarchical, "search_with_plan", None)
        if plan is not None and callable(planned_search):
            hierarchical = planned_search(
                query,
                plan=plan,
                top_k=self.hierarchical_candidate_k,
            )
        else:
            hierarchical = self._hierarchical.search(
                query,
                top_k=self.hierarchical_candidate_k,
            )
        hierarchical = hierarchical[: self.hierarchical_candidate_k]
        hierarchical_seconds = time.perf_counter() - started

        started = time.perf_counter()
        flat_by_id = {item.chunk.chunk_id: item for item in flat}
        hierarchical_by_id = {
            item.chunk.chunk_id: item for item in hierarchical
        }
        provenance = {
            chunk_id: (
                CandidateProvenance.BOTH
                if chunk_id in hierarchical_by_id
                else CandidateProvenance.FLAT_ONLY
            )
            for chunk_id in flat_by_id
        }
        for chunk_id in hierarchical_by_id:
            provenance.setdefault(chunk_id, CandidateProvenance.HIERARCHICAL_ONLY)

        # Flat results are the stable primary ranking.  Only unique hierarchy
        # results are appended, and the total is bounded by top_k + the explicit
        # hierarchical allowance.
        union = list(flat)
        seen = set(flat_by_id)
        for item in hierarchical:
            if item.chunk.chunk_id in seen:
                continue
            union.append(item)
            seen.add(item.chunk.chunk_id)
        union = union[: top_k + self.hierarchical_candidate_k]
        union_seconds = time.perf_counter() - started

        retained_ids = {item.chunk.chunk_id for item in union}
        provenance = {
            chunk_id: value
            for chunk_id, value in provenance.items()
            if chunk_id in retained_ids
        }
        self.last_flat_results = tuple(flat)
        self.last_hierarchical_results = tuple(hierarchical)
        self.last_union_results = tuple(union)
        self.last_provenance = provenance
        counts = {
            value: sum(item is value for item in provenance.values())
            for value in CandidateProvenance
        }
        self.last_diagnostics = IntegratedRetrievalDiagnostics(
            flat_candidate_count=len(flat),
            hierarchical_candidate_count=len(hierarchical),
            union_candidate_count=len(union),
            flat_only_count=counts[CandidateProvenance.FLAT_ONLY],
            hierarchical_only_count=counts[CandidateProvenance.HIERARCHICAL_ONLY],
            both_count=counts[CandidateProvenance.BOTH],
            flat_retrieval_seconds=flat_seconds,
            hierarchical_retrieval_seconds=hierarchical_seconds,
            union_seconds=union_seconds,
        )
        return union

    def crossencoder_supplements(
        self,
        available: Sequence[SearchResult],
        *,
        limit: int | None = None,
    ) -> list[SearchResult]:
        """Return a bounded hierarchy-only complement from an allowed pool."""

        cap = self.crossencoder_complement_k if limit is None else min(
            limit, self.crossencoder_complement_k
        )
        if cap <= 0:
            return []
        available_by_id = {item.chunk.chunk_id: item for item in available}
        admitted: list[SearchResult] = []
        for item in self.last_hierarchical_results:
            chunk_id = item.chunk.chunk_id
            if (
                self.last_provenance.get(chunk_id)
                is not CandidateProvenance.HIERARCHICAL_ONLY
            ):
                continue
            candidate = available_by_id.get(chunk_id)
            if candidate is not None:
                admitted.append(candidate)
            if len(admitted) >= cap:
                break
        return admitted


__all__ = [
    "CandidateProvenance",
    "IntegratedRetrievalDiagnostics",
    "IntegratedRetriever",
]
