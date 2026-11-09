"""Common retrieval interface and dense/hybrid adapters."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from pinakes.indexing import SemanticSearcher
from pinakes.models import Chunk
from pinakes.reranking import Reranker
from pinakes.vector_store import SearchResult


@runtime_checkable
class Retriever(Protocol):
    """Small common interface implemented by every Pinakes retriever."""

    def search(self, query: str, *, top_k: int = 5) -> list[SearchResult]:
        """Return best-first results with higher scores meaning better ranks."""
        ...


class DenseRetriever:
    """Adapt the existing semantic-search service to the Retriever protocol."""

    def __init__(self, searcher: SemanticSearcher) -> None:
        self._searcher = searcher

    def search(self, query: str, *, top_k: int = 5) -> list[SearchResult]:
        """Delegate one query to the configured semantic search service."""

        return self._searcher.search(query, top_k=top_k)

    def search_with_trace(
        self,
        query: str,
        *,
        top_k: int = 5,
        trace: object,
    ) -> list[SearchResult]:
        """Delegate to the searcher's optional per-stage instrumentation."""

        traced = getattr(self._searcher, "search_with_trace", None)
        if callable(traced):
            return list(traced(query, top_k=top_k, trace=trace))
        return self.search(query, top_k=top_k)


class RerankedRetriever:
    """Apply a reranker to a bounded candidate set from any retriever."""

    def __init__(
        self,
        candidate_retriever: Retriever,
        reranker: Reranker,
        *,
        candidate_k: int = 20,
    ) -> None:
        if candidate_k <= 0:
            raise ValueError("candidate_k must be greater than zero")
        self._candidate_retriever = candidate_retriever
        self._reranker = reranker
        self._candidate_k = candidate_k

    def search(self, query: str, *, top_k: int = 5) -> list[SearchResult]:
        """Retrieve once, rerank once, and return at most ``top_k`` results."""

        if not query.strip():
            raise ValueError("query cannot be empty")
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero")

        requested_candidates = max(self._candidate_k, top_k)
        candidates = self._candidate_retriever.search(
            query,
            top_k=requested_candidates,
        )
        return self._reranker.rerank(query, candidates, top_k=top_k)

    @property
    def graph_diagnostics(self) -> tuple[object, ...]:
        """Expose optional candidate-stage graph diagnostics to evaluation."""

        value = getattr(self._candidate_retriever, "graph_diagnostics", None)
        if value is None:
            value = getattr(self._candidate_retriever, "last_diagnostics", ())
        return tuple(value)

    @property
    def graph_summary(self) -> object | None:
        """Expose optional aggregate candidate-stage graph diagnostics."""

        return getattr(self._candidate_retriever, "last_summary", None)


class HybridRetriever:
    """Fuse dense and BM25 rankings with Reciprocal Rank Fusion.

    RRF scores are ranking scores, not probabilities. Raw dense and BM25 scores
    are never added because their scales are unrelated.
    """

    def __init__(
        self,
        dense_retriever: Retriever,
        sparse_retriever: Retriever,
        *,
        candidate_k: int = 20,
        rrf_k: int = 60,
        dense_weight: float = 1.0,
        bm25_weight: float = 1.0,
    ) -> None:
        if candidate_k <= 0:
            raise ValueError("candidate_k must be greater than zero")
        if rrf_k <= 0:
            raise ValueError("rrf_k must be greater than zero")
        if not math.isfinite(dense_weight):
            raise ValueError("dense_weight must be finite")
        if not math.isfinite(bm25_weight):
            raise ValueError("bm25_weight must be finite")
        if dense_weight < 0:
            raise ValueError("dense_weight cannot be negative")
        if bm25_weight < 0:
            raise ValueError("bm25_weight cannot be negative")
        if dense_weight == 0 and bm25_weight == 0:
            raise ValueError("dense_weight and bm25_weight cannot both be zero")

        self._dense_retriever = dense_retriever
        self._sparse_retriever = sparse_retriever
        self._candidate_k = candidate_k
        self._rrf_k = rrf_k
        self._dense_weight = dense_weight
        self._bm25_weight = bm25_weight

    def search(self, query: str, *, top_k: int = 5) -> list[SearchResult]:
        """Query both retrievers once and return a deduplicated fused ranking."""

        if not query.strip():
            raise ValueError("query cannot be empty")
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero")

        requested_candidates = max(self._candidate_k, top_k)
        dense_results = self._dense_retriever.search(query, top_k=requested_candidates)
        sparse_results = self._sparse_retriever.search(query, top_k=requested_candidates)

        chunks_by_id: dict[str, Chunk] = {}
        scores_by_id: dict[str, float] = {}
        self._add_ranking(dense_results, self._dense_weight, chunks_by_id, scores_by_id)
        self._add_ranking(sparse_results, self._bm25_weight, chunks_by_id, scores_by_id)

        ranked_ids = sorted(scores_by_id, key=lambda chunk_id: (-scores_by_id[chunk_id], chunk_id))
        return [
            SearchResult(chunk=chunks_by_id[chunk_id], score=scores_by_id[chunk_id])
            for chunk_id in ranked_ids[:top_k]
        ]

    def _add_ranking(
        self,
        results: Sequence[SearchResult],
        weight: float,
        chunks_by_id: dict[str, Chunk],
        scores_by_id: dict[str, float],
    ) -> None:
        seen_ids: set[str] = set()
        for rank, result in enumerate(results, start=1):
            chunk_id = result.chunk.chunk_id
            if chunk_id in seen_ids:
                continue
            seen_ids.add(chunk_id)
            chunks_by_id.setdefault(chunk_id, result.chunk)
            scores_by_id[chunk_id] = scores_by_id.get(chunk_id, 0.0) + (
                weight / (self._rrf_k + rank)
            )
