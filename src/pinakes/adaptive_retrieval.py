"""Adaptive hybrid retrieval, route escalation, and evidence coverage checks."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from enum import Enum
from pathlib import PurePosixPath
from typing import Mapping, Sequence

from pinakes.bm25 import BM25Retriever
from pinakes.graph_retrieval import GraphAugmentedRetriever
from pinakes.latency import LatencyTrace
from pinakes.models import Chunk
from pinakes.query_planning import (
    AnswerIntent,
    DocumentClass,
    InformationNeed,
    NeedKind,
    QueryPlan,
    QueryPlanner,
    QueryRoute,
    infer_document_class,
    query_terms,
)
from pinakes.reranking import Reranker
from pinakes.retrieval import DenseRetriever, Retriever
from pinakes.role_scope import RoleScopeAwareRetriever
from pinakes.search_text import build_search_text
from pinakes.vector_store import SearchResult


class EvidenceSupportStatus(str, Enum):
    SUPPORTED = "supported"
    UNSUPPORTED = "unsupported"
    AMBIGUOUS = "ambiguous"


@dataclass(frozen=True)
class NeedCoverage:
    need: InformationNeed
    status: EvidenceSupportStatus
    chunk_ids: tuple[str, ...]
    score: float


@dataclass(frozen=True)
class AdaptiveRetrievalResult:
    results: tuple[SearchResult, ...]
    plan: QueryPlan
    route: QueryRoute
    coverage: tuple[NeedCoverage, ...]
    candidate_count_before_reranking: int
    candidate_count_after_reranking: int
    complementary_passes: int
    escalations: tuple[str, ...]

    @property
    def supported_fraction(self) -> float:
        if not self.coverage:
            return 0.0
        return sum(
            item.status is EvidenceSupportStatus.SUPPORTED for item in self.coverage
        ) / len(self.coverage)


@dataclass(frozen=True)
class EvidenceSelectionDecision:
    chunk_id: str
    source_path: str
    selected: bool
    reason: str
    need_scores: tuple[tuple[str, float], ...]
    admission_phase: str | None = None
    admitted_for_needs: tuple[str, ...] = ()


@dataclass(frozen=True)
class RouteBudget:
    candidate_k: int
    rerank_k: int
    evidence_k: int


DEFAULT_ROUTE_BUDGETS: Mapping[QueryRoute, RouteBudget] = {
    QueryRoute.FAST: RouteBudget(candidate_k=40, rerank_k=20, evidence_k=5),
    QueryRoute.STANDARD: RouteBudget(candidate_k=40, rerank_k=20, evidence_k=6),
    QueryRoute.SYNTHESIS: RouteBudget(candidate_k=40, rerank_k=20, evidence_k=8),
}


class _StaticRetriever:
    def __init__(self, results: Sequence[SearchResult]) -> None:
        self.results = list(results)

    def search(self, query: str, *, top_k: int = 5) -> list[SearchResult]:
        return self.results[:top_k]


class AdaptiveRetriever:
    """Use the cheapest route whose deterministic evidence plan is covered."""

    def __init__(
        self,
        dense_retriever: DenseRetriever,
        sparse_retriever: BM25Retriever,
        reranker: Reranker,
        chunks: Sequence[Chunk],
        *,
        graph_retriever: GraphAugmentedRetriever | None = None,
        route_budgets: Mapping[QueryRoute, RouteBudget] | None = None,
        max_complementary_passes: int = 2,
        rrf_k: int = 60,
        candidate_retriever: Retriever | None = None,
        need_aware_admission: bool = False,
    ) -> None:
        if max_complementary_passes < 0 or max_complementary_passes > 2:
            raise ValueError("max_complementary_passes must be between zero and two")
        if rrf_k <= 0:
            raise ValueError("rrf_k must be greater than zero")
        self._dense = dense_retriever
        self._sparse = sparse_retriever
        self._reranker = reranker
        self._chunks = tuple(chunks)
        self._graph = graph_retriever
        self._budgets = dict(route_budgets or DEFAULT_ROUTE_BUDGETS)
        self._max_complementary_passes = max_complementary_passes
        self._rrf_k = rrf_k
        self._candidate_retriever = candidate_retriever
        self._need_aware_admission = need_aware_admission
        self._planner = QueryPlanner()
        self._chunks_by_source: dict[str, tuple[Chunk, ...]] = {}
        mutable_sources: dict[str, list[Chunk]] = {}
        for chunk in self._chunks:
            mutable_sources.setdefault(_normalize_path(chunk.source_path), []).append(chunk)
        self._chunks_by_source = {
            source: tuple(
                sorted(values, key=lambda chunk: (chunk.start_line, chunk.chunk_id))
            )
            for source, values in mutable_sources.items()
        }
        self._known_projects = _known_projects(self._chunks)
        self.last_diagnostics: tuple[object, ...] = ()
        self.graph_diagnostics: tuple[object, ...] = ()
        self.graph_summary: object | None = None
        self.last_result: AdaptiveRetrievalResult | None = None
        self.last_candidate_results: tuple[SearchResult, ...] = ()
        self.last_reranked_results: tuple[SearchResult, ...] = ()
        self.last_evidence_candidates: tuple[SearchResult, ...] = ()
        self.last_selected_results: tuple[SearchResult, ...] = ()
        self.last_selection_decisions: tuple[EvidenceSelectionDecision, ...] = ()
        self.last_dense_results: tuple[SearchResult, ...] = ()
        self.last_sparse_results: tuple[SearchResult, ...] = ()
        self.last_fused_results: tuple[SearchResult, ...] = ()
        self.last_graph_results: tuple[SearchResult, ...] = ()
        self.last_scope_results: tuple[SearchResult, ...] = ()
        self.last_crossencoder_inputs: tuple[SearchResult, ...] = ()

    def search(self, query: str, *, top_k: int = 5) -> list[SearchResult]:
        """Return a full diagnostic ranking for evaluation/backward compatibility."""

        if not query.strip():
            raise ValueError("query cannot be empty")
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero")
        trace = LatencyTrace()
        plan = self._planner.plan(query)
        target_projects = _target_projects(query, self._known_projects)
        candidates, _, _ = self._route_search(
            query,
            plan,
            plan.initial_route,
            target_projects,
            trace,
        )
        return candidates[:top_k]

    def search_with_plan(
        self,
        query: str,
        *,
        plan: QueryPlan,
        trace: LatencyTrace,
        top_k: int = 5,
    ) -> AdaptiveRetrievalResult:
        if not query.strip():
            raise ValueError("query cannot be empty")
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero")

        route = plan.initial_route
        self.last_candidate_results = ()
        self.last_reranked_results = ()
        self.last_evidence_candidates = ()
        self.last_selected_results = ()
        self.last_selection_decisions = ()
        self.last_dense_results = ()
        self.last_sparse_results = ()
        self.last_fused_results = ()
        self.last_graph_results = ()
        self.last_scope_results = ()
        self.last_crossencoder_inputs = ()
        trace.initial_route = route.value
        trace.route = route.value
        trace.intent = plan.intent.value
        target_projects = _target_projects(query, self._known_projects)
        all_candidates: list[SearchResult] = []
        before_reranking = 0
        after_reranking = 0
        escalations: list[str] = []

        candidates, before, after = self._route_search(
            query,
            plan,
            route,
            target_projects,
            trace,
        )
        before_reranking += before
        after_reranking += after
        all_candidates = _merge_candidates(all_candidates, candidates)
        with trace.measure("evidence_selection"):
            completed = self._complete_document_sections(all_candidates, plan, route)
            selected, coverage = self._select_evidence(
                completed,
                plan,
                route,
                target_projects,
            )

        if (
            route is QueryRoute.FAST
            and not _coverage_sufficient(coverage)
            and plan.intent is not AnswerIntent.PROCUREMENT
        ):
            escalations.append("fast_to_standard:evidence_not_sufficient")
            route = QueryRoute.STANDARD
            trace.route = route.value
            candidates, before, after = self._route_search(
                plan.expanded_query,
                plan,
                route,
                target_projects,
                trace,
            )
            before_reranking += before
            after_reranking += after
            all_candidates = _merge_candidates(all_candidates, candidates)
            with trace.measure("evidence_selection"):
                completed = self._complete_document_sections(all_candidates, plan, route)
                selected, coverage = self._select_evidence(
                    completed,
                    plan,
                    route,
                    target_projects,
                )

        uncovered = _uncovered_needs(coverage)
        if route is QueryRoute.STANDARD and len(uncovered) >= 2:
            escalations.append("standard_to_synthesis:multiple_uncovered_needs")
            route = QueryRoute.SYNTHESIS
            trace.route = route.value

        complementary_passes = 0
        if route is not QueryRoute.FAST and uncovered:
            with trace.measure("complementary_retrieval"):
                for need in uncovered[: self._max_complementary_passes]:
                    candidates, before, after = self._route_search(
                        need.query,
                        plan,
                        route,
                        target_projects,
                        trace,
                        targeted=True,
                    )
                    complementary_passes += 1
                    before_reranking += before
                    after_reranking += after
                    all_candidates = _merge_candidates(all_candidates, candidates)
                    with trace.measure("evidence_selection"):
                        completed = self._complete_document_sections(
                            all_candidates, plan, route
                        )
                        selected, coverage = self._select_evidence(
                            completed,
                            plan,
                            route,
                            target_projects,
                        )
                    if _coverage_sufficient(coverage):
                        break

        trace.candidate_count_before_reranking = before_reranking
        trace.candidate_count_after_reranking = after_reranking
        trace.complementary_retrieval_passes = complementary_passes
        trace.route_escalations.extend(escalations)
        trace.information_need_status = {
            item.need.key: item.status.value for item in coverage
        }
        trace.information_need_coverage = (
            sum(item.status is EvidenceSupportStatus.SUPPORTED for item in coverage)
            / len(coverage)
            if coverage
            else 0.0
        )
        result = AdaptiveRetrievalResult(
            results=tuple(selected),
            plan=plan,
            route=route,
            coverage=tuple(coverage),
            candidate_count_before_reranking=before_reranking,
            candidate_count_after_reranking=after_reranking,
            complementary_passes=complementary_passes,
            escalations=tuple(escalations),
        )
        self.last_result = result
        return result

    def coverage_for_results(
        self,
        plan: QueryPlan,
        results: Sequence[SearchResult],
    ) -> tuple[NeedCoverage, ...]:
        """Recheck need support after final context budgeting/compression."""

        return tuple(_coverage_for_selected(plan.needs, results))

    def _route_search(
        self,
        query: str,
        plan: QueryPlan,
        route: QueryRoute,
        target_projects: tuple[str, ...],
        trace: LatencyTrace,
        *,
        targeted: bool = False,
    ) -> tuple[list[SearchResult], int, int]:
        budget = self._budgets[route]
        candidate_k = max(4, budget.candidate_k // 2) if targeted else budget.candidate_k
        if self._candidate_retriever is not None:
            candidate_stage = str(
                getattr(
                    self._candidate_retriever,
                    "trace_stage_name",
                    "hierarchical_retrieval",
                )
            )
            with trace.measure(candidate_stage):
                planned_search = getattr(
                    self._candidate_retriever, "search_with_plan", None
                )
                candidates = (
                    planned_search(query, plan=plan, top_k=candidate_k)
                    if callable(planned_search)
                    else self._candidate_retriever.search(query, top_k=candidate_k)
                )
            self.last_dense_results = ()
            self.last_sparse_results = ()
            self.last_fused_results = tuple(candidates)
        else:
            dense = self._dense_search(query, candidate_k, trace)
            self.last_dense_results = tuple(dense)
            with trace.measure("bm25_retrieval"):
                sparse = self._sparse.search(query, top_k=candidate_k)
            self.last_sparse_results = tuple(sparse)
            with trace.measure("hybrid_rrf_merge"):
                candidates = _rrf_merge(dense, sparse, candidate_k, self._rrf_k)
            self.last_fused_results = tuple(candidates)

        if self._graph is not None:
            with trace.measure("graph_expansion"):
                candidates = self._graph.search_from_seeds(
                    candidates,
                    top_k=max(candidate_k, len(candidates)),
                )
                self.graph_diagnostics = tuple(self._graph.last_diagnostics)
                self.graph_summary = self._graph.last_summary
        else:
            self.graph_diagnostics = ()
            self.graph_summary = None

        self.last_graph_results = tuple(candidates)

        before = len(candidates)
        self.last_candidate_results = tuple(
            _merge_candidates(self.last_candidate_results, candidates)
        )
        with trace.measure("role_scope_adjustment"):
            candidates, diagnostics = self._role_scope(
                query,
                candidates,
                scale=0.02,
                focus_relation_clause=True,
            )
            self.last_diagnostics = diagnostics
        self.last_scope_results = tuple(candidates)

        if budget.rerank_k == 0:
            return candidates[:candidate_k], before, 0

        rerank_candidates = candidates[: max(budget.rerank_k, 1)]
        supplementer = getattr(
            self._candidate_retriever, "crossencoder_supplements", None
        )
        if callable(supplementer):
            supplemental_pool = getattr(
                self._candidate_retriever,
                "last_union_results",
                self.last_graph_results,
            )
            supplemental_candidates = supplementer(supplemental_pool)
            if supplemental_candidates:
                supplemental_candidates, _ = self._role_scope(
                    query,
                    supplemental_candidates,
                    scale=0.02,
                    focus_relation_clause=True,
                )
            rerank_candidates = _merge_candidates(
                rerank_candidates,
                supplemental_candidates,
            )
        rerank_candidates = _merge_candidates(
            rerank_candidates,
            self._advisory_supplements(plan, target_projects),
        )
        self.last_crossencoder_inputs = tuple(rerank_candidates)
        if "reranking" not in trace.stage_seconds:
            trace.reranker_reused = bool(
                getattr(self._reranker, "is_loaded", False)
            )
        with trace.measure("reranking"):
            reranked = self._reranker.rerank(
                query,
                rerank_candidates,
                top_k=len(rerank_candidates),
            )
        self.last_reranked_results = tuple(
            _merge_candidates(self.last_reranked_results, reranked)
        )
        with trace.measure("role_scope_adjustment"):
            reranked, diagnostics = self._role_scope(query, reranked, scale=1.0)
            self.last_diagnostics = diagnostics
        return reranked, before, len(reranked)

    def _advisory_supplements(
        self,
        plan: QueryPlan,
        target_projects: tuple[str, ...],
    ) -> list[SearchResult]:
        """Admit semantic candidates to reranking without assigning final rank."""

        admitted: list[Chunk] = []
        if plan.broad_document_query or plan.initial_route is QueryRoute.SYNTHESIS:
            pool = [
                chunk
                for chunk in self._chunks
                if not chunk.is_template
                and infer_document_class(chunk) in plan.preferred_document_classes
            ]
            for need in plan.needs:
                if not pool:
                    break
                best = max(pool, key=lambda chunk: _need_support_score(need, chunk))
                if _need_support_score(need, best) >= 0.20 and best not in admitted:
                    admitted.append(best)
            for chunk in sorted(
                pool,
                key=lambda value: (
                    -max(
                        (_need_support_score(need, value) for need in plan.needs),
                        default=0.0,
                    ),
                    value.source_path.casefold(),
                    value.start_line,
                ),
            ):
                if len(admitted) >= 8:
                    break
                if chunk not in admitted:
                    admitted.append(chunk)
        if plan.intent is AnswerIntent.COMPARISON:
            for project in target_projects:
                scoped = [
                    chunk
                    for chunk in self._chunks
                    if not chunk.is_template
                    and _project_for_chunk(chunk) == project
                    and infer_document_class(chunk) is DocumentClass.PROJECT_OVERVIEW
                ]
                admitted.extend(
                    chunk
                    for chunk in sorted(
                        scoped, key=lambda value: (value.start_line, value.chunk_id)
                    )[:3]
                    if chunk not in admitted
                )
        return [SearchResult(chunk, 0.0) for chunk in admitted]

    def _dense_search(
        self,
        query: str,
        top_k: int,
        trace: LatencyTrace,
    ) -> list[SearchResult]:
        traced = getattr(self._dense, "search_with_trace", None)
        if callable(traced):
            return list(traced(query, top_k=top_k, trace=trace))
        with trace.measure("dense_retrieval"):
            return self._dense.search(query, top_k=top_k)

    def _role_scope(
        self,
        query: str,
        candidates: Sequence[SearchResult],
        *,
        scale: float,
        focus_relation_clause: bool = False,
    ) -> tuple[list[SearchResult], tuple[object, ...]]:
        if not candidates:
            return [], ()
        retriever = RoleScopeAwareRetriever(
            _StaticRetriever(candidates),
            candidate_k=len(candidates),
            adjustment_scale=scale,
            focus_relation_clause=focus_relation_clause,
            normalize_base_scores=scale >= 1.0,
            max_chunks_per_source=2 if scale >= 1.0 else 3,
            supplemental_chunks=self._chunks,
        )
        results = retriever.search(query, top_k=len(candidates))
        results = _diversify_sources(
            results,
            max_chunks_per_source=2 if scale >= 1.0 else 3,
        )
        return results, tuple(retriever.last_diagnostics)

    def _semantic_order(
        self,
        candidates: Sequence[SearchResult],
        plan: QueryPlan,
        target_projects: tuple[str, ...],
    ) -> list[SearchResult]:
        if not candidates:
            return []
        scores = _normalized_scores(candidates)
        prepared: list[SearchResult] = []
        for candidate, base in zip(candidates, scores, strict=True):
            doc_class = infer_document_class(candidate.chunk)
            class_bonus = 0.30 if doc_class in plan.preferred_document_classes else 0.0
            project = _project_for_chunk(candidate.chunk)
            if target_projects and project:
                scope_bonus = 0.60 if project in target_projects else -0.75
            else:
                scope_bonus = 0.0
            need_bonus = min(
                0.35,
                0.18
                * sum(
                    _need_support_score(need, candidate.chunk) >= 0.35
                    for need in plan.needs
                ),
            )
            prepared.append(
                SearchResult(candidate.chunk, base + class_bonus + scope_bonus + need_bonus)
            )
        prepared.sort(key=lambda item: (-item.score, item.chunk.chunk_id))
        return prepared

    def _complete_document_sections(
        self,
        candidates: Sequence[SearchResult],
        plan: QueryPlan,
        route: QueryRoute,
    ) -> list[SearchResult]:
        if not candidates:
            return []
        completed = list(candidates)
        existing = {item.chunk.chunk_id for item in completed}
        source_limit = 1 if route is QueryRoute.FAST else (3 if route is QueryRoute.STANDARD else 6)
        candidate_sources: list[str] = []
        for candidate in candidates:
            source = _normalize_path(candidate.chunk.source_path)
            doc_class = infer_document_class(candidate.chunk)
            if (
                plan.broad_document_query
                or doc_class in plan.preferred_document_classes
            ) and source not in candidate_sources:
                candidate_sources.append(source)
            if len(candidate_sources) >= source_limit:
                break

        for source in candidate_sources:
            siblings = self._chunks_by_source.get(source, ())
            scored = sorted(
                (
                    (
                        max(
                            (_need_support_score(need, chunk) for need in plan.needs),
                            default=0.0,
                        ),
                        chunk,
                    )
                    for chunk in siblings
                    if chunk.chunk_id not in existing and not chunk.is_template
                ),
                key=lambda item: (-item[0], item[1].start_line, item[1].chunk_id),
            )
            for score, chunk in scored[:3]:
                if score < 0.20 and not plan.broad_document_query:
                    continue
                completed.append(SearchResult(chunk, 0.45 + score))
                existing.add(chunk.chunk_id)
        return _deduplicate_results(completed)

    def _select_evidence(
        self,
        candidates: Sequence[SearchResult],
        plan: QueryPlan,
        route: QueryRoute,
        target_projects: tuple[str, ...],
    ) -> tuple[list[SearchResult], list[NeedCoverage]]:
        evidence_k = self._budgets[route].evidence_k
        self.last_evidence_candidates = tuple(candidates)
        scored_by_need: dict[str, list[tuple[float, SearchResult]]] = {
            need.key: [] for need in plan.needs
        }
        eligible: list[SearchResult] = []
        exclusion_reasons: dict[str, str] = {}
        exact_needs = tuple(
            need
            for need in plan.needs
            if need.kind in {NeedKind.EXACT_FIELD, NeedKind.PROCUREMENT}
        )
        exact_only = bool(exact_needs) and len(exact_needs) == len(plan.needs)
        for candidate in candidates:
            project = _project_for_chunk(candidate.chunk)
            if target_projects and project and project not in target_projects:
                # Exact project scope is a hard admission signal. Related
                # equipment/person/protocol documents have no direct project
                # path and therefore remain eligible.
                exclusion_reasons[candidate.chunk.chunk_id] = "project_scope_filter"
                continue
            if exact_only and not any(
                _need_support_score(need, candidate.chunk) >= 0.48
                for need in exact_needs
            ):
                exclusion_reasons[candidate.chunk.chunk_id] = "exact_field_protection"
                continue
            eligible.append(candidate)
            for need in plan.needs:
                score = _need_support_score(need, candidate.chunk)
                scored_by_need[need.key].append((score, candidate))

        selected: list[SearchResult] = []
        selected_ids: set[str] = set()
        admission_phase: dict[str, str] = {}
        admitted_for_needs: dict[str, list[str]] = {}

        def admit(
            candidate: SearchResult,
            phase: str,
            need_keys: Sequence[str] = (),
        ) -> bool:
            chunk_id = candidate.chunk.chunk_id
            if chunk_id in selected_ids or len(selected) >= evidence_k:
                return False
            selected.append(candidate)
            selected_ids.add(chunk_id)
            admission_phase[chunk_id] = phase
            admitted_for_needs[chunk_id] = list(dict.fromkeys(need_keys))
            return True

        if plan.intent is AnswerIntent.COMPARISON and len(target_projects) > 1:
            for project in target_projects:
                scoped = [
                    candidate
                    for candidate in eligible
                    if _project_for_chunk(candidate.chunk) == project
                ]
                if not scoped:
                    continue
                for need in plan.needs:
                    best = max(
                        scoped,
                        key=lambda candidate: (
                            infer_document_class(candidate.chunk)
                            is DocumentClass.PROJECT_OVERVIEW,
                            _need_support_score(need, candidate.chunk),
                            candidate.score,
                        ),
                    )
                    if (
                        _need_support_score(need, best.chunk) >= 0.20
                    ):
                        if best.chunk.chunk_id in selected_ids:
                            admitted_for_needs.setdefault(
                                best.chunk.chunk_id, []
                            ).append(need.key)
                        else:
                            admit(best, "comparison_scope", (need.key,))
                    if len(selected) >= evidence_k:
                        break
                if len(selected) >= evidence_k:
                    break
        elif not exact_only:
            # Preserve authoritative high-ranked evidence before heuristic
            # need coverage. Sprint 17 previously discarded these chunks even
            # when the CrossEncoder had ranked them first.
            authoritative = [
                candidate
                for candidate in eligible
                if infer_document_class(candidate.chunk)
                in plan.preferred_document_classes
            ]
            preserved = _diversify_sources(
                authoritative or eligible,
                max_chunks_per_source=1,
            )
            preserved_count = min(
                3,
                max(0, evidence_k - len(selected)),
                max(1, evidence_k - len(plan.needs) + 1),
            )
            for candidate in preserved[:preserved_count]:
                admit(candidate, "authoritative_preservation")

        if plan.intent is not AnswerIntent.COMPARISON or len(selected) < evidence_k:
            for need in plan.needs:
                if len(selected) >= evidence_k:
                    break
                primary_class = (
                    need.preferred_document_classes[0]
                    if need.preferred_document_classes
                    else None
                )
                selected_sources = {
                    _normalize_path(candidate.chunk.source_path)
                    for candidate in selected
                }
                ranked = sorted(
                    scored_by_need[need.key],
                    key=lambda item: (
                        infer_document_class(item[1].chunk) is not primary_class,
                        -item[0],
                        _normalize_path(item[1].chunk.source_path) in selected_sources,
                        -item[1].score,
                        item[1].chunk.chunk_id,
                    ),
                )
                for score, candidate in ranked:
                    if score < 0.20:
                        break
                    if candidate.chunk.chunk_id in selected_ids:
                        admitted_for_needs.setdefault(
                            candidate.chunk.chunk_id, []
                        ).append(need.key)
                        continue
                    candidate_source = _normalize_path(candidate.chunk.source_path)
                    primary_novel_source = (
                        infer_document_class(candidate.chunk) is primary_class
                        and candidate_source not in selected_sources
                    )
                    if (
                        _redundant(candidate, selected)
                        and score < 0.70
                        and not primary_novel_source
                    ):
                        continue
                    admit(candidate, "per_need_coverage", (need.key,))
                    break
                if len(selected) >= evidence_k:
                    break

        target_count = evidence_k
        fillers = [
            candidate
            for candidate in eligible
            if infer_document_class(candidate.chunk) in plan.preferred_document_classes
            and (
                plan.intent is not AnswerIntent.COMPARISON
                or not target_projects
                or _project_for_chunk(candidate.chunk) in target_projects
            )
        ]
        fillers = _diversify_sources(fillers, max_chunks_per_source=1)
        for candidate in fillers:
            if len(selected) >= target_count:
                break
            if candidate.chunk.chunk_id in selected_ids:
                continue
            admit(candidate, "relevance_filler")

        if self._need_aware_admission and not exact_only:
            protected_ids: set[str] = set()
            for candidate, need_keys in _need_aware_candidates(
                eligible,
                plan.needs,
                evidence_k,
            ):
                chunk_id = candidate.chunk.chunk_id
                if chunk_id in selected_ids:
                    admission_phase[chunk_id] = "need_aware_protection"
                    admitted_for_needs[chunk_id] = list(need_keys)
                    protected_ids.add(chunk_id)
                    continue
                if len(selected) < evidence_k:
                    admit(candidate, "need_aware_protection", need_keys)
                    protected_ids.add(chunk_id)
                    continue
                replaceable = [
                    item
                    for item in selected
                    if item.chunk.chunk_id not in protected_ids
                    and set(admitted_for_needs.get(item.chunk.chunk_id, ()))
                    .intersection(need_keys)
                ]
                if not replaceable:
                    continue
                replacement = max(
                    replaceable,
                    key=lambda item: (
                        _normalize_path(item.chunk.source_path)
                        == _normalize_path(candidate.chunk.source_path),
                        len(
                            set(admitted_for_needs.get(item.chunk.chunk_id, ()))
                            .intersection(need_keys)
                        ),
                        -item.score,
                        item.chunk.chunk_id,
                    ),
                )
                index = selected.index(replacement)
                replaced_id = replacement.chunk.chunk_id
                selected[index] = candidate
                selected_ids.remove(replaced_id)
                selected_ids.add(chunk_id)
                admission_phase.pop(replaced_id, None)
                admitted_for_needs.pop(replaced_id, None)
                exclusion_reasons[replaced_id] = (
                    "replaced_by_need_aware_protection"
                )
                admission_phase[chunk_id] = "need_aware_protection"
                admitted_for_needs[chunk_id] = list(need_keys)
                protected_ids.add(chunk_id)

        selected = sorted(
            selected[:evidence_k],
            key=lambda candidate: (
                -sum(
                    _need_support_score(need, candidate.chunk) >= 0.48
                    for need in plan.needs
                ),
                -max(
                    (_need_support_score(need, candidate.chunk) for need in plan.needs),
                    default=0.0,
                ),
                -candidate.score,
                candidate.chunk.chunk_id,
            ),
        )
        coverage = _coverage_for_selected(plan.needs, selected)
        self.last_selected_results = tuple(selected)
        selected_id_set = {item.chunk.chunk_id for item in selected}
        decisions = []
        for candidate in candidates:
            scores = tuple(
                (need.key, _need_support_score(need, candidate.chunk))
                for need in plan.needs
            )
            if candidate.chunk.chunk_id in selected_id_set:
                reason = admission_phase.get(
                    candidate.chunk.chunk_id,
                    "selected_for_planned_need_or_authority",
                )
                was_selected = True
            elif candidate.chunk.chunk_id in exclusion_reasons:
                reason = exclusion_reasons[candidate.chunk.chunk_id]
                was_selected = False
            elif scores and max(score for _, score in scores) < 0.20:
                reason = "below_planned_need_support_threshold"
                was_selected = False
            elif _redundant(candidate, selected):
                reason = "semantic_deduplication"
                was_selected = False
            elif len(selected) >= evidence_k:
                reason = "bounded_evidence_limit"
                was_selected = False
            else:
                reason = "not_selected_for_planned_need"
                was_selected = False
            decisions.append(
                EvidenceSelectionDecision(
                    candidate.chunk.chunk_id,
                    candidate.chunk.source_path,
                    was_selected,
                    reason,
                    scores,
                    admission_phase.get(candidate.chunk.chunk_id),
                    tuple(
                        dict.fromkeys(
                            admitted_for_needs.get(candidate.chunk.chunk_id, ())
                        )
                    ),
                )
            )
        self.last_selection_decisions = tuple(decisions)
        return selected, coverage


def _coverage_for_selected(
    needs: Sequence[InformationNeed],
    selected: Sequence[SearchResult],
) -> list[NeedCoverage]:
    coverage: list[NeedCoverage] = []
    for need in needs:
        supporting = sorted(
            (
                (_need_support_score(need, result.chunk), result.chunk.chunk_id)
                for result in selected
            ),
            reverse=True,
        )
        best = supporting[0][0] if supporting else 0.0
        if best >= 0.48:
            status = EvidenceSupportStatus.SUPPORTED
        elif best >= 0.20:
            status = EvidenceSupportStatus.AMBIGUOUS
        else:
            status = EvidenceSupportStatus.UNSUPPORTED
        coverage.append(
            NeedCoverage(
                need=need,
                status=status,
                chunk_ids=tuple(
                    chunk_id for score, chunk_id in supporting if score >= 0.20
                ),
                score=best,
            )
        )
    return coverage


def _need_covering_candidate_pool(
    candidates: Sequence[SearchResult],
    plan: QueryPlan,
    limit: int,
) -> list[SearchResult]:
    """Keep at least one strong pre-rerank candidate for every planned need."""

    selected: list[SearchResult] = []
    selected_ids: set[str] = set()
    for need in plan.needs:
        if not candidates:
            break
        best = max(
            candidates,
            key=lambda result: (
                _need_support_score(need, result.chunk),
                result.score,
            ),
        )
        if _need_support_score(need, best.chunk) < 0.20:
            continue
        if best.chunk.chunk_id not in selected_ids:
            selected.append(best)
            selected_ids.add(best.chunk.chunk_id)
    for candidate in candidates:
        if len(selected) >= limit:
            break
        if candidate.chunk.chunk_id in selected_ids:
            continue
        selected.append(candidate)
        selected_ids.add(candidate.chunk.chunk_id)
    return selected[:limit]


def _need_aware_candidates(
    candidates: Sequence[SearchResult],
    needs: Sequence[InformationNeed],
    limit: int,
) -> list[tuple[SearchResult, tuple[str, ...]]]:
    """Choose strong, need-specific evidence before general slot allocation."""

    selected: list[tuple[SearchResult, tuple[str, ...]]] = []
    selected_ids: set[str] = set()
    covered: set[str] = set()
    for need in needs:
        if need.key in covered or len(selected) >= limit:
            continue
        supported = [
            candidate
            for candidate in candidates
            if candidate.chunk.chunk_id not in selected_ids
            and _material_need_support(need, candidate.chunk)
        ]
        if not supported:
            continue
        best = max(
            supported,
            key=lambda candidate: (
                _need_focus_score(need, candidate.chunk),
                _need_support_score(need, candidate.chunk),
                candidate.score,
                candidate.chunk.chunk_id,
            ),
        )
        covered_by_best = tuple(
            other.key
            for other in needs
            if other.key not in covered
            and _material_need_support(other, best.chunk)
        )
        selected.append((best, covered_by_best))
        selected_ids.add(best.chunk.chunk_id)
        covered.update(covered_by_best)
    return selected


def _material_need_support(need: InformationNeed, chunk: Chunk) -> bool:
    """Require supported evidence or unusually strong need-specific overlap."""

    base_score = _need_support_score(need, chunk)
    focus_score = _need_focus_score(need, chunk)
    if not need.focus_keywords:
        return base_score >= 0.48
    return (base_score >= 0.48 and focus_score >= 0.35) or (
        base_score >= 0.20 and focus_score >= 0.65
    )


def _need_focus_score(need: InformationNeed, chunk: Chunk) -> float:
    terms = tuple(
        dict.fromkeys(
            term.casefold() for term in need.focus_keywords if len(term) > 1
        )
    )
    if not terms:
        return 0.0
    text = build_search_text(chunk).casefold()
    return sum(term in text for term in terms) / len(terms)


def _rrf_merge(
    dense: Sequence[SearchResult],
    sparse: Sequence[SearchResult],
    top_k: int,
    rrf_k: int,
) -> list[SearchResult]:
    chunks: dict[str, Chunk] = {}
    scores: dict[str, float] = {}
    for ranking in (dense, sparse):
        seen: set[str] = set()
        for rank, result in enumerate(ranking, start=1):
            chunk_id = result.chunk.chunk_id
            if chunk_id in seen:
                continue
            seen.add(chunk_id)
            chunks.setdefault(chunk_id, result.chunk)
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (rrf_k + rank)
    ranked = sorted(scores, key=lambda chunk_id: (-scores[chunk_id], chunk_id))
    return [SearchResult(chunks[value], scores[value]) for value in ranked[:top_k]]


def _need_support_score(need: InformationNeed, chunk: Chunk) -> float:
    text = build_search_text(chunk).casefold()
    if need.kind in {NeedKind.PROCUREMENT, NeedKind.EXACT_FIELD}:
        return _explicit_field_signal(need, chunk)
    doc_class = infer_document_class(chunk)
    terms = tuple(term.casefold() for term in need.keywords if len(term) > 1)
    term_ratio = sum(term in text for term in terms) / len(terms) if terms else 0.0
    anchors = tuple(
        term.casefold() for term in need.anchor_keywords if len(term) > 1
    )
    anchor_ratio = (
        sum(term in text for term in anchors) / len(anchors) if anchors else 0.0
    )
    class_score = 0.0
    if doc_class in need.preferred_document_classes:
        class_score = 0.36 if doc_class is need.preferred_document_classes[0] else 0.28
    signal_text = "\n".join((*chunk.heading_path[-1:], chunk.text)).casefold()
    signal = _kind_signal(need.kind, signal_text, chunk)
    heading_terms = set(query_terms(" ".join(chunk.heading_path)))
    heading_overlap = (
        len(heading_terms.intersection(terms)) / len(set(terms)) if terms else 0.0
    )
    score = min(
        1.0,
        0.24 * term_ratio
        + 0.20 * anchor_ratio
        + class_score
        + 0.30 * signal
        + 0.12 * heading_overlap,
    )
    if need.kind is NeedKind.WARNINGS and need.key != "warnings":
        anchor_terms = {term.casefold() for term in need.anchor_keywords}
        generic_terms = {
            "warning", "warnings", "reject", "stop", "during", "do not",
            "never", "must not", "avoid", "mistakes", "failure", "failures",
        }
        relation_terms = tuple(
            term
            for term in terms
            if term not in anchor_terms and term not in generic_terms
        )
        if relation_terms and sum(term in text for term in relation_terms) < 2:
            return min(score, 0.34)
    if need.kind in {
        NeedKind.OWNER,
        NeedKind.OPERATOR,
        NeedKind.CONTACT,
        NeedKind.CURRENT_ROLE,
        NeedKind.HISTORICAL_ROLE,
    }:
        if signal == 0.0:
            return min(score, 0.34)
        if doc_class is DocumentClass.PERSON and re.search(
            r"responsibil|practical contact",
            signal_text,
        ):
            score = min(1.0, score + 0.18)
        if (
            need.kind is NeedKind.CONTACT
            and "calibrat" in need.query.casefold()
            and re.search(r"\bcalibrat", chunk.text, re.IGNORECASE)
        ):
            score = min(1.0, score + 0.12)
    return score


def evidence_support_score(need: InformationNeed, chunk: Chunk) -> float:
    """Score support for one planned need in an already-retrieved evidence unit.

    This public wrapper is intentionally post-retrieval: evidence assembly can
    reuse the exact deterministic support semantics without invoking or
    changing dense, sparse, graph, fusion, or reranking behavior.
    """

    return _need_support_score(need, chunk)


def _explicit_field_signal(need: InformationNeed, chunk: Chunk) -> float:
    """Require the requested field and an explicit value in the same line."""

    field = need.key.removeprefix("exact_")
    if not _exact_entity_match(need, chunk):
        return 0.0
    relations: dict[str, str] = {
        "purchase_order": r"\b(?:purchase order|po(?: number)?)\b",
        "purchase_price": r"\b(?:purchase price|price paid|original price)\b",
        "serial_number": r"\bserial(?: number)?\b",
        "manufacturer": r"\b(?:manufacturer|manufactured by)\b",
        "supplier_part_number": r"\b(?:supplier part number|part number|part no\.?)\b",
        "installation_date": r"\b(?:installed|installation date)\b",
        "local_id": r"\b(?:equipment id|local id)\b",
        "restart_date": r"\brestart(?:ed|s|ing)?\b",
        "replacement_date": r"\breplac(?:e|ed|ement|ing)\b",
        "fixation_reagent": r"\b(?:fixation reagent|fixative|reagent)\b",
        "concentration": r"\bconcentration\b",
        "diagnosis": r"\b(?:diagnos(?:e|ed|is|tic)|disease)\b",
        "accuracy": r"\baccuracy\b",
        "employer_institution": r"\b(?:employ(?:ed|er|ment)|institutional affiliation|affiliation)\b",
    }
    relation = relations.get(field)
    if relation is None:
        return 0.0
    negative = re.compile(
        r"\b(?:unknown|not stated|not recorded|not available|missing|"
        r"never intended|not validated|cannot determine|no exact)\b",
        re.IGNORECASE,
    )
    for line in chunk.text.splitlines():
        if not re.search(relation, line, re.IGNORECASE) or negative.search(line):
            continue
        if field in {"manufacturer", "fixation_reagent", "diagnosis", "employer_institution"}:
            if re.search(r"(?::|\bby\b|\bat\b)\s*[*_`\[]*[A-Za-z][A-Za-z0-9 .&/_-]{2,}", line):
                return 1.0
            continue
        if field == "concentration":
            if re.search(r"\b\d+(?:[.,]\d+)?\s*(?:%|mM|µM|uM|mg/mL|mol/L)\b", line, re.IGNORECASE):
                return 1.0
            continue
        if field in {"installation_date", "restart_date", "replacement_date"}:
            if re.search(r"\b(?:19|20)\d{2}(?:[-/]\d{1,2}(?:[-/]\d{1,2})?)?\b", line):
                return 1.0
            continue
        if re.search(r"(?::|#)\s*[*_`]*\S.*\d", line):
            return 1.0
    return 0.0


def _exact_entity_match(need: InformationNeed, chunk: Chunk) -> bool:
    ignored = {
        "accuracy", "calendar", "concentration", "current", "date", "exact",
        "explicit", "field", "fixation", "id", "installation", "institution",
        "local", "manufacturer", "number", "original", "part", "price",
        "purchase", "reagent", "replacement", "restart", "serial", "supplier",
    }
    anchors = tuple(
        term for term in need.anchor_keywords if term not in ignored and len(term) > 2
    )
    if not anchors:
        return True
    # Exact fields must belong to the named entity, not merely appear in a
    # related person's notes.  Title/path are the conservative identity
    # boundary; the full body is deliberately not used for this check.
    searchable = f"{chunk.title} {_normalize_path(chunk.source_path)}".casefold()
    hits = sum(term in searchable for term in anchors)
    return hits >= (2 if len(anchors) >= 3 else 1)


def _kind_signal(kind: NeedKind, text: str, chunk: Chunk) -> float:
    patterns: dict[NeedKind, tuple[str, ...]] = {
        NeedKind.OWNER: (r"\bowner\s*:", r"\bowned by\b", r"\bowns\b"),
        NeedKind.OPERATOR: (r"\boperator\b", r"\boperat(?:e|es|ing)\b", r"run[- ]level", r"acquisition sequence", r"hands[- ]on expert"),
        NeedKind.CONTACT: (r"\bcontact\b", r"\bask\b", r"\bresponsib", r"hands[- ]on expert", r"\bowner\s*:"),
        NeedKind.CURRENT_ROLE: (r"\bcurrent\b.*\b(?:expert|owner|operator|role)\b",),
        NeedKind.HISTORICAL_ROLE: (r"\b(?:historical|former|previous)\b.*\b(?:expert|owner|operator|role)\b",),
        NeedKind.CALIBRATION: (r"\bcalibrat", r"flat[- ]field", r"optical geometry", r"stage zero"),
        NeedKind.PREPARATION: (r"\bbefore\b", r"\bprepare", r"prerequis", r"first acquisition", r"pre[- ]run"),
        NeedKind.PROCEDURE: (r"\bmust\b", r"\bshould\b", r"\bstep\b", r"\bafter\b", r"\bprocedure\b"),
        NeedKind.KNOWN_FAILURES: (r"\bfail", r"\breject", r"\bavoid\b", r"\bmistake", r"confound"),
        NeedKind.WARNINGS: (r"\bwarning\b", r"\bnever\b", r"\bdo not\b", r"\bstop\b", r"\breject\b"),
        NeedKind.FIRST_STEPS: (r"first day", r"first week", r"getting started", r"onboarding", r"\bstart\b"),
        NeedKind.TRAINING: (r"\btraining\b", r"\bsupervis", r"current member", r"induction"),
        NeedKind.ACCESS: (r"\baccess\b", r"\baccount", r"\bpermission", r"\bbadge\b", r"\bcontact\b"),
        NeedKind.SAFETY: (r"\bsafety\b", r"\bhazard\b", r"\bprotect", r"\bdo not\b"),
        NeedKind.CAUSE: (r"\bbecause\b", r"\bdue to\b", r"\bconfound", r"\brejected\b", r"\bcause", r"\bbacklash\b", r"\bdrying\b", r"cannot be separated"),
        NeedKind.EVIDENCE: (r"\bmeasur", r"\bobserv", r"\bresult", r"\bmedian\b", r"%", r"\bpixel"),
        NeedKind.CURRENT_PRACTICE: (r"\bcurrent\b", r"\bnow\b", r"\baccepted\b", r"\bstandard", r"\bprotocol"),
        NeedKind.CURRENT_STATE: (r"\bstatus\b", r"\bcurrent\b", r"\bactive\b", r"\barchived\b", r"\baccepted\b"),
        NeedKind.COMPARISON: (r"\bdistinct\b", r"\bdifferent\b", r"\bseparate\b", r"\brelated\b", r"\bsubproject\b"),
        NeedKind.SOFTWARE: (r"\brepository\b", r"\bcode\b", r"\bentry point\b", r"\bruns?\b"),
        NeedKind.IDENTITY: (r"\brole\b", r"responsibilities", r"\bprojects?\b", r"\bperson\b"),
    }
    if kind is NeedKind.PROCUREMENT:
        for line in text.splitlines():
            if re.search(r"\b(?:purchase order|po)\b", line) and re.search(
                r"(?:[:#]\s*|\b)(?=[a-z0-9-]*\d)[a-z0-9-]{4,}", line
            ) and not re.search(r"\b(?:unknown|not stated|not available|missing)\b", line):
                return 1.0
        return 0.0
    if kind is NeedKind.CAUSE:
        if re.search(
            r"\bbecause\b|\bdue to\b|\bconfound|\bbacklash\b|\bdrying\b|cannot be separated",
            text,
            re.IGNORECASE,
        ):
            return 1.0
        return 0.35 if re.search(r"\brejected\b|\bcause", text, re.IGNORECASE) else 0.0
    if kind is NeedKind.EVIDENCE:
        if re.search(
            r"\bmeasur|\bobserv|\bmedian\b|\bpixel|\bdecreas|\bcontract|\d+(?:[.,]\d+)?\s*%",
            text,
            re.IGNORECASE,
        ):
            return 1.0
        return 0.25 if re.search(r"\bresult\b|\bevidence\b", text, re.IGNORECASE) else 0.0
    if kind is NeedKind.COMPARISON:
        if re.search(
            r"\bdistinct\b|\bdifferent\b|\bseparate\b|\bsubproject\b|\bgoal\b|\bscope\b",
            text,
            re.IGNORECASE,
        ):
            return 1.0
        return 0.35 if re.search(r"\brelated\b", text, re.IGNORECASE) else 0.0
    if kind is NeedKind.NUMERIC_FACT:
        return 1.0 if re.search(r"\b\d+(?:[.,]\d+)?(?:\s*[–-]\s*\d+(?:[.,]\d+)?)?\s*(?:%|µm|μm|um|mm|cm|nm|px|pixels?|seconds?|minutes?|hours?|°c|v|ma)?\b", text) else 0.0
    if kind is NeedKind.FACT:
        return 0.8 if chunk.title.casefold() in text else 0.45
    values = patterns.get(kind, ())
    return 1.0 if any(re.search(pattern, text, re.IGNORECASE) for pattern in values) else 0.0


def _known_projects(chunks: Sequence[Chunk]) -> tuple[tuple[str, str], ...]:
    values: dict[str, str] = {}
    for chunk in chunks:
        path = PurePosixPath(_normalize_path(chunk.source_path))
        parts = path.parts
        if len(parts) >= 2 and parts[0].casefold().startswith("10-"):
            raw = parts[1]
            values.setdefault(" ".join(raw.casefold().split()), raw)
    return tuple(sorted(values.items(), key=lambda item: (-len(item[0]), item[0])))


def _target_projects(
    query: str,
    known_projects: tuple[tuple[str, str], ...],
) -> tuple[str, ...]:
    lowered = " ".join(query.casefold().split())
    spans: list[tuple[int, int]] = []
    targets: list[str] = []
    for normalized, _display in known_projects:
        for match in re.finditer(rf"(?<![a-z0-9]){re.escape(normalized)}(?![a-z0-9])", lowered):
            span = match.span()
            if any(start <= span[0] and span[1] <= end for start, end in spans):
                continue
            spans.append(span)
            targets.append(normalized)
    return tuple(dict.fromkeys(targets))


def _project_for_chunk(chunk: Chunk) -> str | None:
    parts = PurePosixPath(_normalize_path(chunk.source_path)).parts
    if len(parts) >= 2 and parts[0].casefold().startswith("10-"):
        return " ".join(parts[1].casefold().split())
    return None


def _mentions_project(chunk: Chunk, project: str) -> bool:
    normalized_project = " ".join(project.casefold().split())
    marker = f"10-projects/{normalized_project}/overview"
    searchable = "\n".join(
        (
            chunk.text,
            *(getattr(link, "target", str(link)) for link in chunk.wikilinks),
        )
    ).replace("\\", "/").casefold()
    return marker in searchable


def _diversify_sources(
    candidates: Sequence[SearchResult],
    *,
    max_chunks_per_source: int,
) -> list[SearchResult]:
    """Keep duplicate chunks from crowding distinct evidence out of early ranks."""

    selected: list[SearchResult] = []
    deferred: list[SearchResult] = []
    counts: dict[str, int] = {}
    for candidate in candidates:
        source = candidate.chunk.source_path.replace("\\", "/").casefold()
        if counts.get(source, 0) >= max_chunks_per_source:
            deferred.append(candidate)
            continue
        counts[source] = counts.get(source, 0) + 1
        selected.append(candidate)
    return [*selected, *deferred]


def _normalized_scores(candidates: Sequence[SearchResult]) -> list[float]:
    values = [float(item.score) for item in candidates]
    if not all(math.isfinite(value) for value in values):
        raise ValueError("retrieval scores must be finite")
    low, high = min(values), max(values)
    if math.isclose(low, high):
        return [1.0 - (index / max(len(values), 1)) * 0.01 for index in range(len(values))]
    return [(value - low) / (high - low) for value in values]


def _merge_candidates(
    existing: Sequence[SearchResult],
    incoming: Sequence[SearchResult],
) -> list[SearchResult]:
    best: dict[str, SearchResult] = {item.chunk.chunk_id: item for item in existing}
    for item in incoming:
        previous = best.get(item.chunk.chunk_id)
        if previous is None or item.score > previous.score:
            best[item.chunk.chunk_id] = item
    return sorted(best.values(), key=lambda item: (-item.score, item.chunk.chunk_id))


def _deduplicate_results(values: Sequence[SearchResult]) -> list[SearchResult]:
    return list({item.chunk.chunk_id: item for item in reversed(values)}.values())[::-1]


def _redundant(candidate: SearchResult, selected: Sequence[SearchResult]) -> bool:
    candidate_terms = set(query_terms(candidate.chunk.text))
    if not candidate_terms:
        return False
    for existing in selected:
        existing_terms = set(query_terms(existing.chunk.text))
        union = candidate_terms | existing_terms
        if union and len(candidate_terms & existing_terms) / len(union) >= 0.78:
            return True
    return False


def _coverage_sufficient(coverage: Sequence[NeedCoverage]) -> bool:
    return bool(coverage) and all(
        item.status is EvidenceSupportStatus.SUPPORTED
        for item in coverage
        if item.need.critical
    )


def _uncovered_needs(coverage: Sequence[NeedCoverage]) -> list[InformationNeed]:
    return [
        item.need
        for item in coverage
        if item.need.critical and item.status is not EvidenceSupportStatus.SUPPORTED
    ]


def _normalize_path(value: str) -> str:
    return value.replace("\\", "/").lstrip("./")


__all__ = [
    "AdaptiveRetrievalResult",
    "AdaptiveRetriever",
    "DEFAULT_ROUTE_BUDGETS",
    "EvidenceSupportStatus",
    "NeedCoverage",
    "RouteBudget",
    "evidence_support_score",
]
