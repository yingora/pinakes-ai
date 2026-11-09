"""Bounded post-retrieval evidence assembly for grounded answers.

The assembler deliberately consumes candidates that have already passed the
canonical retrieval/ranking pipeline.  It does not query an index, alter
retrieval scores globally, or perform model inference.  Its job is to preserve
one useful evidence unit for each deterministic information need and, when a
canonical guide is strongly identified, complete only relevant sibling
sections from that same document.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import PurePosixPath

from pinakes.adaptive_retrieval import evidence_support_score
from pinakes.models import Chunk
from pinakes.query_planning import (
    AnswerIntent,
    DocumentClass,
    NeedKind,
    QueryPlan,
    QueryRoute,
    infer_document_class,
    query_terms,
)
from pinakes.vector_store import SearchResult


_ROUTE_LIMITS = {
    QueryRoute.FAST: 5,
    QueryRoute.STANDARD: 6,
    QueryRoute.SYNTHESIS: 8,
}


@dataclass(frozen=True)
class EvidenceAssemblyDecision:
    """Inspectable final disposition for one assembler input chunk."""

    chunk_id: str
    source_path: str
    selected: bool
    reason: str


class EvidenceAssembler:
    """Assemble complementary, non-duplicative evidence after retrieval."""

    def __init__(self, chunks: Sequence[Chunk] = ()) -> None:
        grouped: dict[str, list[Chunk]] = {}
        for chunk in chunks:
            if chunk.is_template or not _meaningful(chunk.text):
                continue
            grouped.setdefault(_path(chunk.source_path), []).append(chunk)
        self._chunks_by_source = {
            source: tuple(
                sorted(values, key=lambda item: (item.start_line, item.chunk_id))
            )
            for source, values in grouped.items()
        }
        self.last_decisions: tuple[EvidenceAssemblyDecision, ...] = ()

    def assemble(
        self,
        results: Sequence[SearchResult],
        *,
        plan: QueryPlan,
        route: QueryRoute,
    ) -> tuple[SearchResult, ...]:
        """Return a stable bounded set covering supported planned needs."""

        candidates = _unique_meaningful(results)
        if not candidates:
            self.last_decisions = tuple(
                EvidenceAssemblyDecision(
                    item.chunk.chunk_id,
                    item.chunk.source_path,
                    False,
                    "deduplicated_or_empty",
                )
                for item in results
            )
            return ()
        if any(
            need.kind in {NeedKind.EXACT_FIELD, NeedKind.PROCUREMENT}
            for need in plan.needs
        ):
            # Exact-field admission is an abstention boundary owned by the
            # retriever.  Sibling completion must never weaken it.
            assembled = tuple(candidates)
            self._record_decisions(
                results,
                assembled,
                "exact_field_protection",
                limit=len(assembled),
                plan=plan,
            )
            return assembled

        limit = max(
            len(candidates),
            min(_ROUTE_LIMITS[route], max(1, len(plan.needs) + 1)),
        )
        limit = min(limit, _ROUTE_LIMITS[route])
        canonical = self._canonical_source(candidates, plan)
        pool = list(candidates)
        if canonical is not None:
            pool = self._complete_canonical_source(pool, canonical, plan)

        original_rank = {
            item.chunk.chunk_id: index for index, item in enumerate(candidates)
        }
        selected: list[SearchResult] = []
        selected_ids: set[str] = set()

        if plan.intent is AnswerIntent.COMPARISON:
            for item in _comparison_scope_seeds(candidates, plan.question):
                _append_if_distinct(selected, selected_ids, item)
                if len(selected) >= limit:
                    break

        for need in plan.needs:
            if any(
                evidence_support_score(need, item.chunk) >= 0.48
                for item in selected
            ):
                continue
            ranked = sorted(
                pool,
                key=lambda item: (
                    -(
                        evidence_support_score(need, item.chunk)
                        + (
                            0.16
                            if canonical is not None
                            and _path(item.chunk.source_path) == canonical
                            else 0.0
                        )
                    ),
                    infer_document_class(item.chunk)
                    not in need.preferred_document_classes[:1],
                    original_rank.get(item.chunk.chunk_id, 10_000),
                    -float(item.score),
                    item.chunk.chunk_id,
                ),
            )
            for item in ranked:
                if evidence_support_score(need, item.chunk) < 0.20:
                    break
                if item.chunk.chunk_id in selected_ids:
                    continue
                if _redundant_with_selected(item, selected):
                    continue
                _append_if_distinct(selected, selected_ids, item)
                break
            if len(selected) >= limit:
                break

        if canonical is not None:
            canonical_fillers = sorted(
                (
                    item
                    for item in pool
                    if _path(item.chunk.source_path) == canonical
                ),
                key=lambda item: (
                    -max(
                        (
                            evidence_support_score(need, item.chunk)
                            for need in plan.needs
                        ),
                        default=0.0,
                    ),
                    item.chunk.start_line,
                    item.chunk.chunk_id,
                ),
            )
        else:
            canonical_fillers = []
        canonical_sufficient = canonical is not None and all(
            any(evidence_support_score(need, item.chunk) >= 0.48 for item in selected)
            for need in plan.needs
        )
        for item in [*canonical_fillers, *candidates, *pool]:
            if len(selected) >= limit:
                break
            if item.chunk.chunk_id in selected_ids:
                continue
            if (
                canonical_sufficient
                and canonical is not None
                and _path(item.chunk.source_path) != canonical
            ):
                continue
            if plan.needs and max(
                evidence_support_score(need, item.chunk) for need in plan.needs
            ) < 0.20:
                continue
            if _redundant_with_selected(item, selected):
                continue
            _append_if_distinct(selected, selected_ids, item)

        assembled = tuple(selected[:limit])
        self._record_decisions(
            results,
            assembled,
            "selected_for_need_or_fill",
            limit=limit,
            plan=plan,
        )
        return assembled

    def _record_decisions(
        self,
        inputs: Sequence[SearchResult],
        assembled: Sequence[SearchResult],
        selected_reason: str,
        *,
        limit: int,
        plan: QueryPlan,
    ) -> None:
        selected_ids = {item.chunk.chunk_id for item in assembled}
        decisions: list[EvidenceAssemblyDecision] = []
        selected = list(assembled)
        for item in inputs:
            if item.chunk.chunk_id in selected_ids:
                reason = selected_reason
                kept = True
            elif not _meaningful(item.chunk.text):
                reason = "empty_evidence"
                kept = False
            elif _redundant_with_selected(item, selected):
                reason = "same_source_lexical_deduplication"
                kept = False
            elif plan.needs and max(
                evidence_support_score(need, item.chunk) for need in plan.needs
            ) < 0.20:
                reason = "below_planned_need_support_threshold"
                kept = False
            elif len(assembled) >= limit:
                reason = "bounded_selection_limit"
                kept = False
            else:
                reason = "not_selected_for_planned_need"
                kept = False
            decisions.append(
                EvidenceAssemblyDecision(
                    item.chunk.chunk_id,
                    item.chunk.source_path,
                    kept,
                    reason,
                )
            )
        self.last_decisions = tuple(decisions)

    def _canonical_source(
        self,
        results: Sequence[SearchResult],
        plan: QueryPlan,
    ) -> str | None:
        if not plan.broad_document_query:
            return None
        grouped: dict[str, list[SearchResult]] = {}
        for result in results:
            grouped.setdefault(_path(result.chunk.source_path), []).append(result)
        ranked: list[tuple[float, str]] = []
        for source, values in grouped.items():
            document_class = infer_document_class(values[0].chunk)
            if document_class is not DocumentClass.ONBOARDING:
                continue
            supported = sum(
                any(evidence_support_score(need, item.chunk) >= 0.48 for item in values)
                for need in plan.needs
            )
            source_score = 2.0 + supported + min(len(values), 3) * 0.15
            ranked.append((source_score, source))
        if not ranked:
            return None
        ranked.sort(key=lambda item: (-item[0], item[1]))
        return ranked[0][1]

    def _complete_canonical_source(
        self,
        results: list[SearchResult],
        canonical: str,
        plan: QueryPlan,
    ) -> list[SearchResult]:
        existing = {item.chunk.chunk_id for item in results}
        anchor_scores = [
            float(item.score)
            for item in results
            if _path(item.chunk.source_path) == canonical
        ]
        anchor = max(anchor_scores, default=0.5)
        siblings = []
        for chunk in self._chunks_by_source.get(canonical, ()):
            if chunk.chunk_id in existing:
                continue
            support = max(
                (evidence_support_score(need, chunk) for need in plan.needs),
                default=0.0,
            )
            if support < 0.20:
                continue
            siblings.append(SearchResult(chunk, anchor * 0.75 + support * 0.25))
        siblings.sort(
            key=lambda item: (
                -max(
                    (
                        evidence_support_score(need, item.chunk)
                        for need in plan.needs
                    ),
                    default=0.0,
                ),
                item.chunk.start_line,
                item.chunk.chunk_id,
            )
        )
        # Completion is deliberately bounded before final route selection.
        return _unique_meaningful([*results, *siblings[:8]])


def _comparison_scope_seeds(
    results: Sequence[SearchResult],
    question: str,
) -> list[SearchResult]:
    lowered = " ".join(question.casefold().split())
    grouped: dict[str, list[SearchResult]] = {}
    for item in results:
        parts = PurePosixPath(_path(item.chunk.source_path)).parts
        if len(parts) < 2 or not parts[0].casefold().startswith("10-"):
            continue
        project = " ".join(parts[1].casefold().split())
        if project not in lowered:
            continue
        grouped.setdefault(project, []).append(item)
    seeds: list[SearchResult] = []
    for project in sorted(grouped, key=lambda value: lowered.find(value)):
        seeds.append(
            max(
                grouped[project],
                key=lambda item: (
                    infer_document_class(item.chunk) is DocumentClass.PROJECT_OVERVIEW,
                    item.score,
                ),
            )
        )
    return seeds


def _append_if_distinct(
    selected: list[SearchResult],
    selected_ids: set[str],
    item: SearchResult,
) -> None:
    if item.chunk.chunk_id in selected_ids:
        return
    selected.append(item)
    selected_ids.add(item.chunk.chunk_id)


def _unique_meaningful(values: Sequence[SearchResult]) -> list[SearchResult]:
    selected: list[SearchResult] = []
    seen_ids: set[str] = set()
    for item in values:
        if item.chunk.chunk_id in seen_ids or not _meaningful(item.chunk.text):
            continue
        seen_ids.add(item.chunk.chunk_id)
        if _redundant_with_selected(item, selected):
            continue
        selected.append(item)
    return selected


def _redundant_with_selected(
    candidate: SearchResult,
    selected: Sequence[SearchResult],
) -> bool:
    candidate_terms = set(query_terms(candidate.chunk.text))
    if not candidate_terms:
        return True
    candidate_source = _path(candidate.chunk.source_path)
    for existing in selected:
        if _path(existing.chunk.source_path) != candidate_source:
            continue
        existing_terms = set(query_terms(existing.chunk.text))
        union = candidate_terms | existing_terms
        if union and len(candidate_terms & existing_terms) / len(union) >= 0.88:
            return True
    return False


def _meaningful(text: str) -> bool:
    return bool("".join(character for character in text if character.isalnum()))


def _path(value: str) -> str:
    return value.strip().replace("\\", "/").lstrip("./").casefold()


__all__ = ["EvidenceAssembler", "EvidenceAssemblyDecision"]
