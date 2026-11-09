"""Grounded answer orchestration, citation validation, and source rendering."""

from __future__ import annotations

import posixpath
import re
import time
from collections.abc import Sequence
from dataclasses import dataclass, replace
from enum import Enum

from pinakes.adaptive_retrieval import (
    AdaptiveRetrievalResult,
    EvidenceSupportStatus,
)
from pinakes.answer_rendering import (
    EntityNormalizer,
    answer_artifact_flags,
    is_file_redirection_answer,
)
from pinakes.context import ContextBuilder, EvidenceContext, EvidenceSource
from pinakes.coverage_enforcement import (
    CoverageRepairResult,
    ProductionCoverageEnforcer,
)
from pinakes.evidence_assembly import EvidenceAssembler
from pinakes.latency import AskDiagnostics, LatencyTrace
from pinakes.llm import ChatModel
from pinakes.prompting import ChatMessage, GroundedPromptBuilder
from pinakes.query_planning import NeedKind, QueryPlan, QueryPlanner, QueryRoute
from pinakes.retrieval import Retriever
from pinakes.vector_store import SearchResult


CITATION_LABEL_RE = re.compile(r"\[(S[1-9][0-9]*)\]")
INSUFFICIENT_EVIDENCE_ANSWER = (
    "I could not find sufficient evidence in the indexed knowledge base "
    "to answer this question."
)
INSUFFICIENT_EVIDENCE_INDICATORS = (
    "the available evidence does not provide",
    "the available evidence is insufficient",
    "i could not find sufficient evidence",
    "there is not enough evidence",
    "the supplied evidence does not",
    "the indexed knowledge base does not contain",
)


class GroundingStatus(str, Enum):
    """Small presentation signal derived from citations and clear refusals."""

    GROUNDED = "grounded"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    UNCITED = "uncited"


@dataclass(frozen=True)
class SourceCitation:
    """Application-owned source metadata associated with an evidence label."""

    label: str
    source_path: str
    heading_path: tuple[str, ...]
    start_line: int
    end_line: int
    chunk_id: str


@dataclass(frozen=True)
class AnswerResult:
    """Generated answer plus transparent, non-verification grounding signals."""

    question: str
    answer: str
    citations: tuple[SourceCitation, ...]
    all_sources: tuple[SourceCitation, ...]
    unknown_citation_labels: tuple[str, ...]
    model_name: str
    evidence_truncated: bool
    evidence_context: EvidenceContext
    retrieval_diagnostics: tuple[object, ...] = ()
    diagnostics: AskDiagnostics | None = None
    coverage_enforcement: CoverageRepairResult | None = None

    @property
    def has_valid_citations(self) -> bool:
        return bool(self.citations)

    @property
    def grounding_status(self) -> GroundingStatus:
        if self.has_valid_citations:
            return GroundingStatus.GROUNDED
        if is_insufficient_evidence_answer(self.answer):
            return GroundingStatus.INSUFFICIENT_EVIDENCE
        return GroundingStatus.UNCITED


class AnswerGenerator:
    """Retrieve, select evidence, prompt, generate, and validate citations."""

    def __init__(
        self,
        retriever: Retriever,
        context_builder: ContextBuilder,
        prompt_builder: GroundedPromptBuilder,
        chat_model: ChatModel,
        *,
        evidence_assembler: EvidenceAssembler | None = None,
        entity_normalizer: EntityNormalizer | None = None,
        context_budgets: dict[QueryRoute, int] | None = None,
        source_budgets: dict[QueryRoute, int] | None = None,
        generation_budgets: dict[QueryRoute, int] | None = None,
        coverage_enforcer: ProductionCoverageEnforcer | None = None,
        index_reused: bool = True,
        graph_reused: bool = True,
    ) -> None:
        self._retriever = retriever
        self._context_builder = context_builder
        self._prompt_builder = prompt_builder
        self._chat_model = chat_model
        self._planner = QueryPlanner()
        self._evidence_assembler = evidence_assembler or EvidenceAssembler()
        self._entity_normalizer = entity_normalizer or EntityNormalizer()
        self._context_budgets = context_budgets or {
            QueryRoute.FAST: 1600,
            QueryRoute.STANDARD: 2800,
            QueryRoute.SYNTHESIS: 3200,
        }
        self._source_budgets = source_budgets or {
            QueryRoute.FAST: 1600,
            QueryRoute.STANDARD: 1600,
            QueryRoute.SYNTHESIS: 1400,
        }
        self._generation_budgets = generation_budgets or {
            QueryRoute.FAST: 160,
            QueryRoute.STANDARD: 320,
            QueryRoute.SYNTHESIS: 256,
        }
        self._coverage_enforcer = coverage_enforcer
        self._index_reused = index_reused
        self._graph_reused = graph_reused

    def answer(self, question: str, *, top_k: int = 5) -> AnswerResult:
        if not question.strip():
            raise ValueError("question cannot be empty")
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero")

        request_started = time.perf_counter()
        normalized_question = question.strip()
        trace = LatencyTrace(index_reused=self._index_reused, graph_reused=self._graph_reused)
        with trace.measure("query_analysis_routing"):
            plan = self._planner.plan(normalized_question)
        adaptive: AdaptiveRetrievalResult | None = None
        planned_search = getattr(self._retriever, "search_with_plan", None)
        if callable(planned_search):
            adaptive = planned_search(
                normalized_question,
                plan=plan,
                trace=trace,
                top_k=top_k,
            )
            results = list(adaptive.results)
            route = adaptive.route
        else:
            results = self._retriever.search(normalized_question, top_k=top_k)
            route = plan.initial_route
            trace.initial_route = route.value
            trace.route = route.value
            trace.intent = plan.intent.value
        retrieval_diagnostics = tuple(
            getattr(self._retriever, "last_diagnostics", ())
        )
        with trace.measure("evidence_assembly"):
            results = list(
                self._evidence_assembler.assemble(
                    results,
                    plan=plan,
                    route=route,
                )
            )
            budget = self._adaptive_context_budget(
                route,
                len(plan.needs),
                plan.intent,
            )
            source_budget = self._adaptive_source_budget(
                route,
                budget,
                len(results),
            )
            budgeted_build = getattr(self._context_builder, "build_with_budget", None)
            if callable(budgeted_build):
                focus_terms = tuple(
                    dict.fromkeys(
                        term
                        for need in plan.needs
                        for term in need.keywords
                    )
                )
                context = budgeted_build(
                    results,
                    max_context_chars=budget,
                    focus_terms=focus_terms,
                    max_source_chars=source_budget,
                )
            else:
                context = self._context_builder.build(results)
        final_coverage = adaptive.coverage if adaptive is not None else ()
        if adaptive is not None:
            final_sources = {source.chunk_id: source for source in context.sources}
            final_results = [
                SearchResult(
                    replace(
                        result.chunk,
                        text=(
                            final_sources[result.chunk.chunk_id].prompt_text
                            if final_sources[result.chunk.chunk_id].prompt_text is not None
                            else final_sources[result.chunk.chunk_id].text
                        ),
                    ),
                    result.score,
                )
                for result in results
                if result.chunk.chunk_id in final_sources
            ]
            coverage_for_results = getattr(
                self._retriever,
                "coverage_for_results",
                None,
            )
            if callable(coverage_for_results):
                final_coverage = tuple(coverage_for_results(plan, final_results))
                trace.information_need_status = {
                    item.need.key: item.status.value for item in final_coverage
                }
                trace.information_need_coverage = (
                    sum(
                        item.status is EvidenceSupportStatus.SUPPORTED
                        for item in final_coverage
                    )
                    / len(final_coverage)
                    if final_coverage
                    else 0.0
                )
        exact_coverage = tuple(
            item
            for item in final_coverage
            if item.need.kind in {NeedKind.EXACT_FIELD, NeedKind.PROCUREMENT}
        )
        if exact_coverage and not any(
            item.status is EvidenceSupportStatus.SUPPORTED
            for item in exact_coverage
        ):
            context = EvidenceContext((), "", 0, False)
        with trace.measure("prompt_construction"):
            planned_prompt = getattr(self._prompt_builder, "build_planned", None)
            if callable(planned_prompt) and adaptive is not None:
                messages = planned_prompt(
                    normalized_question,
                    context,
                    plan=plan,
                    coverage=final_coverage,
                    route=adaptive.route.value,
                )
            else:
                messages = self._prompt_builder.build(normalized_question, context)
        all_sources = tuple(_citation_from_source(source) for source in context.sources)

        trace.final_evidence_count = len(context.sources)
        trace.source_document_count = len(
            {source.source_path for source in context.sources}
        )
        trace.final_context_characters = context.total_characters
        trace.estimated_context_tokens = (context.total_characters + 3) // 4

        if not context.sources:
            trace.answer_characters = len(INSUFFICIENT_EVIDENCE_ANSWER)
            trace.answer_quality_flags.extend(("ABSTENTION_PASS", "DIRECT_ANSWER_PASS"))
            trace.add_stage_seconds("total_request", time.perf_counter() - request_started)
            return AnswerResult(
                question=normalized_question,
                answer=INSUFFICIENT_EVIDENCE_ANSWER,
                citations=(),
                all_sources=(),
                unknown_citation_labels=(),
                model_name=self._chat_model.model_name,
                evidence_truncated=context.truncated,
                evidence_context=context,
                retrieval_diagnostics=retrieval_diagnostics,
                diagnostics=trace.finalize(),
            )

        response = self._chat(messages, route, trace)
        answer = self._entity_normalizer.sanitize_answer(response.content)
        if getattr(response, "done_reason", None) == "length":
            trace.answer_quality_flags.append("GENERATION_TRUNCATION_FAILURE")
        if is_file_redirection_answer(answer):
            repair_messages = [
                *messages,
                ChatMessage("assistant", answer),
                ChatMessage(
                    "user",
                    "Answer the question itself from the supplied evidence now. "
                    "Do not redirect me to a file or document. Preserve valid [S#] "
                    "citations. Use at most 140 words and finish cleanly.",
                ),
            ]
            response = self._chat(
                repair_messages,
                route,
                trace,
                num_predict=min(self._generation_budgets[route], 192),
            )
            answer = self._entity_normalizer.sanitize_answer(response.content)
        coverage_result: CoverageRepairResult | None = None
        if self._coverage_enforcer is not None:
            with trace.measure("coverage_enforcement"):
                coverage_result = self._coverage_enforcer.enforce(
                    question=normalized_question,
                    draft_answer=answer,
                    plan=plan,
                    coverage=final_coverage,
                    context=context,
                )
            answer = coverage_result.final_answer
        used_labels = extract_citation_labels(answer)
        sources_by_label = {source.label: source for source in all_sources}
        citations = tuple(
            sources_by_label[label]
            for label in used_labels
            if label in sources_by_label
        )
        unknown = tuple(label for label in used_labels if label not in sources_by_label)
        trace.answer_characters = len(answer)
        trace.answer_quality_flags.extend(answer_artifact_flags(answer))
        if citations and not unknown:
            trace.answer_quality_flags.append("CITATION_SUPPORT_PASS")
        if adaptive is not None:
            statuses = [item.status for item in final_coverage]
            if any(status is not EvidenceSupportStatus.SUPPORTED for status in statuses):
                trace.answer_quality_flags.append("INCOMPLETE_MULTI_PART")
            if (
                any(status is EvidenceSupportStatus.SUPPORTED for status in statuses)
                and any(status is EvidenceSupportStatus.UNSUPPORTED for status in statuses)
            ):
                trace.answer_quality_flags.append("SUPPORTED_PARTIAL_ANSWER")
        trace.add_stage_seconds("total_request", time.perf_counter() - request_started)
        return AnswerResult(
            question=normalized_question,
            answer=answer,
            citations=citations,
            all_sources=all_sources,
            unknown_citation_labels=unknown,
            model_name=response.model_name,
            evidence_truncated=context.truncated,
            evidence_context=context,
            retrieval_diagnostics=retrieval_diagnostics,
            diagnostics=trace.finalize(),
            coverage_enforcement=coverage_result,
        )

    def _adaptive_context_budget(
        self,
        route: QueryRoute,
        need_count: int,
        intent: object | None = None,
    ) -> int:
        """Scale context to actual information needs without exceeding config."""

        configured = self._context_budgets[route]
        if route is QueryRoute.FAST:
            return configured
        per_need = 240 if route is QueryRoute.STANDARD else 220
        if route is QueryRoute.STANDARD:
            floor = 2_400
        elif getattr(intent, "value", intent) == "comparison":
            floor = 3_200
        else:
            floor = 2_800
        return min(configured, floor + max(1, need_count) * per_need)

    def _adaptive_source_budget(
        self,
        route: QueryRoute,
        context_budget: int,
        evidence_count: int,
    ) -> int:
        configured = self._source_budgets[route]
        if evidence_count <= 1:
            return configured
        fair_share = max(160, context_budget // evidence_count - 220)
        return min(configured, fair_share)

    def _chat(
        self,
        messages: Sequence[ChatMessage],
        route: QueryRoute,
        trace: LatencyTrace,
        *,
        num_predict: int | None = None,
    ) -> object:
        trace.generation_passes += 1
        route_chat = getattr(self._chat_model, "chat_with_options", None)
        with trace.measure("ollama_request"):
            if callable(route_chat):
                response = route_chat(
                    messages,
                    num_predict=num_predict or self._generation_budgets[route],
                )
            else:
                response = self._chat_model.chat(messages)
        trace.record_ollama(response)
        return response


def extract_citation_labels(answer: str) -> tuple[str, ...]:
    """Extract individual ``[S1]``-style labels in first-use order."""

    return tuple(dict.fromkeys(CITATION_LABEL_RE.findall(answer)))


def is_insufficient_evidence_answer(answer: str) -> bool:
    """Conservatively identify clear insufficiency language encouraged by the prompt."""

    normalized = " ".join(answer.casefold().split())
    return any(
        indicator in normalized
        for indicator in INSUFFICIENT_EVIDENCE_INDICATORS
    )


def render_sources(result: AnswerResult) -> str:
    """Render only application-owned metadata in deterministic label order."""

    if result.citations:
        lines = ["Sources:"]
        lines.extend(_render_citation(citation) for citation in result.citations)
        return "\n".join(lines)

    if not result.all_sources:
        return "Sources:\n(none)"

    lines = ["Evidence supplied:"]
    lines.extend(_render_citation(source) for source in result.all_sources)
    return "\n".join(lines)


def _citation_from_source(source: EvidenceSource) -> SourceCitation:
    return SourceCitation(
        label=source.label,
        source_path=source.source_path,
        heading_path=source.heading_path,
        start_line=source.start_line,
        end_line=source.end_line,
        chunk_id=source.chunk_id,
    )


def _render_citation(citation: SourceCitation) -> str:
    parts = [
        f"[{citation.label}] {_normalize_source_path(citation.source_path)}",
    ]
    heading = " > ".join(part for part in citation.heading_path if part.strip())
    if heading:
        parts.append(heading)
    line_label = (
        f"line {citation.start_line}"
        if citation.start_line == citation.end_line
        else f"lines {citation.start_line}-{citation.end_line}"
    )
    parts.append(line_label)
    return " — ".join(parts)


def _normalize_source_path(value: str) -> str:
    normalized = value.strip().replace("\\", "/")
    if not normalized:
        return ""
    normalized = posixpath.normpath(normalized)
    return "" if normalized == "." else normalized
