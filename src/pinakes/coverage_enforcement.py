"""Post-generation verification and bounded repair of required need coverage.

This module deliberately consumes the existing query plan and per-need evidence
bindings.  It does not retrieve evidence, reinterpret the question, or generate
an answer from scratch.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass
from typing import Mapping, Sequence

from pinakes.adaptive_retrieval import EvidenceSupportStatus, NeedCoverage
from pinakes.canonical_facts import CanonicalFactInterpreter
from pinakes.context import EvidenceSource
from pinakes.context import EvidenceContext
from pinakes.llm import ChatModel, ChatResponse
from pinakes.prompting import ChatMessage
from pinakes.query_planning import InformationNeed, NeedKind, QueryPlan, query_terms


_CITATION_RE = re.compile(r"\[(S\d+)\]")
_GROUPED_CITATION_RE = re.compile(r"\[S\d+\s*[,;]\s*S\d+")


class CoverageEnforcementError(RuntimeError):
    """Raised when a bounded verifier or repair response is unsafe."""


@dataclass(frozen=True)
class NeedEvidenceBinding:
    """One required query-plan need and its already-selected evidence support."""

    need: InformationNeed
    required: bool
    supported: bool
    sources: tuple[EvidenceSource, ...]
    support_reason: str
    obligation_id: str | None = None
    obligation_text: str | None = None

    @property
    def supporting_labels(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(source.label for source in self.sources))

    @property
    def binding_id(self) -> str:
        return self.obligation_id or self.need.key


@dataclass(frozen=True)
class NeedCoverageDiagnostic:
    """Auditable answer-coverage decision for one information need."""

    need_id: str
    need_kind: str
    required: bool
    supported: bool
    supporting_sources: tuple[str, ...]
    covered_in_answer: bool
    coverage_confidence: float
    coverage_reason: str
    answer_excerpt: str | None
    missing_supported_facets: tuple[str, ...]
    repair_eligible: bool

    def to_dict(self) -> dict[str, object]:
        payload = asdict(self)
        payload["supporting_sources"] = list(self.supporting_sources)
        payload["missing_supported_facets"] = list(self.missing_supported_facets)
        return payload


@dataclass(frozen=True)
class VerificationResult:
    """One verifier pass plus its measured model cost."""

    diagnostics: tuple[NeedCoverageDiagnostic, ...]
    wall_latency_seconds: float
    model_metrics: Mapping[str, object] | None
    raw_model_output: str | None

    @property
    def covered_supported_required(self) -> int:
        return sum(
            item.required and item.supported and item.covered_in_answer
            for item in self.diagnostics
        )

    @property
    def supported_required(self) -> int:
        return sum(item.required and item.supported for item in self.diagnostics)

    @property
    def coverage(self) -> float:
        denominator = self.supported_required
        return self.covered_supported_required / denominator if denominator else 1.0

    def to_dict(self) -> dict[str, object]:
        return {
            "diagnostics": [item.to_dict() for item in self.diagnostics],
            "covered_supported_required": self.covered_supported_required,
            "supported_required": self.supported_required,
            "coverage": self.coverage,
            "wall_latency_seconds": self.wall_latency_seconds,
            "model_metrics": dict(self.model_metrics or {}),
            "raw_model_output": self.raw_model_output,
        }


@dataclass(frozen=True)
class CoverageRepairResult:
    """Draft-preserving result of optional bounded coverage repair."""

    draft_answer: str
    final_answer: str
    before: VerificationResult
    after: VerificationResult
    repair_triggered: bool
    repaired_need_ids: tuple[str, ...]
    repair_addition: str | None
    repair_wall_latency_seconds: float
    repair_model_metrics: Mapping[str, object] | None
    raw_repair_output: str | None

    @property
    def total_intervention_latency_seconds(self) -> float:
        return (
            self.before.wall_latency_seconds
            + self.repair_wall_latency_seconds
            + (
                self.after.wall_latency_seconds
                if self.repair_triggered
                else 0.0
            )
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "draft_answer": self.draft_answer,
            "final_answer": self.final_answer,
            "coverage_before": self.before.to_dict(),
            "coverage_after": self.after.to_dict(),
            "repair_triggered": self.repair_triggered,
            "repaired_need_ids": list(self.repaired_need_ids),
            "repair_addition": self.repair_addition,
            "repair_wall_latency_seconds": self.repair_wall_latency_seconds,
            "repair_model_metrics": dict(self.repair_model_metrics or {}),
            "raw_repair_output": self.raw_repair_output,
            "total_intervention_latency_seconds": (
                self.total_intervention_latency_seconds
            ),
        }


class NeedCoverageVerifier:
    """Use structured eligibility and a bounded semantic coverage judgment."""

    def __init__(self, model: ChatModel) -> None:
        self._model = model

    def verify(
        self,
        *,
        question: str,
        answer: str,
        bindings: Sequence[NeedEvidenceBinding],
    ) -> VerificationResult:
        if not question.strip() or not answer.strip():
            raise ValueError("question and answer must be non-empty")
        eligible = tuple(
            binding
            for binding in bindings
            if binding.required and binding.supported
        )
        unsupported = tuple(binding for binding in bindings if binding not in eligible)
        if not eligible:
            diagnostics = tuple(_unsupported_diagnostic(item) for item in bindings)
            return VerificationResult(diagnostics, 0.0, None, None)

        diagnostics: list[NeedCoverageDiagnostic] = []
        elapsed = 0.0
        response_metrics: list[dict[str, object]] = []
        raw_outputs: list[str] = []
        for binding in bindings:
            if binding in unsupported:
                diagnostics.append(_unsupported_diagnostic(binding))
                continue
            messages = _verification_messages(question, answer, (binding,))
            started = time.perf_counter()
            response = self._model.chat(messages)
            elapsed += time.perf_counter() - started
            response_metrics.append(_response_metrics(response))
            raw_outputs.append(response.content)
            payload = _json_object(response.content, "coverage verifier")
            raw_needs = payload.get("needs")
            if not isinstance(raw_needs, list):
                raise CoverageEnforcementError("Coverage verifier response lacks 'needs'")
            raw = next(
                (
                    item
                    for item in raw_needs
                    if isinstance(item, dict)
                    and item.get("need_id") == binding.binding_id
                ),
                None,
            )
            if raw is None:
                raise CoverageEnforcementError(
                    f"Coverage verifier omitted required need {binding.binding_id!r}"
                )
            covered = raw.get("covered")
            confidence = raw.get("confidence")
            reason = raw.get("reason")
            excerpt = raw.get("answer_excerpt")
            missing_facets = raw.get("missing_supported_facets", [])
            if not isinstance(covered, bool):
                raise CoverageEnforcementError("Coverage decision must be boolean")
            if not isinstance(confidence, (int, float)) or isinstance(confidence, bool):
                raise CoverageEnforcementError("Coverage confidence must be numeric")
            if not isinstance(reason, str) or not reason.strip():
                raise CoverageEnforcementError("Coverage reason must be non-empty")
            if not isinstance(missing_facets, list) or not all(
                isinstance(item, str) and item.strip() for item in missing_facets
            ):
                raise CoverageEnforcementError(
                    "missing_supported_facets must contain only non-empty strings"
                )
            if not covered and not missing_facets:
                raise CoverageEnforcementError(
                    "An uncovered need must identify a supported missing facet"
                )
            diagnostics.append(
                NeedCoverageDiagnostic(
                    need_id=binding.binding_id,
                    need_kind=binding.need.kind.value,
                    required=binding.required,
                    supported=binding.supported,
                    supporting_sources=binding.supporting_labels,
                    covered_in_answer=covered,
                    coverage_confidence=max(0.0, min(1.0, float(confidence))),
                    coverage_reason=reason.strip(),
                    answer_excerpt=(
                        excerpt.strip() if isinstance(excerpt, str) and excerpt.strip() else None
                    ),
                    missing_supported_facets=tuple(
                        item.strip() for item in missing_facets
                    ),
                    repair_eligible=not covered,
                )
            )
        return VerificationResult(
            tuple(diagnostics),
            elapsed,
            {"calls": response_metrics},
            json.dumps(raw_outputs, ensure_ascii=False),
        )


class BoundedCoverageRepairer:
    """Append only missing supported facts, preserving the original draft verbatim."""

    def __init__(self, model: ChatModel, verifier: NeedCoverageVerifier) -> None:
        self._model = model
        self._verifier = verifier

    def enforce(
        self,
        *,
        question: str,
        draft_answer: str,
        bindings: Sequence[NeedEvidenceBinding],
    ) -> CoverageRepairResult:
        before = self._verifier.verify(
            question=question, answer=draft_answer, bindings=bindings
        )
        missing_ids = tuple(
            item.need_id for item in before.diagnostics if item.repair_eligible
        )
        if not missing_ids:
            return CoverageRepairResult(
                draft_answer=draft_answer,
                final_answer=draft_answer,
                before=before,
                after=before,
                repair_triggered=False,
                repaired_need_ids=(),
                repair_addition=None,
                repair_wall_latency_seconds=0.0,
                repair_model_metrics=None,
                raw_repair_output=None,
            )

        diagnostics_by_id = {item.need_id: item for item in before.diagnostics}
        missing = tuple(
            _narrow_repair_binding(binding, diagnostics_by_id[binding.binding_id])
            for binding in bindings
            if binding.binding_id in missing_ids
        )
        messages = _repair_messages(question, draft_answer, missing)
        started = time.perf_counter()
        response = self._model.chat(messages)
        elapsed = time.perf_counter() - started
        payload = _json_object(response.content, "coverage repair")
        addition = payload.get("addition")
        citations = payload.get("need_citations")
        if not isinstance(addition, str) or not addition.strip():
            raise CoverageEnforcementError("Coverage repair returned no addition")
        if not isinstance(citations, dict):
            raise CoverageEnforcementError("Coverage repair lacks need_citations")
        addition = addition.strip()
        if _GROUPED_CITATION_RE.search(addition):
            raise CoverageEnforcementError("Coverage repair used a grouped citation")
        valid_labels = {
            source.label for binding in missing for source in binding.sources
        }
        used_labels = set(_CITATION_RE.findall(addition))
        if not used_labels or not used_labels <= valid_labels:
            raise CoverageEnforcementError(
                "Coverage repair used missing or out-of-bound citation labels"
            )
        for binding in missing:
            raw_labels = citations.get(binding.binding_id)
            if raw_labels is None and sum(
                item.need.key == binding.need.key for item in missing
            ) == 1:
                raw_labels = citations.get(binding.need.key)
            if raw_labels is None and len(missing) == 1:
                raw_labels = citations.get("need_id")
            if not isinstance(raw_labels, list) or not raw_labels:
                raise CoverageEnforcementError(
                    f"Coverage repair did not bind citations to {binding.binding_id!r}"
                )
            declared = {label for label in raw_labels if isinstance(label, str)}
            if not declared or not declared <= set(binding.supporting_labels):
                raise CoverageEnforcementError(
                    f"Coverage repair citation escaped need {binding.binding_id!r}"
                )
            if not declared <= used_labels:
                raise CoverageEnforcementError("Declared repair citation is absent")

        final_answer = draft_answer + "\n\n" + addition
        after = self._verifier.verify(
            question=question, answer=final_answer, bindings=bindings
        )
        return CoverageRepairResult(
            draft_answer=draft_answer,
            final_answer=final_answer,
            before=before,
            after=after,
            repair_triggered=True,
            repaired_need_ids=missing_ids,
            repair_addition=addition,
            repair_wall_latency_seconds=elapsed,
            repair_model_metrics=_response_metrics(response),
            raw_repair_output=response.content,
        )


class ProductionCoverageEnforcer:
    """Adapt production planning/evidence state to bounded Sprint 21 repair."""

    def __init__(self, repairer: BoundedCoverageRepairer) -> None:
        self._repairer = repairer

    def enforce(
        self,
        *,
        question: str,
        draft_answer: str,
        plan: QueryPlan,
        coverage: Sequence[NeedCoverage],
        context: EvidenceContext,
    ) -> CoverageRepairResult:
        return self._repairer.enforce(
            question=question,
            draft_answer=draft_answer,
            bindings=production_need_bindings(
                plan=plan,
                coverage=coverage,
                context=context,
            ),
        )


def production_need_bindings(
    *,
    plan: QueryPlan,
    coverage: Sequence[NeedCoverage],
    context: EvidenceContext,
) -> tuple[NeedEvidenceBinding, ...]:
    """Bind required needs only to authoritative, final selected evidence.

    ``NeedCoverage`` is computed by the retrieval layer after context budgeting,
    so its SUPPORTED state already carries the established support threshold.
    Exact fields additionally require an explicit canonical field match; nearby
    identifiers can never make an exact-field request repair eligible.
    """

    coverage_by_key = {item.need.key: item for item in coverage}
    source_by_chunk = {source.chunk_id: source for source in context.sources}
    canonical = CanonicalFactInterpreter().interpret(context)
    bindings: list[NeedEvidenceBinding] = []
    for need in plan.needs:
        item = coverage_by_key.get(need.key)
        sources = tuple(
            source_by_chunk[chunk_id]
            for chunk_id in (item.chunk_ids if item is not None else ())
            if chunk_id in source_by_chunk
        )
        threshold_supported = (
            item is not None
            and item.status is EvidenceSupportStatus.SUPPORTED
            and bool(sources)
        )
        if need.kind is NeedKind.EXACT_FIELD:
            requested = need.key.removeprefix("exact_").replace("_", "").casefold()
            matching_labels = {
                fact.source_label
                for fact in canonical
                if re.sub(r"[^a-z0-9]", "", fact.field.casefold()) == requested
            }
            sources = tuple(
                source for source in sources if source.label in matching_labels
            )
            supported = threshold_supported and bool(sources)
            reason = (
                "The final selected evidence has authoritative retrieval support and "
                "an explicit canonical field matching the requested exact field."
                if supported
                else "No explicit canonical field in authoritative supported evidence "
                "matches the requested exact field; nearby identifiers are not substitutes."
            )
        else:
            supported = threshold_supported
            reason = (
                "The retrieval layer marks this need supported at the established "
                "threshold in the final selected evidence."
                if supported
                else "The retrieval layer does not mark this need supported in the "
                "final selected evidence."
            )
        bindings.append(
            NeedEvidenceBinding(
                need=need,
                required=need.critical,
                supported=supported,
                sources=sources if supported else (),
                support_reason=reason,
                obligation_id=need.key,
                obligation_text=need.query,
            )
        )
    return tuple(bindings)


def _unsupported_diagnostic(binding: NeedEvidenceBinding) -> NeedCoverageDiagnostic:
    reason = (
        binding.support_reason
        if binding.required and not binding.supported
        else "Need is not required and is therefore outside repair scope."
    )
    return NeedCoverageDiagnostic(
        need_id=binding.binding_id,
        need_kind=binding.need.kind.value,
        required=binding.required,
        supported=binding.supported,
        supporting_sources=binding.supporting_labels,
        covered_in_answer=False,
        coverage_confidence=1.0,
        coverage_reason=reason,
        answer_excerpt=None,
        missing_supported_facets=(),
        repair_eligible=False,
    )


def _narrow_repair_binding(
    binding: NeedEvidenceBinding,
    diagnostic: NeedCoverageDiagnostic,
) -> NeedEvidenceBinding:
    """Keep only sources with the strongest overlap to verified missing facets."""

    terms = {
        term
        for facet in diagnostic.missing_supported_facets
        for term in re.findall(r"[a-z0-9]+", facet.casefold())
        if len(term) >= 4
    }
    if not terms or len(binding.sources) <= 1:
        return binding
    scored = []
    for source in binding.sources:
        text = (source.prompt_text or source.text).casefold()
        score = sum(term in text for term in terms)
        scored.append((score, source))
    best = max(score for score, _ in scored)
    if best <= 0:
        return binding
    sources = tuple(source for score, source in scored if score == best)
    return NeedEvidenceBinding(
        need=binding.need,
        required=binding.required,
        supported=binding.supported,
        sources=sources,
        support_reason=(
            binding.support_reason
            + " Repair evidence narrowed to sources with strongest overlap to the "
            "semantically verified missing facets."
        ),
        obligation_id=binding.obligation_id,
        obligation_text=binding.obligation_text,
    )


def _verification_messages(
    question: str,
    answer: str,
    bindings: Sequence[NeedEvidenceBinding],
) -> list[ChatMessage]:
    needs = [_binding_payload(binding, answer=answer) for binding in bindings]
    return [
        ChatMessage(
            "system",
            "You are a bounded answer-coverage auditor, not an answer generator. "
            "Judge semantic coverage, not literal keyword equality. For every need, "
            "decide whether the answer materially states every distinct facet named by "
            "the need specification when that facet is explicit in bounded evidence. "
            "A broad neighboring statement does not cover a narrower distinct facet. "
            "Candidate focus gaps are lexical signals only: accept synonymous wording, "
            "but explicitly resolve every candidate. Do not require optional facts "
            "outside the need specification. Preserve "
            "entity, role, and temporal distinctions. Return JSON only.",
        ),
        ChatMessage(
            "user",
            "Question:\n"
            + question
            + "\n\nDraft answer:\n"
            + answer
            + "\n\nRequired supported needs:\n"
            + json.dumps(needs, ensure_ascii=False, indent=2)
            + "\n\nReturn exactly: {\"needs\":[{\"need_id\":str,"
            "\"covered\":bool,\"confidence\":number from 0 to 1,"
            "\"reason\":str,\"answer_excerpt\":str or null,"
            "\"missing_supported_facets\":[str]}]}",
        ),
    ]


def _repair_messages(
    question: str,
    draft_answer: str,
    bindings: Sequence[NeedEvidenceBinding],
) -> list[ChatMessage]:
    needs = [_binding_payload(binding) for binding in bindings]
    citation_shape = {binding.binding_id: ["S#"] for binding in bindings}
    response_shape = {
        "addition": "<minimal cited sentence or sentences>",
        "need_citations": citation_shape,
    }
    return [
        ChatMessage(
            "system",
            "You perform bounded coverage repair. Do not rewrite, summarize, or repeat "
            "the existing answer. Produce only the minimal sentence or sentences that "
            "add the missing supported information. Use only the supplied evidence. "
            "Preserve entity and temporal scope. Every new factual claim needs an "
            "individual citation marker such as [S1][S2], never [S1, S2]. Return JSON "
            "only and do not introduce any other fact.",
        ),
        ChatMessage(
            "user",
            "Question:\n"
            + question
            + "\n\nExisting answer (preserve verbatim; do not return it):\n"
            + draft_answer
            + "\n\nMissing supported needs and their only permitted evidence:\n"
            + json.dumps(needs, ensure_ascii=False, indent=2)
            + "\n\nReturn exactly this JSON object shape, replacing only the angle-"
            "bracket placeholder and S# values while preserving the exact obligation "
            "keys: "
            + json.dumps(response_shape, ensure_ascii=False),
        ),
    ]


def _binding_payload(
    binding: NeedEvidenceBinding,
    *,
    answer: str | None = None,
) -> dict[str, object]:
    focus_concepts = (
        query_terms(binding.obligation_text)
        if binding.obligation_text is not None
        else binding.need.focus_keywords
    )
    payload = {
        "need_id": binding.binding_id,
        "kind": binding.need.kind.value,
        "parent_need_id": binding.need.key,
        "specification": binding.obligation_text or binding.need.query,
        "focus_concepts": list(focus_concepts),
        "support_reason": binding.support_reason,
        "evidence": [
            {
                "label": source.label,
                "entity": source.entity_name or source.title,
                "source_path": source.source_path,
                "text": source.prompt_text or source.text,
            }
            for source in binding.sources
        ],
    }
    if answer is not None:
        evidence_text = " ".join(
            source.prompt_text or source.text for source in binding.sources
        ).casefold()
        answer_text = answer.casefold()
        payload["candidate_focus_gaps"] = [
            concept
            for concept in focus_concepts
            if len(concept.strip()) >= 4
            and concept.casefold() in evidence_text
            and concept.casefold() not in answer_text
        ]
    return payload


def _json_object(content: str, label: str) -> dict[str, object]:
    text = content.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise CoverageEnforcementError(f"{label} returned invalid JSON") from exc
    if not isinstance(payload, dict):
        raise CoverageEnforcementError(f"{label} must return a JSON object")
    return payload


def _response_metrics(response: ChatResponse) -> dict[str, object]:
    return {
        "model": response.model_name,
        "done_reason": response.done_reason,
        "prompt_tokens": response.prompt_eval_count,
        "output_tokens": response.eval_count,
        "total_duration_ns": response.total_duration,
        "load_duration_ns": response.load_duration,
        "prompt_eval_duration_ns": response.prompt_eval_duration,
        "eval_duration_ns": response.eval_duration,
        "thinking_output_present": response.thinking_output_present,
    }


__all__ = [
    "BoundedCoverageRepairer",
    "CoverageEnforcementError",
    "CoverageRepairResult",
    "NeedCoverageDiagnostic",
    "NeedCoverageVerifier",
    "NeedEvidenceBinding",
    "ProductionCoverageEnforcer",
    "VerificationResult",
    "production_need_bindings",
]
