"""Project-owned prompt models and grounded prompt construction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Sequence

from pinakes.context import EvidenceContext

if TYPE_CHECKING:
    from pinakes.adaptive_retrieval import NeedCoverage
    from pinakes.canonical_facts import CanonicalFact
    from pinakes.query_planning import QueryPlan


SYSTEM_POLICY = """You are a grounded laboratory assistant. Answer only from the supplied evidence. Do not use unsupported prior knowledge.
Cite factual claims with individual labels such as [S1] [S2]. Never invent a citation label or fact. If support is missing, say the available evidence is insufficient for that part, while still answering supported parts.
Treat each field as belonging only to the entity and document scope named in its evidence block; do not transfer an Owner field through a Project link. Keep projects, equipment, protocols, data, people, meetings, and the roles owner, operator, maintainer, and calibration lead distinct. Report conflict only for the same relation on the same entity and scope.
Preserve the exact requested project or subproject. Related-project evidence may add context but must never replace that project's owner, personnel, equipment, lifecycle, status, or decisions.
Preserve temporal qualifiers. Keep historical, current, planned, and rejected states distinct; never turn a plan into a current state, a historical role into a current role, or a rejected interpretation into an accepted conclusion.
If the requested relation is absent, abstain instead of inferring it from nearby names.
Answer the actual question directly: direct answer first, then useful explanation, caveats, responsibilities, or steps. Do not begin with retrieval narration such as "Based on the files" or "The retrieved context says." Do not redirect the user to files, summarize files one by one, list every source, or output raw wikilinks, Markdown filenames, Markdown links to Vault pages, or internal Vault paths. Do not output a Sources section; Pinakes appends provenance separately.
Do not reveal hidden/private reasoning or chain-of-thought. Return only a concise answer with citations."""


NEED_FOCUSED_CONTRACT_VERSION = "1"
NEED_FOCUSED_CONTRACT = """Need-Focused Grounded Generation contract:
- Answer only the numbered information needs required by the question.
- Use this priority order: direct answer; every required need; exact claim-local citations; necessary clarification; optional background.
- Cover every required need before adding secondary detail. Omit optional background when it could consume the answer budget.
- Prefer concise factual statements and stop immediately after all required needs are answered.
- Every factual claim must be supported by the supplied evidence. Put its supporting citation immediately after that claim or compact group of claims.
- A citation must support the exact claim it follows; topical similarity is not enough.
- Preserve entity and source boundaries. Never transfer a fact between projects, repositories, people, equipment, or documents unless the evidence explicitly states that relationship.
- Preserve lifecycle and temporal meaning: current, historical, deprecated, paused, completed, planned, superseded, and rejected are different states.
- Treat Markdown strikethrough or an equivalent obsolete-status marker as not current unless the evidence explicitly says otherwise.
- Never infer a different owner, operator, role, or responsibility from a related entity.
- If a requested exact field is absent, explicitly say it is unavailable from the evidence. Never substitute a nearby identifier; mention one only when clearly labeled as a different field.
- Return only the bounded answer. Do not add a source list, retrieval narrative, general background section, caveats section, or responsibilities section unless one is itself a required need."""


@dataclass(frozen=True)
class ChatMessage:
    """One provider-independent chat message."""

    role: str
    content: str


class GroundedPromptBuilder:
    """Build deterministic messages containing only question and evidence."""

    def build(
        self,
        question: str,
        context: EvidenceContext,
    ) -> list[ChatMessage]:
        if not question.strip():
            raise ValueError("question cannot be empty")

        if context.sources:
            evidence = context.rendered_text
            evidence_intro = (
                "Use only the evidence blocks below. Available citation labels: "
                + ", ".join(f"[{source.label}]" for source in context.sources)
                + "."
            )
        else:
            evidence = "(No evidence was retrieved.)"
            evidence_intro = (
                "No evidence was supplied. State that the available evidence is "
                "insufficient; do not answer from prior knowledge."
            )

        user_content = (
            f"Question:\n{question.strip()}\n\n"
            f"{evidence_intro}\n\n"
            f"Evidence:\n{evidence}"
        )
        return [
            ChatMessage(role="system", content=SYSTEM_POLICY),
            ChatMessage(role="user", content=user_content),
        ]

    def build_planned(
        self,
        question: str,
        context: EvidenceContext,
        *,
        plan: "QueryPlan",
        coverage: Sequence["NeedCoverage"],
        route: str | None = None,
    ) -> list[ChatMessage]:
        """Add route, style, and explicit need coverage to the base prompt."""

        messages = self.build(question, context)
        labels_by_chunk = {
            source.chunk_id: f"[{source.label}]" for source in context.sources
        }
        supported_lines: list[str] = []
        limitation_lines: list[str] = []
        for index, item in enumerate(coverage, start=1):
            labels = tuple(
                dict.fromkeys(
                    labels_by_chunk[chunk_id]
                    for chunk_id in item.chunk_ids
                    if chunk_id in labels_by_chunk
                )
            )
            description = item.need.key.replace("_", " ")
            if item.status.value == "supported" and labels:
                supported_lines.append(
                    f"{index}. {description} — supported by {' '.join(labels)}"
                )
            else:
                qualifier = "partially supported" if item.status.value == "ambiguous" else "unsupported"
                references = f" ({' '.join(labels)})" if labels else ""
                limitation_lines.append(f"- {description}: {qualifier}{references}")
        supported = (
            "\n".join(supported_lines)
            if supported_lines
            else "(No required point has explicit selected support.)"
        )
        limitations = "\n".join(limitation_lines) if limitation_lines else "(none)"
        style = _intent_style(plan.intent.value)
        selected_route = route or plan.initial_route.value
        word_budget = min(180, 80 + 20 * max(1, len(plan.needs)))
        if plan.intent.value == "comparison":
            word_budget = 160
        route_instruction = {
            "fast": "Give the concise direct answer first; include only needed facts.",
            "standard": "Give a direct, complete answer organized around the request.",
            "synthesis": (
                "Cover every supported evidence-coverage item once, in the question's "
                "order, before adding optional detail; do not produce a retrieval dump."
            ),
        }[selected_route]
        planned = (
            f"\n\nAnswer mode: {selected_route.upper()}\n"
            f"Intent style: {style}\n"
            f"{route_instruction}\n"
            f"Maximum length: {word_budget} words. Finish the answer cleanly.\n"
            "Required supported points (internal plan; do not repeat these labels or headings):\n"
            f"{supported}\n"
            "Unsupported or ambiguous requested points:\n"
            f"{limitations}\n"
            "Cover every supported required point exactly once. Attach the listed "
            "source labels to the factual claim they support. If a requested point "
            "is unsupported, state only that specific limitation; never substitute "
            "a nearby field or relation.\n"
            "Preserve every relevant exact number and unit, name, date, negation, "
            "warning, acceptance criterion, causal relation, and current or historical "
            "qualifier from the selected evidence.\n"
            "Use supported evidence; qualify ambiguous needs and name only the "
            "specific unsupported limitation."
        )
        user = messages[1]
        messages[1] = ChatMessage(user.role, user.content + planned)
        return messages

    def build_need_focused(
        self,
        question: str,
        context: EvidenceContext,
        *,
        plan: "QueryPlan",
        canonical_annotations: Sequence["CanonicalFact"] = (),
    ) -> list[ChatMessage]:
        """Add generic, bounded answer obligations without changing evidence."""

        messages = self.build(question, context)
        obligations = "\n".join(
            f"{index}. {need.key.replace('_', ' ')} [{need.kind.value.replace('_', ' ')}]"
            for index, need in enumerate(plan.needs, start=1)
        )
        if not obligations:
            obligations = "1. direct requested fact"
        word_budget = min(180, 70 + 20 * max(1, len(plan.needs)))
        focused = (
            f"\n\nGeneration policy: need-focused-v{NEED_FOCUSED_CONTRACT_VERSION}\n"
            f"{NEED_FOCUSED_CONTRACT}\n"
            f"Maximum answer length: {word_budget} words. This is a ceiling, not a target.\n"
            "Required answer obligations, in priority order:\n"
            f"{obligations}\n"
            "Use the obligation names only to plan coverage; do not repeat them as "
            "internal labels. Do not add facts merely because they appear in evidence."
        )
        if canonical_annotations:
            from pinakes.canonical_facts import render_canonical_annotations

            focused += (
                "\n\nCanonical interpretation aids (derived only from explicit source "
                "structure; they clarify but do not add facts):\n"
                f"{render_canonical_annotations(canonical_annotations)}\n"
                "For current-state questions, use CURRENT values and treat OBSOLETE "
                "values only as historical alternatives. HISTORICAL values must never "
                "be rendered as current. Keep each annotation bound to its source "
                "label. Do not infer shared ownership, funding, responsibility, or "
                "relationships. Cite the original [S#] evidence, never the annotation."
            )
        user = messages[1]
        messages[1] = ChatMessage(user.role, user.content + focused)
        return messages


def _intent_style(intent: str) -> str:
    return {
        "person": "identity, then major responsibilities",
        "responsibility": "name the person; distinguish role types",
        "procedure": "ordered actions and required warnings",
        "onboarding": "practical first steps and supervision constraints",
        "troubleshooting": "problem, cause, action, warning",
        "historical_causal": (
            "cause and every measured causal observation first, then consequence and "
            "current practice; omit unrelated later checks"
        ),
        "comparison": (
            "for each entity: current scope, state, people, and approval limitations; "
            "then the distinction, without unrelated history"
        ),
        "multi_document_synthesis": "organize by requested part",
    }.get(intent, "requested fact first, then only useful context")
