import pytest

from pinakes.context import EvidenceContext, EvidenceSource
from pinakes.prompting import SYSTEM_POLICY, GroundedPromptBuilder


def make_context() -> EvidenceContext:
    source = EvidenceSource(
        label="S1",
        chunk_id="chunk_1",
        source_path="notes/result.md",
        title="Result",
        heading_path=("Result", "Conclusion"),
        start_line=1,
        end_line=2,
        text="Evidence body.",
        retrieval_score=1.0,
    )
    rendered = "[S1]\nSource: notes/result.md\nContent:\nEvidence body."
    return EvidenceContext((source,), rendered, len(rendered), False)


@pytest.mark.parametrize("question", ["", "  "])
def test_empty_question_is_rejected(question: str) -> None:
    with pytest.raises(ValueError, match="question cannot be empty"):
        GroundedPromptBuilder().build(question, make_context())


def test_prompt_is_deterministic_and_roles_are_ordered() -> None:
    builder = GroundedPromptBuilder()

    first = builder.build("What happened?", make_context())
    second = builder.build("What happened?", make_context())

    assert first == second
    assert [message.role for message in first] == ["system", "user"]
    assert first[0].content == SYSTEM_POLICY


def test_policy_and_evidence_requirements_are_explicit() -> None:
    messages = GroundedPromptBuilder().build("What happened?", make_context())
    combined = "\n".join(message.content for message in messages)

    assert "only from the supplied evidence" in combined
    assert "unsupported prior knowledge" in combined
    assert "[S1]" in combined
    assert "Never invent a citation label" in combined
    assert "available evidence is insufficient" in combined
    assert "Do not output a Sources section" in combined
    assert "chain-of-thought" in combined
    assert make_context().rendered_text in combined
    assert "fake Vault" not in combined
    assert "folder semantics" not in combined


def test_relation_scope_guardrails_are_explicit_and_generic() -> None:
    combined = "\n".join(
        message.content
        for message in GroundedPromptBuilder().build("Who owns it?", make_context())
    )

    assert "field as belonging only to the entity and document scope" in combined
    assert "do not transfer an Owner field through a Project link" in combined
    assert "same relation on the same entity and scope" in combined
    assert "abstain instead of inferring it from nearby names" in combined
    assert "Aurora" not in combined
    assert "Reviewer Example" not in combined


def test_empty_context_forces_insufficient_evidence_behavior() -> None:
    context = EvidenceContext((), "", 0, False)
    messages = GroundedPromptBuilder().build("Question?", context)

    assert "(No evidence was retrieved.)" in messages[1].content
    assert "do not answer from prior knowledge" in messages[1].content


def test_planned_prompt_requires_loss_aware_fact_preservation() -> None:
    from pinakes.query_planning import QueryPlanner

    messages = GroundedPromptBuilder().build_planned(
        "Why was the run rejected?",
        make_context(),
        plan=QueryPlanner().plan("Why was the run rejected?"),
        coverage=(),
    )

    assert "every relevant exact number and unit" in messages[1].content
    assert "negation" in messages[1].content
    assert "causal relation" in messages[1].content


def test_planned_prompt_binds_supported_needs_to_selected_source_labels() -> None:
    from pinakes.adaptive_retrieval import EvidenceSupportStatus, NeedCoverage
    from pinakes.query_planning import QueryPlanner

    plan = QueryPlanner().plan("Why was the run rejected?")
    coverage = (
        NeedCoverage(plan.needs[0], EvidenceSupportStatus.SUPPORTED, ("chunk_1",), 0.9),
        NeedCoverage(plan.needs[1], EvidenceSupportStatus.UNSUPPORTED, (), 0.0),
    )

    messages = GroundedPromptBuilder().build_planned(
        "Why was the run rejected?",
        make_context(),
        plan=plan,
        coverage=coverage,
    )

    prompt = messages[1].content
    assert "cause — supported by [S1]" in prompt
    assert "observed evidence: unsupported" in prompt
    assert "Cover every supported required point exactly once" in prompt
