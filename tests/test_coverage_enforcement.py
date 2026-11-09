import json

import pytest

from pinakes.context import EvidenceSource
from pinakes.coverage_enforcement import (
    BoundedCoverageRepairer,
    CoverageEnforcementError,
    NeedCoverageVerifier,
    NeedEvidenceBinding,
    _binding_payload,
)
from pinakes.llm import ChatResponse
from pinakes.query_planning import QueryPlanner


class FakeModel:
    def __init__(self, outputs: list[dict[str, object]]) -> None:
        self.outputs = list(outputs)
        self.calls = []

    @property
    def model_name(self) -> str:
        return "fake:1b"

    def chat(self, messages):
        self.calls.append(messages)
        return ChatResponse(
            content=json.dumps(self.outputs.pop(0)),
            model_name=self.model_name,
            done_reason="stop",
        )


def source(label="S1", text="Repository C contains a physical simulator."):
    return EvidenceSource(
        label=label,
        chunk_id=f"chunk-{label}",
        source_path=f"code/{label}.md",
        title="Repository C",
        heading_path=("Scope",),
        start_line=1,
        end_line=2,
        text=text,
        retrieval_score=1.0,
    )


def binding(*, supported=True):
    need = QueryPlanner().plan(
        "Which repository prepares AI models and simulation code?"
    ).needs[0]
    return NeedEvidenceBinding(
        need=need,
        required=True,
        supported=supported,
        sources=(source(),) if supported else (),
        support_reason="selected evidence explicitly supports this need"
        if supported
        else "the requested exact field is absent",
    )


def verdict(need_id, covered):
    return {
        "needs": [
            {
                "need_id": need_id,
                "covered": covered,
                "confidence": 0.97,
                "reason": "semantic comparison",
                "answer_excerpt": "Repository C" if covered else None,
                "missing_supported_facets": [] if covered else ["simulation code"],
            }
        ]
    }


def test_required_supported_covered_is_noop_and_byte_identical():
    item = binding()
    model = FakeModel([verdict(item.need.key, True)])
    verifier = NeedCoverageVerifier(model)
    result = BoundedCoverageRepairer(model, verifier).enforce(
        question="Which repository prepares AI models and simulation code?",
        draft_answer="Repository C prepares the models and simulator [S1].",
        bindings=(item,),
    )
    assert not result.repair_triggered
    assert result.final_answer == result.draft_answer
    assert len(model.calls) == 1


def test_required_supported_missing_repairs_only_missing_need_and_rechecks():
    item = binding()
    model = FakeModel(
        [
            verdict(item.need.key, False),
            {
                "addition": "It also contains the physical simulator [S1].",
                "need_citations": {item.need.key: ["S1"]},
            },
            verdict(item.need.key, True),
        ]
    )
    result = BoundedCoverageRepairer(model, NeedCoverageVerifier(model)).enforce(
        question="Which repository prepares AI models and simulation code?",
        draft_answer="Repository C prepares the models [S1].",
        bindings=(item,),
    )
    assert result.repair_triggered
    assert result.final_answer.startswith(result.draft_answer)
    assert result.final_answer.endswith("physical simulator [S1].")
    assert result.before.coverage == 0.0
    assert result.after.coverage == 1.0


def test_required_unsupported_exact_field_never_calls_model_or_repairs():
    item = binding(supported=False)
    model = FakeModel([])
    answer = "The requested serial is unavailable; X-01 is only a local ID [S1]."
    result = BoundedCoverageRepairer(model, NeedCoverageVerifier(model)).enforce(
        question="What is the exact serial number?",
        draft_answer=answer,
        bindings=(item,),
    )
    assert result.final_answer == answer
    assert not result.repair_triggered
    assert not model.calls
    assert result.before.diagnostics[0].repair_eligible is False


def test_repair_rejects_unrelated_or_grouped_citation():
    item = binding()
    for addition in ("Missing fact [S9].", "Missing fact [S1, S2]."):
        model = FakeModel(
            [
                verdict(item.need.key, False),
                {
                    "addition": addition,
                    "need_citations": {item.need.key: ["S1"]},
                },
            ]
        )
        with pytest.raises(CoverageEnforcementError):
            BoundedCoverageRepairer(model, NeedCoverageVerifier(model)).enforce(
                question="Which repository prepares AI models and simulation code?",
                draft_answer="Repository C prepares models [S1].",
                bindings=(item,),
            )


def test_multiple_supported_needs_repairs_only_missing_one():
    plan = QueryPlanner().plan(
        "Which repository handles acquisition, which reconstructs conventional data, "
        "and which prepares AI models?"
    )
    first = NeedEvidenceBinding(plan.needs[0], True, True, (source("S1"),), "supported")
    second = NeedEvidenceBinding(plan.needs[1], True, True, (source("S2"),), "supported")
    model = FakeModel(
        [
            {
                "needs": [
                    {"need_id": first.need.key, "covered": True, "confidence": 1, "reason": "present", "answer_excerpt": "A"},
                ]
            },
            {
                "needs": [
                    {"need_id": second.need.key, "covered": False, "confidence": 1, "reason": "missing", "answer_excerpt": None, "missing_supported_facets": ["conventional reconstruction"]},
                ]
            },
            {
                "addition": "Repository B reconstructs the data [S2].",
                "need_citations": {second.need.key: ["S2"]},
            },
            {
                "needs": [
                    {"need_id": first.need.key, "covered": True, "confidence": 1, "reason": "preserved", "answer_excerpt": "A"},
                ]
            },
            {
                "needs": [
                    {"need_id": second.need.key, "covered": True, "confidence": 1, "reason": "added", "answer_excerpt": "B"},
                ]
            },
        ]
    )
    result = BoundedCoverageRepairer(model, NeedCoverageVerifier(model)).enforce(
        question="Which repositories do these jobs?",
        draft_answer="Repository A acquires data [S1].",
        bindings=(first, second),
    )
    assert result.repaired_need_ids == (second.need.key,)
    repair_prompt = model.calls[2][1].content
    assert second.need.key in repair_prompt
    assert first.need.key not in repair_prompt
    assert "[S1]" in result.final_answer


def test_prompts_and_implementation_have_no_benchmark_specific_rules():
    item = binding()
    model = FakeModel([verdict(item.need.key, True)])
    NeedCoverageVerifier(model).verify(
        question="Which repository prepares AI models and simulation code?",
        answer="Repository C does both [S1].",
        bindings=(item,),
    )
    prompt = "\n".join(message.content for message in model.calls[0]).casefold()
    for forbidden in ("s17c-", "aurora", "forward-model", "mot-len-01"):
        assert forbidden not in prompt


def test_structured_obligation_does_not_promote_retrieval_expansion_to_requirement():
    item = binding()
    item = NeedEvidenceBinding(
        need=item.need,
        required=True,
        supported=True,
        sources=(source(text="A long run used a physical simulator."),),
        support_reason="structured",
        obligation_id="simulation-duty:abc123",
        obligation_text="Repository C contains a physical simulator.",
    )
    payload = _binding_payload(
        item,
        answer="Repository C includes the simulator [S1].",
    )
    assert payload["specification"] == item.obligation_text
    assert "long" not in payload["focus_concepts"]
    assert "long" not in payload["candidate_focus_gaps"]


def test_single_atomic_obligation_accepts_parent_need_citation_key():
    base = binding()
    item = NeedEvidenceBinding(
        need=base.need,
        required=True,
        supported=True,
        sources=base.sources,
        support_reason="structured",
        obligation_id="simulation-duty:abc123",
        obligation_text="Repository C contains a physical simulator.",
    )
    model = FakeModel(
        [
            verdict(item.binding_id, False),
            {
                "addition": "It also contains the physical simulator [S1].",
                "need_citations": {item.need.key: ["S1"]},
            },
            verdict(item.binding_id, True),
        ]
    )
    result = BoundedCoverageRepairer(model, NeedCoverageVerifier(model)).enforce(
        question="Which repository contains the simulator?",
        draft_answer="Repository C prepares models [S1].",
        bindings=(item,),
    )
    assert result.repair_triggered
    assert result.after.coverage == 1.0
