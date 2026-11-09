from pinakes.evidence_assembly import EvidenceAssembler
from pinakes.models import Chunk
from pinakes.query_planning import QueryPlanner
from pinakes.vector_store import SearchResult


def chunk(chunk_id: str, path: str, heading: str, text: str) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        doc_id=path,
        text=text,
        source_path=path,
        title="Onboarding Guide" if "onboarding" in path else heading,
        heading_path=[heading],
        start_line=int(chunk_id.rsplit("-", 1)[-1]) if chunk_id[-1].isdigit() else 1,
        end_line=10,
        vault_section=path.split("/", 1)[0],
        doc_type="general",
        is_template=False,
        content_hash=chunk_id,
        wikilinks=[],
        has_table=False,
        has_code_block=False,
        has_list=True,
    )


def test_canonical_onboarding_completion_selects_relevant_sibling_sections() -> None:
    path = "00-start-here/onboarding.md"
    week0 = chunk(
        "onboarding-1",
        path,
        "Week 0 — Accounts and access",
        "Week 0: obtain an institutional account, badge access, and laser safety training.",
    )
    orientation = chunk(
        "onboarding-2",
        path,
        "Local orientation notes",
        "During the first week, walk with a buddy and identify emergency stops.",
    )
    milestones = chunk(
        "onboarding-3",
        path,
        "First-month milestones",
        "End of week 1: harmless supervised acquisition. End of week 2: reproduce an accepted figure from shared data.",
    )
    unrelated = chunk(
        "offboarding-1",
        "00-start-here/offboarding.md",
        "Handover",
        "Before leaving, document all accounts and transfer every dataset.",
    )
    plan = QueryPlanner().plan(
        "What should a new lab member do during their first two weeks?"
    )
    assembler = EvidenceAssembler([week0, orientation, milestones, unrelated])

    assembled = assembler.assemble(
        [SearchResult(milestones, 1.0), SearchResult(unrelated, 0.8)],
        plan=plan,
        route=plan.initial_route,
    )

    ids = {item.chunk.chunk_id for item in assembled}
    assert {"onboarding-1", "onboarding-2", "onboarding-3"} <= ids
    assert "offboarding-1" not in ids


def test_exact_field_results_are_never_completed_with_siblings() -> None:
    laser = chunk(
        "laser-1",
        "20-equipment/laser.md",
        "Laser",
        "Serial number: ABC-1. Purchase order: not stated.",
    )
    sibling = chunk(
        "laser-2",
        "20-equipment/laser.md",
        "Service",
        "A supplier ticket was opened in 2025.",
    )
    plan = QueryPlanner().plan("What is the purchase order number for the laser?")

    assembled = EvidenceAssembler([laser, sibling]).assemble(
        [SearchResult(laser, 1.0)],
        plan=plan,
        route=plan.initial_route,
    )

    assert [item.chunk.chunk_id for item in assembled] == ["laser-1"]


def test_overlapping_same_document_evidence_is_deduplicated() -> None:
    first = chunk(
        "same-1",
        "10-projects/alpha/results/run.md",
        "Finding",
        "The long run produced repeated timing failures and measured drift.",
    )
    duplicate = chunk(
        "same-2",
        "10-projects/alpha/results/run.md",
        "Finding copy",
        "The long run produced repeated timing failures and measured drift.",
    )
    plan = QueryPlanner().plan("Why was the long run rejected?")

    assembled = EvidenceAssembler().assemble(
        [SearchResult(first, 1.0), SearchResult(duplicate, 0.9)],
        plan=plan,
        route=plan.initial_route,
    )

    assert len(assembled) == 1


def test_distinct_cross_document_causal_evidence_is_preserved_within_limit() -> None:
    finding = chunk(
        "result-1",
        "10-projects/alpha/results/rejected.md",
        "Finding",
        "Timing and buffering errors were confounded in the failed sequence.",
    )
    decision = chunk(
        "result-2",
        "10-projects/alpha/results/rejected.md",
        "Consequence",
        "The project adopted a fixed-timing acquisition protocol.",
    )
    sequence = chunk(
        "dataset-1",
        "40-data-catalog/failed-run.md",
        "What happened",
        "The recorded observations show variable timing introduced measurement drift.",
    )
    plan = QueryPlanner().plan(
        "Why did the fictional project reject variable timing instead of using a fixed timing protocol?"
    )
    assembler = EvidenceAssembler([finding, decision, sequence])

    assembled = assembler.assemble(
        [
            SearchResult(finding, 1.0),
            SearchResult(decision, 0.9),
            SearchResult(sequence, 0.8),
        ],
        plan=plan,
        route=plan.initial_route,
    )

    assert {item.chunk.chunk_id for item in assembled} == {
        "result-1",
        "result-2",
        "dataset-1",
    }
    assert len(assembled) <= 6
