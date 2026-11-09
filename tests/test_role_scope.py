import json
from collections.abc import Sequence
from pathlib import Path

import pytest

from pinakes.models import Chunk
from pinakes.role_scope import (
    MAX_ROLE_SCOPE_BONUS,
    MAX_ROLE_SCOPE_PENALTY,
    DocumentSemantics,
    EntityScope,
    QueryIntent,
    RelationIntent,
    RoleScopeAwareRetriever,
    focused_relation_query,
    infer_document_semantics,
    normalize_query_intent,
    role_scope_adjustment,
)
from pinakes.vector_store import SearchResult


REPOSITORY_ROOT = Path(__file__).parents[1]


def make_chunk(
    chunk_id: str,
    *,
    text: str = "Evidence.",
    source_path: str = "notes/item.md",
    title: str = "Item",
    vault_section: str = "",
    doc_type: str = "general",
) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        doc_id=f"doc_{chunk_id}",
        text=text,
        source_path=source_path,
        title=title,
        heading_path=[title],
        start_line=1,
        end_line=max(1, len(text.splitlines())),
        vault_section=vault_section,
        doc_type=doc_type,
        is_template=False,
        content_hash=f"hash_{chunk_id}",
        wikilinks=[],
        has_table=False,
        has_code_block=False,
        has_list=False,
    )


class FakeRetriever:
    def __init__(self, results: Sequence[SearchResult]) -> None:
        self.results = list(results)
        self.calls: list[tuple[str, int]] = []

    def search(self, query: str, *, top_k: int = 5) -> list[SearchResult]:
        self.calls.append((query, top_k))
        return self.results[:top_k]




@pytest.mark.parametrize(
    ("question", "relations", "scopes"),
    [
        ("Who owns Project Alpha?", (RelationIntent.OWNERSHIP,), (EntityScope.PROJECT,)),
        ("Who operates this microscope setup?", (RelationIntent.OPERATION,), (EntityScope.EQUIPMENT,)),
        ("Who is the hands-on expert for the camera?", (RelationIntent.EXPERTISE,), (EntityScope.EQUIPMENT,)),
        ("Who maintains sample-control?", (RelationIntent.MAINTENANCE,), (EntityScope.CODE,)),
        ("Who supervises this person?", (RelationIntent.SUPERVISION,), (EntityScope.PERSON,)),
        ("Who is responsible for calibration protocol P?", (RelationIntent.CALIBRATION,), (EntityScope.PROTOCOL,)),
    ],
)
def test_query_intent_normalizes_relations_and_target_scope(
    question: str,
    relations: tuple[RelationIntent, ...],
    scopes: tuple[EntityScope, ...],
) -> None:
    intent = normalize_query_intent(question)

    assert intent.relations == relations
    assert intent.target_scopes == scopes


def test_relation_clause_scope_ignores_contextual_note_scope() -> None:
    intent = normalize_query_intent(
        "A personal weekly note says Owner: A and Project(s): B. Who owns project B?"
    )

    assert intent.relations == (RelationIntent.OWNERSHIP,)
    assert intent.target_scopes == (EntityScope.PROJECT,)
    assert focused_relation_query(
        "A personal weekly note says Owner: A and Project(s): B. Who owns project B?"
    ) == "Who owns project B"


def test_multi_role_and_multi_scope_question_preserves_both() -> None:
    intent = normalize_query_intent(
        "Who owns project Alpha, and who owns protocol P?"
    )

    assert intent.relations == (RelationIntent.OWNERSHIP,)
    assert intent.target_scopes == (EntityScope.PROJECT, EntityScope.PROTOCOL)
    assert intent.retrieval_actionable is False


def test_unknown_intent_is_explicit_and_has_no_target_scope() -> None:
    assert normalize_query_intent("What happened yesterday?") == QueryIntent(
        (RelationIntent.UNKNOWN,),
        (),
    )


@pytest.mark.parametrize(
    ("source_path", "section", "doc_type", "expected"),
    [
        ("10-projects/alpha/overview.md", "10-projects", "general", EntityScope.PROJECT),
        ("20-equipment/camera.md", "20-equipment", "general", EntityScope.EQUIPMENT),
        ("30-protocols/acquire.md", "30-protocols", "general", EntityScope.PROTOCOL),
        ("40-data-catalog/run.md", "40-data-catalog", "general", EntityScope.DATASET),
        ("50-code-index/control.md", "50-code-index", "general", EntityScope.CODE),
        ("60-meetings/week/note.md", "60-meetings", "general", EntityScope.MEETING),
        ("70-people/alice.md", "70-people", "general", EntityScope.PERSON),
        ("custom/item.md", "custom", "protocol", EntityScope.PROTOCOL),
    ],
)
def test_document_scope_uses_metadata_and_stable_path_structure(
    source_path: str,
    section: str,
    doc_type: str,
    expected: EntityScope,
) -> None:
    semantics = infer_document_semantics(
        make_chunk("scope", source_path=source_path, vault_section=section, doc_type=doc_type)
    )

    assert semantics.scope is expected


def test_content_type_marker_is_a_conservative_scope_fallback() -> None:
    semantics = infer_document_semantics(
        make_chunk("marker", text="**Equipment ID:** E-1\n**Owner:** [[Alice]]")
    )

    assert semantics.scope is EntityScope.EQUIPMENT
    assert semantics.scope_basis == "content_type_marker"


def test_missing_scope_and_relation_metadata_preserve_zero_adjustment() -> None:
    semantics = infer_document_semantics(make_chunk("missing"))
    adjustment, relation_match, scope_match, entity_match = role_scope_adjustment(
        normalize_query_intent("Who owns project Alpha?"),
        semantics,
    )

    assert semantics.scope is EntityScope.UNKNOWN
    assert adjustment == 0.0
    assert relation_match == "none"
    assert scope_match == "unknown"
    assert entity_match == "unknown"


def test_adjustment_is_bounded_for_direct_match_and_mismatch() -> None:
    intent = normalize_query_intent("Who owns project Alpha?")
    direct = infer_document_semantics(
        make_chunk(
            "project",
            text="**Project ID:** P-1\n**Owner:** [[Alice]]",
            source_path="10-projects/alpha.md",
            vault_section="10-projects",
        )
    )
    wrong_scope = infer_document_semantics(
        make_chunk(
            "note",
            text="Owner: [[Bob]]\nProject(s): [[Alpha]]",
            source_path="60-meetings/week/bob.md",
            vault_section="60-meetings",
        )
    )

    direct_adjustment, _, _, _ = role_scope_adjustment(intent, direct)
    mismatch_adjustment, _, _, _ = role_scope_adjustment(intent, wrong_scope)

    assert direct_adjustment == pytest.approx(MAX_ROLE_SCOPE_BONUS)
    assert mismatch_adjustment == MAX_ROLE_SCOPE_PENALTY


def test_false_owner_propagation_is_demoted_without_filtering_candidates() -> None:
    project = SearchResult(
        make_chunk(
            "project",
            text="**Project ID:** P-1\n**Owner:** [[Alice]]",
            source_path="10-projects/alpha/overview.md",
            vault_section="10-projects",
        ),
        0.0,
    )
    personal_note = SearchResult(
        make_chunk(
            "note",
            text="Owner: [[Bob]]\nProject(s): [[Alpha]]",
            source_path="60-meetings/week/bob.md",
            vault_section="60-meetings",
        ),
        0.5,
    )
    base = FakeRetriever([personal_note, project])
    retriever = RoleScopeAwareRetriever(base, candidate_k=2)

    found = retriever.search(
        "A weekly note lists Owner Bob and Project Alpha. Who owns project Alpha?",
        top_k=2,
    )

    assert [result.chunk.chunk_id for result in found] == ["project", "note"]
    assert {result.chunk.chunk_id for result in found} == {"project", "note"}
    by_id = {item.chunk_id: item for item in retriever.last_diagnostics}
    assert by_id["project"].scope_match == "match"
    assert by_id["project"].adjustment == pytest.approx(MAX_ROLE_SCOPE_BONUS)
    assert by_id["note"].scope_match == "mismatch"
    assert by_id["note"].adjustment == MAX_ROLE_SCOPE_PENALTY
    assert by_id["project"].existing_rank == 2
    assert by_id["project"].final_rank == 1


def test_same_owner_word_different_scope_prefers_requested_entity_type() -> None:
    protocol = SearchResult(
        make_chunk(
            "protocol",
            text="**Protocol ID:** T-1\n**Owner:** [[Bob]]",
            source_path="30-protocols/p.md",
            vault_section="30-protocols",
        ),
        0.3,
    )
    project = SearchResult(
        make_chunk(
            "project",
            text="**Project ID:** P-1\n**Owner:** [[Alice]]",
            source_path="10-projects/alpha.md",
            vault_section="10-projects",
        ),
        0.0,
    )

    found = RoleScopeAwareRetriever(FakeRetriever([protocol, project]), candidate_k=2).search(
        "Who owns project Alpha?",
        top_k=2,
    )

    assert [result.chunk.chunk_id for result in found] == ["project", "protocol"]


def test_direct_expert_relation_beats_owner_for_same_equipment_scope() -> None:
    owner = SearchResult(
        make_chunk(
            "owner",
            text="**Equipment ID:** E-1\n**Owner:** [[Alice]]",
            source_path="20-equipment/camera-owner.md",
            vault_section="20-equipment",
        ),
        0.3,
    )
    expert = SearchResult(
        make_chunk(
            "expert",
            text="**Equipment ID:** E-1\n**Hands-on expert:** [[Bob]]",
            source_path="20-equipment/camera.md",
            vault_section="20-equipment",
        ),
        0.0,
    )

    found = RoleScopeAwareRetriever(FakeRetriever([owner, expert]), candidate_k=2).search(
        "Who is the hands-on expert for the camera?",
        top_k=2,
    )

    assert [result.chunk.chunk_id for result in found] == ["expert", "owner"]


def test_unknown_intent_is_exact_noop_and_does_not_expand_candidate_request() -> None:
    original = [
        SearchResult(make_chunk("first"), 2.0),
        SearchResult(make_chunk("second"), 1.0),
    ]
    base = FakeRetriever(original)
    retriever = RoleScopeAwareRetriever(base, candidate_k=20)

    found = retriever.search("What happened?", top_k=2)

    assert found == original
    assert base.calls == [("What happened?", 2)]
    assert all(item.adjustment == 0.0 for item in retriever.last_diagnostics)


def test_uncertain_multi_scope_intent_is_exact_noop() -> None:
    original = [SearchResult(make_chunk("first"), 2.0)]
    base = FakeRetriever(original)
    retriever = RoleScopeAwareRetriever(
        base,
        candidate_k=20,
        focus_relation_clause=True,
        normalize_base_scores=True,
    )
    query = "Who owns project Alpha, and who owns protocol P?"

    assert retriever.search(query, top_k=1) == original
    assert base.calls == [(query, 1)]
    assert retriever.last_intent.retrieval_actionable is False
    assert retriever.last_diagnostics[0].adjustment == 0.0


def test_known_intent_uses_bounded_candidate_pool_and_final_top_k() -> None:
    base = FakeRetriever([SearchResult(make_chunk(str(index)), float(index)) for index in range(5)])
    retriever = RoleScopeAwareRetriever(base, candidate_k=4)

    found = retriever.search("Who owns this project?", top_k=2)

    assert base.calls == [("Who owns this project?", 4)]
    assert len(found) == 2
    assert len(retriever.last_diagnostics) == 4


def test_role_adjustment_preserves_source_diversity_before_deferred_chunks() -> None:
    repeated = [
        SearchResult(
            make_chunk(
                f"same-{index}",
                text="**Project ID:** P-1\n**Owner:** [[Alice]]",
                source_path="10-projects/alpha/overview.md",
                vault_section="10-projects",
            ),
            3.0 - index,
        )
        for index in range(3)
    ]
    alternative = SearchResult(
        make_chunk(
            "alternative",
            text="**Project ID:** P-2\n**Owner:** [[Bob]]",
            source_path="10-projects/beta/overview.md",
            vault_section="10-projects",
        ),
        -1.0,
    )
    retriever = RoleScopeAwareRetriever(
        FakeRetriever([*repeated, alternative]),
        candidate_k=4,
        max_chunks_per_source=2,
    )

    found = retriever.search("Who owns project Alpha?", top_k=4)

    assert [item.chunk.chunk_id for item in found] == [
        "same-0",
        "same-1",
        "alternative",
        "same-2",
    ]


def test_direct_relation_chunk_can_supplement_an_indirect_document_chunk() -> None:
    setup = make_chunk(
        "setup",
        text="## Setup\nThe acquisition sequence has a separate practical owner.",
        source_path="10-projects/alpha/overview.md",
        title="Alpha",
        vault_section="10-projects",
    )
    owner = make_chunk(
        "owner",
        text="**Project ID:** P-1\n**Owner:** [[Alice]]",
        source_path="10-projects/alpha/overview.md",
        title="Alpha",
        vault_section="10-projects",
    )
    retriever = RoleScopeAwareRetriever(
        FakeRetriever([SearchResult(setup, 0.5)]),
        candidate_k=2,
        supplemental_chunks=[setup, owner],
    )

    found = retriever.search("Who owns project Alpha?", top_k=2)

    assert [item.chunk.chunk_id for item in found] == ["owner", "setup"]
    assert {item.chunk_id for item in retriever.last_diagnostics} == {
        "owner",
        "setup",
    }


def test_prefilter_focuses_relation_clause_and_scales_adjustment() -> None:
    project = SearchResult(
        make_chunk(
            "project",
            text="**Project ID:** P-1\n**Owner:** [[Alice]]",
            source_path="10-projects/alpha.md",
            vault_section="10-projects",
        ),
        0.0,
    )
    base = FakeRetriever([project])
    retriever = RoleScopeAwareRetriever(
        base,
        candidate_k=1,
        adjustment_scale=0.02,
        focus_relation_clause=True,
    )

    found = retriever.search(
        "A note says Owner Bob. Who owns project Alpha?",
        top_k=1,
    )

    assert base.calls == [("Who owns project Alpha", 1)]
    assert found[0].score == pytest.approx(MAX_ROLE_SCOPE_BONUS * 0.02)
    assert retriever.last_diagnostics[0].adjustment == pytest.approx(
        MAX_ROLE_SCOPE_BONUS * 0.02
    )


@pytest.mark.parametrize("scale", [0.0, -0.1, 1.1, float("inf")])
def test_invalid_adjustment_scale_is_rejected(scale: float) -> None:
    with pytest.raises(ValueError, match="adjustment_scale"):
        RoleScopeAwareRetriever(FakeRetriever([]), adjustment_scale=scale)


@pytest.mark.parametrize("value", [0, -1])
def test_invalid_source_cap_is_rejected(value: int) -> None:
    with pytest.raises(ValueError, match="max_chunks_per_source"):
        RoleScopeAwareRetriever(FakeRetriever([]), max_chunks_per_source=value)


@pytest.mark.parametrize("candidate_k", [0, -1])
def test_invalid_candidate_pool_is_rejected(candidate_k: int) -> None:
    with pytest.raises(ValueError, match="candidate_k"):
        RoleScopeAwareRetriever(FakeRetriever([]), candidate_k=candidate_k)


@pytest.mark.parametrize(("query", "top_k"), [("", 1), ("question", 0)])
def test_search_input_validation(query: str, top_k: int) -> None:
    retriever = RoleScopeAwareRetriever(FakeRetriever([]))

    with pytest.raises(ValueError):
        retriever.search(query, top_k=top_k)


def test_semantics_dataclass_supports_explicit_missing_metadata() -> None:
    semantics = DocumentSemantics(EntityScope.UNKNOWN, None, "unavailable", (), ())

    assert role_scope_adjustment(
        QueryIntent((RelationIntent.UNKNOWN,), ()),
        semantics,
    ) == (0.0, "unknown", "unknown", "unknown")
