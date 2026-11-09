from collections.abc import Sequence

from pinakes.adaptive_retrieval import (
    AdaptiveRetriever,
    EvidenceSupportStatus,
    RouteBudget,
    _material_need_support,
    _need_aware_candidates,
)
from pinakes.latency import LatencyTrace
from pinakes.models import Chunk
from pinakes.query_planning import (
    DocumentClass,
    InformationNeed,
    NeedKind,
    QueryPlanner,
    QueryRoute,
)
from pinakes.vector_store import SearchResult


def make_chunk(
    chunk_id: str,
    path: str,
    text: str,
    *,
    title: str,
    heading: str = "Overview",
) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        doc_id=path,
        text=text,
        source_path=path,
        title=title,
        heading_path=[title, heading],
        start_line=1,
        end_line=max(1, len(text.splitlines())),
        vault_section=path.split("/", 1)[0],
        doc_type="general",
        is_template=False,
        content_hash=chunk_id,
        wikilinks=[],
        has_table=False,
        has_code_block=False,
        has_list=False,
    )


class FakeDense:
    def __init__(self, results: Sequence[SearchResult]) -> None:
        self.results = list(results)

    def search(self, query: str, *, top_k: int = 5) -> list[SearchResult]:
        return self.results[:top_k]

    def search_with_trace(
        self, query: str, *, top_k: int, trace: LatencyTrace
    ) -> list[SearchResult]:
        trace.embedding_model_reused = True
        with trace.measure("query_embedding"):
            pass
        with trace.measure("dense_retrieval"):
            return self.search(query, top_k=top_k)


class FakeSparse(FakeDense):
    pass


class FakeReranker:
    model_name = "fake"
    is_loaded = True

    def __init__(self) -> None:
        self.calls = 0

    def rerank(
        self,
        query: str,
        candidates: Sequence[SearchResult],
        *,
        top_k: int,
    ) -> list[SearchResult]:
        self.calls += 1
        return list(candidates)[:top_k]


def retriever(chunks: Sequence[Chunk], initial: Sequence[SearchResult]) -> AdaptiveRetriever:
    return AdaptiveRetriever(
        FakeDense(initial),  # type: ignore[arg-type]
        FakeSparse(initial),  # type: ignore[arg-type]
        FakeReranker(),
        chunks,
    )


def planned_search(value: AdaptiveRetriever, question: str):
    plan = QueryPlanner().plan(question)
    return value.search_with_plan(
        question,
        plan=plan,
        trace=LatencyTrace(),
        top_k=5,
    )


def test_fast_exact_project_scope_admits_canonical_owner_chunk() -> None:
    alpha = make_chunk(
        "alpha",
        "10-projects/alpha/overview.md",
        "**Project ID:** P-1\n**Owner:** [[Alice]]",
        title="Alpha",
    )
    beta = make_chunk(
        "beta",
        "10-projects/beta/overview.md",
        "**Project ID:** P-2\n**Owner:** [[Bob]]",
        title="Beta",
    )
    value = retriever([alpha, beta], [SearchResult(beta, 0.9)])

    result = planned_search(value, "Who owns the Alpha project?")

    assert result.route is QueryRoute.FAST
    assert [item.chunk.source_path for item in result.results] == [
        "10-projects/alpha/overview.md"
    ]
    assert result.coverage[0].status is EvidenceSupportStatus.SUPPORTED
    assert value._reranker.calls >= 1  # type: ignore[attr-defined]


def test_missing_procurement_field_abstains_without_expensive_escalation() -> None:
    equipment = make_chunk(
        "laser",
        "20-equipment/laser.md",
        "**Equipment ID:** E-1\n**Serial:** ABC-123\nPurchase order: not stated.",
        title="Laser",
    )
    value = retriever([equipment], [SearchResult(equipment, 1.0)])

    result = planned_search(value, "What is the purchase order number for the laser?")

    assert result.route is QueryRoute.FAST
    assert result.results == ()
    assert result.coverage[0].status is EvidenceSupportStatus.UNSUPPORTED
    assert value._reranker.calls >= 1  # type: ignore[attr-defined]


def test_exact_serial_requires_an_explicit_serial_field() -> None:
    equipment = make_chunk(
        "stage",
        "20-equipment/stage.md",
        "**Equipment ID:** E-3\n**Installed:** 2025-02-14",
        title="Stage",
    )
    value = retriever([equipment], [SearchResult(equipment, 1.0)])

    missing = planned_search(value, "What is the exact serial number of the stage?")

    assert missing.results == ()
    assert missing.coverage[0].status is EvidenceSupportStatus.UNSUPPORTED

    explicit = make_chunk(
        "stage-serial",
        "20-equipment/stage.md",
        "**Serial number:** MOT-2025-031",
        title="Stage",
    )
    supported = planned_search(
        retriever([explicit], [SearchResult(explicit, 1.0)]),
        "What is the exact serial number of the stage?",
    )

    assert [item.chunk.chunk_id for item in supported.results] == ["stage-serial"]
    assert supported.coverage[0].status is EvidenceSupportStatus.SUPPORTED


def test_exact_replacement_date_rejects_related_person_note() -> None:
    related = make_chunk(
        "operator-note",
        "70-people/operator-example.md",
        "Works with the CALIBRA BEAM laser.\n2025-12: replaced the fast-fill sequence.",
        title="Operator Example",
    )
    value = retriever([related], [SearchResult(related, 1.0)])

    result = planned_search(
        value,
        "On what date must the CALIBRA BEAM laser be replaced?",
    )

    assert result.results == ()
    assert result.coverage[0].status is EvidenceSupportStatus.UNSUPPORTED


def test_selection_preserves_high_ranked_authoritative_evidence() -> None:
    direct = make_chunk(
        "direct",
        "20-equipment/stage.md",
        "**State:** active\nReversing direction introduces 2–4 demo units of lost motion.",
        title="Stage",
    )
    generic = make_chunk(
        "generic",
        "10-projects/alpha/overview.md",
        "The project uses a stage and has general current-practice notes.",
        title="Alpha",
    )
    value = retriever(
        [direct, generic],
        [SearchResult(direct, 1.0), SearchResult(generic, 0.9)],
    )

    result = planned_search(
        value,
        "How much lost motion can reversing the height stage introduce?",
    )

    assert result.results[0].chunk.chunk_id == "direct"


def test_need_support_outranks_source_novelty_within_bounded_selection() -> None:
    strong_sequence = make_chunk(
        "strong-sequence",
        "40-data-catalog/failed-run.md",
        "Measured observations: repeated scans introduced drift. The recorded "
        "cause was unstable timing. The current accepted practice uses fixed timing.",
        title="Failed run",
        heading="What happened",
    )
    weak_novel = make_chunk(
        "weak-novel",
        "40-data-catalog/other-run.md",
        "A historical run mentioned a return sequence without a measured explanation.",
        title="Other run",
    )
    finding = make_chunk(
        "finding",
        "10-projects/aurora/results/rejected.md",
        "The old interpretation was rejected because the run was confounded.",
        title="Rejected result",
        heading="Finding",
    )
    decision = make_chunk(
        "decision",
        "10-projects/aurora/results/rejected.md",
        "The accepted current practice follows the revised timing protocol.",
        title="Rejected result",
        heading="Consequence",
    )
    fillers = [
        make_chunk(
            f"filler-{index}",
            f"60-meetings/2025-0{index}-W1/meeting-index.md",
            "The meeting reviewed the old height sequence and current protocol.",
            title="Meeting",
        )
        for index in range(1, 5)
    ]
    chunks = [finding, decision, weak_novel, *fillers, strong_sequence]
    value = retriever(
        chunks,
        [SearchResult(item, 1.0 - index * 0.05) for index, item in enumerate(chunks)],
    )

    result = planned_search(
        value,
        "Why did the fictional project reject variable timing instead of using a fixed timing protocol?",
    )

    assert "strong-sequence" in {item.chunk.chunk_id for item in result.results}
    assert len(result.results) <= 6


def test_route_rerank_k_controls_crossencoder_input_without_supplements() -> None:
    chunks = [
        make_chunk(
            f"chunk-{index}",
            f"notes/note-{index}.md",
            f"Direct requested fact number {index}.",
            title=f"Note {index}",
        )
        for index in range(6)
    ]
    value = AdaptiveRetriever(
        FakeDense([SearchResult(item, 1.0) for item in chunks]),  # type: ignore[arg-type]
        FakeSparse([SearchResult(item, 1.0) for item in chunks]),  # type: ignore[arg-type]
        FakeReranker(),
        chunks,
        route_budgets={route: RouteBudget(6, 3, 2) for route in QueryRoute},
    )

    planned_search(value, "What is the direct requested fact?")

    assert len(value.last_fused_results) == 6
    assert len(value.last_crossencoder_inputs) == 3


def test_comparison_balances_exact_project_scopes() -> None:
    alpha = make_chunk(
        "alpha",
        "10-projects/alpha/overview.md",
        "**Owner:** [[Alice]]\n**Status:** active experimental project.",
        title="Alpha",
    )
    alpha_ai = make_chunk(
        "alpha-ai",
        "10-projects/alpha AI/overview.md",
        "**Owner:** [[Bob]]\n**Status:** active reconstruction subproject, distinct from Alpha.",
        title="Alpha AI",
    )
    value = retriever(
        [alpha, alpha_ai],
        [SearchResult(alpha_ai, 0.9), SearchResult(alpha, 0.8)],
    )

    result = planned_search(
        value,
        "Are Alpha and Alpha AI the same project? Distinguish their current states and people.",
    )

    paths = {item.chunk.source_path for item in result.results}
    assert paths == {
        "10-projects/alpha/overview.md",
        "10-projects/alpha AI/overview.md",
    }
    assert all(
        item.status is EvidenceSupportStatus.SUPPORTED for item in result.coverage
    )


def test_onboarding_completes_complementary_sibling_sections() -> None:
    first = make_chunk(
        "first",
        "00-start-here/onboarding.md",
        "First day: meet a current member and complete induction training.",
        title="Onboarding",
        heading="First steps",
    )
    access = make_chunk(
        "access",
        "00-start-here/onboarding.md",
        "Accounts and access: request your badge and repository permission.",
        title="Onboarding",
        heading="Access",
    )
    safety = make_chunk(
        "safety",
        "00-start-here/onboarding.md",
        "Safety: complete laser safety training before experiments. Never work unsupervised.",
        title="Onboarding",
        heading="Safety",
    )
    mistakes = make_chunk(
        "mistakes",
        "00-start-here/onboarding.md",
        "Common first-week mistakes: starting an experiment without a current member.",
        title="Onboarding",
        heading="Common mistakes",
    )
    value = retriever(
        [first, access, safety, mistakes],
        [SearchResult(first, 1.0)],
    )

    result = planned_search(value, "I'm a new member. What should I do first?")

    assert result.route is QueryRoute.SYNTHESIS
    assert {item.chunk.chunk_id for item in result.results} >= {
        "first",
        "access",
        "safety",
        "mistakes",
    }


def software_need(key: str, *focus: str) -> InformationNeed:
    return InformationNeed(
        key,
        NeedKind.SOFTWARE,
        "software repository role",
        (DocumentClass.CODE,),
        focus,
        focus_keywords=focus,
    )


def test_need_aware_admission_covers_independent_needs_within_bound() -> None:
    acquisition = make_chunk(
        "acquisition", "50-code-index/control.md",
        "Repository role: controls camera and stage acquisition settings.",
        title="Control",
    )
    reconstruction = make_chunk(
        "reconstruction", "50-code-index/reconstruction.md",
        "Repository entry point reconstructs conventional data.",
        title="Reconstruction",
    )
    models = make_chunk(
        "models", "50-code-index/models.md",
        "Repository prepares models with forward model training.",
        title="Models",
    )
    needs = (
        software_need("acquisition", "controls", "camera", "stage", "settings"),
        software_need("reconstruction", "reconstructs", "conventional", "data"),
        software_need("models", "prepares", "forward", "model", "training"),
    )

    selected = _need_aware_candidates(
        [SearchResult(acquisition, 0.1), SearchResult(reconstruction, 0.2), SearchResult(models, 0.3)],
        needs,
        limit=3,
    )

    assert {item.chunk.chunk_id for item, _ in selected} == {
        "acquisition", "reconstruction", "models",
    }


def test_need_aware_admission_selects_strongest_specific_evidence() -> None:
    weak = make_chunk(
        "weak", "50-code-index/weak.md", "Repository acquisition settings.",
        title="Weak",
    )
    strong = make_chunk(
        "strong", "50-code-index/strong.md",
        "Repository controls camera and stage acquisition settings.",
        title="Strong",
    )
    need = software_need("acquisition", "controls", "camera", "stage", "settings")

    selected = _need_aware_candidates(
        [SearchResult(weak, 1.0), SearchResult(strong, 0.1)], (need,), limit=1
    )

    assert selected[0][0].chunk.chunk_id == "strong"


def test_one_strong_chunk_can_cover_multiple_needs() -> None:
    shared = make_chunk(
        "shared", "50-code-index/shared.md",
        "Repository provides alpha controls and beta training.",
        title="Shared",
    )
    needs = (
        software_need("alpha", "alpha", "controls"),
        software_need("beta", "beta", "training"),
    )

    selected = _need_aware_candidates([SearchResult(shared, 1.0)], needs, limit=2)

    assert len(selected) == 1
    assert selected[0][1] == ("alpha", "beta")


def test_weak_overlap_does_not_receive_a_protected_slot() -> None:
    weak = make_chunk(
        "weak", "notes/weak.md", "A camera was mentioned once.", title="Weak"
    )
    need = software_need("acquisition", "controls", "camera", "stage", "settings")

    assert not _material_need_support(need, weak)
    assert _need_aware_candidates([SearchResult(weak, 1.0)], (need,), 1) == []


def test_distinct_same_document_facts_are_not_deduplicated() -> None:
    first = make_chunk(
        "first", "50-code-index/combined.md",
        "Repository alpha controls camera acquisition.", title="Combined",
    )
    second = make_chunk(
        "second", "50-code-index/combined.md",
        "Repository beta prepares model training.", title="Combined",
    )
    needs = (
        software_need("alpha", "alpha", "controls", "camera"),
        software_need("beta", "beta", "prepares", "training"),
    )

    selected = _need_aware_candidates(
        [SearchResult(first, 1.0), SearchResult(second, 0.9)], needs, 2
    )

    assert [item.chunk.chunk_id for item, _ in selected] == ["first", "second"]


def test_need_aware_admission_respects_fixed_eight_item_limit() -> None:
    needs = tuple(
        software_need(f"need-{index}", f"token-{index}") for index in range(10)
    )
    candidates = [
        SearchResult(
            make_chunk(
                f"chunk-{index}", f"50-code-index/chunk-{index}.md",
                f"Repository token-{index} entry point.", title=f"Chunk {index}",
            ),
            1.0 - index / 100,
        )
        for index in range(10)
    ]

    selected = _need_aware_candidates(candidates, needs, limit=8)

    assert len(selected) == 8
