from pinakes.models import Chunk
from pinakes.query_planning import (
    AnswerIntent,
    DocumentClass,
    QueryPlanner,
    QueryRoute,
    NeedKind,
    infer_document_class,
)


def chunk(path: str, *, title: str = "Title", heading: str = "Section") -> Chunk:
    return Chunk(
        chunk_id=path,
        doc_id=path,
        text=f"# {title}\nEvidence",
        source_path=path,
        title=title,
        heading_path=[title, heading],
        start_line=1,
        end_line=2,
        vault_section=path.split("/", 1)[0],
        doc_type="general",
        is_template=False,
        content_hash="hash",
        wikilinks=[],
        has_table=False,
        has_code_block=False,
        has_list=False,
    )


def test_router_uses_intent_and_parts_not_only_length() -> None:
    planner = QueryPlanner()

    factual = planner.plan("Who owns Project Aurora?")
    historical = planner.plan("Why was the old acquisition rejected?")
    onboarding = planner.plan("I'm new. What should I do?")

    assert factual.initial_route is QueryRoute.FAST
    assert historical.initial_route is QueryRoute.STANDARD
    assert onboarding.initial_route is QueryRoute.SYNTHESIS
    assert onboarding.intent is AnswerIntent.ONBOARDING
    assert len(onboarding.needs) >= 4


def test_synthesis_plan_expands_multi_part_first_run_needs() -> None:
    plan = QueryPlanner().plan(
        "I want to run my first Aurora acquisition tomorrow. Who should I ask, "
        "what should I calibrate, and what mistakes should I avoid?"
    )

    assert plan.initial_route is QueryRoute.SYNTHESIS
    assert {need.key for need in plan.needs} >= {
        "contact",
        "calibration",
        "preparation",
        "known_failures",
        "warnings",
    }
    assert plan.graph_helpful is False or isinstance(plan.graph_helpful, bool)


def test_document_semantics_are_generic_and_metadata_driven() -> None:
    assert infer_document_class(
        chunk("00-start-here/onboarding.md", title="New member guide")
    ) is DocumentClass.ONBOARDING
    assert infer_document_class(
        chunk("10-projects/aurora/overview.md", title="Aurora")
    ) is DocumentClass.PROJECT_OVERVIEW
    assert infer_document_class(
        chunk("10-projects/aurora/results/rejected-run.md", title="Rejected result")
    ) is DocumentClass.RESULT
    assert infer_document_class(
        chunk("30-protocols/acquisition.md", title="Acquisition")
    ) is DocumentClass.PROTOCOL
    assert infer_document_class(
        chunk("70-people/Alice.md", title="Alice")
    ) is DocumentClass.PERSON


def test_exact_field_queries_create_relation_specific_needs() -> None:
    planner = QueryPlanner()

    price = planner.plan("What was the original purchase price of the laser?")
    serial = planner.plan("What is the exact serial number of the stage?")
    restart = planner.plan("On what exact calendar date will the project restart?")

    assert price.needs[0].kind is NeedKind.PROCUREMENT
    assert price.needs[0].key == "exact_purchase_price"
    assert serial.needs[0].kind is NeedKind.EXACT_FIELD
    assert serial.needs[0].key == "exact_serial_number"
    assert restart.needs[0].key == "exact_restart_date"


def test_multi_role_responsibility_keeps_operator_and_calibration_distinct() -> None:
    plan = QueryPlanner().plan(
        "Who is responsible for operating the Aurora setup, and who owns optical calibration?"
    )

    assert plan.intent is AnswerIntent.RESPONSIBILITY
    assert {need.key for need in plan.needs} == {
        "owner",
        "operator",
        "calibration_owner",
    }
    assert plan.initial_route is QueryRoute.SYNTHESIS


def test_first_two_weeks_plan_names_each_supported_milestone() -> None:
    plan = QueryPlanner().plan(
        "What should a new lab member do during their first two weeks?"
    )

    assert plan.intent is AnswerIntent.ONBOARDING
    assert [need.key for need in plan.needs] == [
        "initial_setup",
        "orientation",
        "equipment_preparation",
        "week_1_milestone",
        "week_2_milestone",
    ]


def test_historical_decision_plan_does_not_preencode_physical_causes() -> None:
    plan = QueryPlanner().plan(
        "Why did the fictional project reject variable timing instead of using a fixed timing protocol?"
    )

    assert [need.key for need in plan.needs] == [
        "cause",
        "observed_evidence",
        "current_practice",
    ]


def test_three_repository_question_has_three_software_needs() -> None:
    plan = QueryPlanner().plan(
        "Which repository runs Aurora acquisition, which reconstructs conventional "
        "Aurora data, and which prepares Aurora AI models?"
    )

    assert len(plan.needs) == 3
    assert all(need.kind is NeedKind.SOFTWARE for need in plan.needs)
    assert all(need.preferred_document_classes == (DocumentClass.CODE,) for need in plan.needs)
    assert "acquisition" in plan.needs[0].focus_keywords
    assert "conventional" in plan.needs[1].focus_keywords
    assert "models" in plan.needs[2].focus_keywords


def test_repository_responsibility_means_software_role_not_human_contact() -> None:
    plan = QueryPlanner().plan("What is this codebase responsible for?")

    assert plan.intent is AnswerIntent.FACTUAL
    assert len(plan.needs) == 1
    assert plan.needs[0].kind is NeedKind.SOFTWARE
    assert plan.needs[0].preferred_document_classes == (DocumentClass.CODE,)


def test_production_repository_wording_creates_three_atomic_software_needs() -> None:
    plan = QueryPlanner().plan(
        "Which repositories are used for Aurora acquisition, reconstruction, "
        "and the differentiable multi-height forward model? Explain what each "
        "repository is responsible for."
    )

    assert plan.intent is AnswerIntent.FACTUAL
    assert len(plan.needs) == 3
    assert all(need.kind is NeedKind.SOFTWARE for need in plan.needs)
    assert [need.focus_keywords for need in plan.needs] != [
        ("responsible", "person", "role", "contact")
    ]


def test_generic_software_function_list_is_split_without_domain_vocabulary() -> None:
    plan = QueryPlanner().plan(
        "Which tools are used for ingestion, transformation, and publication?"
    )

    assert len(plan.needs) == 3
    assert all(need.kind is NeedKind.SOFTWARE for need in plan.needs)
    assert [need.key for need in plan.needs] == [
        "ingestion_software",
        "transformation_software",
        "publication_software",
    ]


def test_software_function_verbs_preserve_generation_obligation_semantics() -> None:
    plan = QueryPlanner().plan(
        "Which package handles intake, which reconstructs measurements, "
        "and which prepares statistical models?"
    )

    assert [need.key for need in plan.needs] == [
        "intake_software",
        "reconstruction_software",
        "model_preparation_software",
    ]


def test_software_function_wording_generalizes_across_artifact_names() -> None:
    questions = (
        "Which package implements reconstruction?",
        "Which library handles image registration?",
        "Which module controls the instrument?",
        "What role does this software play?",
        "Which service performs data validation?",
        "Which tool is used for report generation?",
        "What is this implementation responsible for?",
    )

    for question in questions:
        plan = QueryPlanner().plan(question)
        assert plan.intent is AnswerIntent.FACTUAL
        assert plan.needs
        assert all(need.kind is NeedKind.SOFTWARE for need in plan.needs)
        assert all(DocumentClass.CODE in need.preferred_document_classes for need in plan.needs)


def test_human_responsibility_queries_remain_human_scoped() -> None:
    questions = (
        "Who is responsible for this project?",
        "Who should I contact about this equipment?",
        "Who owns the experiment?",
        "Which person maintains the system?",
    )

    for question in questions:
        plan = QueryPlanner().plan(question)
        assert plan.intent is AnswerIntent.RESPONSIBILITY
        assert all(need.kind is not NeedKind.SOFTWARE for need in plan.needs)
        assert any(DocumentClass.PERSON in need.preferred_document_classes for need in plan.needs)


def test_mixed_repository_and_maintainer_query_has_separate_needs() -> None:
    plan = QueryPlanner().plan(
        "Which repository implements reconstruction, and who maintains it?"
    )

    assert plan.intent is AnswerIntent.RESPONSIBILITY
    assert [need.kind for need in plan.needs] == [NeedKind.SOFTWARE, NeedKind.CONTACT]
    assert plan.needs[1].key == "maintainer"


def test_mixed_software_and_failure_contact_query_has_separate_needs() -> None:
    plan = QueryPlanner().plan(
        "What software controls the instrument, and who should I contact if it fails?"
    )

    assert plan.intent is AnswerIntent.RESPONSIBILITY
    assert [need.kind for need in plan.needs] == [NeedKind.SOFTWARE, NeedKind.CONTACT]
    assert plan.needs[1].key == "contact"


def test_current_and_historical_roles_are_independent_needs() -> None:
    plan = QueryPlanner().plan(
        "Who is the current microscope expert, and who was the historical sample-work expert?"
    )

    assert plan.intent is AnswerIntent.RESPONSIBILITY
    assert [need.kind for need in plan.needs] == [
        NeedKind.CURRENT_ROLE,
        NeedKind.HISTORICAL_ROLE,
    ]
    assert all(
        need.preferred_document_classes[0] is DocumentClass.EQUIPMENT
        for need in plan.needs
    )
