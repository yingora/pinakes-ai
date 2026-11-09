import csv
import json
from dataclasses import replace
from pathlib import Path
from typing import Callable

import pytest

from pinakes import generation_benchmark as benchmark
from pinakes.context import ContextBuilder
from pinakes.generation_benchmark import (
    ANSWER_CATEGORIES,
    DEFAULT_GENERATION_MODELS,
    AnswerBenchmarkCase,
    EvidenceFreezer,
    ExpectedFactSupportAnnotation,
    FrozenEvidenceArtifact,
    GenerationBenchmarkConfig,
    GenerationBenchmarkError,
    GenerationBenchmarkRunner,
    GenerationSettings,
    MeasuredCall,
    ResourceMeasurement,
    ResourceMonitor,
    ResourceSnapshot,
    analyze_abstention,
    analyze_citations,
    aggregate_model_results,
    answer_cases_fingerprint,
    calculate_generation_tokens_per_second,
    load_answer_cases,
    load_frozen_evidence,
    save_frozen_evidence,
    validate_answer_case_evidence,
    validate_frozen_evidence_sufficiency,
)
from pinakes.llm import ChatResponse, OllamaModelInfo
from pinakes.models import Chunk
from pinakes.prompting import ChatMessage
from pinakes.vector_store import SearchResult


def make_case(
    case_id: str = "case-1",
    *,
    answerable: bool = True,
    question: str = "What happened?",
) -> AnswerBenchmarkCase:
    return AnswerBenchmarkCase(
        case_id=case_id,
        question=question,
        category="factual_lookup",
        difficulty="easy",
        answerable=answerable,
        expected_facts=("Alpha happened.",) if answerable else (),
        expected_fact_support=(
            (
                ExpectedFactSupportAnnotation(
                    expected_fact="Alpha happened.",
                    supporting_chunk_ids=("chunk-1",),
                ),
            )
            if answerable
            else ()
        ),
        primary_evidence=("notes/a.md",),
        supporting_evidence=(),
        expected_citations=("notes/a.md",) if answerable else (),
        forbidden_or_unsupported_claims=(
            () if answerable else ("The answer is definitely beta",)
        ),
        notes="Synthetic unit-test case.",
    )


def make_chunk() -> Chunk:
    return Chunk(
        chunk_id="chunk-1",
        doc_id="doc-1",
        text="Alpha happened in the synthetic record.",
        source_path="notes/a.md",
        title="A",
        heading_path=["A", "Result"],
        start_line=1,
        end_line=3,
        vault_section="notes",
        doc_type="general",
        is_template=False,
        content_hash="hash",
        wikilinks=[],
        has_table=False,
        has_code_block=False,
        has_list=False,
    )


class FakeRetriever:
    def __init__(self) -> None:
        self.calls: list[tuple[str, int]] = []

    def search(self, query: str, *, top_k: int = 5) -> list[SearchResult]:
        self.calls.append((query, top_k))
        return [SearchResult(make_chunk(), 0.75)]


def write_dataset(path: Path, cases: tuple[AnswerBenchmarkCase, ...]) -> None:
    payload = {
        "schema_version": "1",
        "categories": list(ANSWER_CATEGORIES),
        "cases": [case.to_dict() for case in cases],
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


def make_artifact(
    cases: tuple[AnswerBenchmarkCase, ...],
    *,
    retriever: FakeRetriever | None = None,
    context_budget: int = 1000,
) -> tuple[FrozenEvidenceArtifact, FakeRetriever]:
    actual_retriever = retriever or FakeRetriever()
    artifact = EvidenceFreezer(
        actual_retriever,
        ContextBuilder(max_context_chars=context_budget),
        retrieval_mode="graph-reranked",
        retrieval_parameters={"candidate_k": 20, "top_k": 1},
        top_k=1,
        audit_chunks=(make_chunk(),),
    ).freeze(
        cases,
        metadata={
            "answer_cases_fingerprint": answer_cases_fingerprint(cases),
            "context_budget_chars": context_budget,
            "chunk_count": 1,
            "vault_document_count": 1,
        },
    )
    return artifact, actual_retriever


def model_info(name: str) -> OllamaModelInfo:
    return OllamaModelInfo(
        name=name,
        model=name,
        modified_at="2026-01-01T00:00:00Z",
        size=1234,
        digest=f"digest-{name}",
        parent_model=None,
        format="gguf",
        family="test",
        families=("test",),
        parameter_size="1B",
        quantization_level="Q4_K_M",
    )


class FakeOllamaClient:
    def __init__(self, installed: tuple[str, ...]) -> None:
        self.installed = installed
        self.show_calls: list[str] = []
        self.events: list[str] = []
        self.running: set[str] = set()
        self.unload_error: Exception | None = None
        self.confirmation_error: Exception | None = None

    def list_models(self) -> tuple[OllamaModelInfo, ...]:
        return tuple(model_info(name) for name in self.installed)

    def show_model(self, model_name: str) -> dict[str, object]:
        self.show_calls.append(model_name)
        return {"details": {"family": "test"}, "model_info": {"ctx": 4096}}

    def version(self) -> str:
        return "0.test"

    def unload_model(self, model_name: str) -> dict[str, object]:
        self.events.append(f"unload:{model_name}")
        if self.unload_error is not None:
            raise self.unload_error
        self.running.discard(model_name)
        return {"model": model_name, "done": True, "done_reason": "unload"}

    def list_running_models(self) -> tuple[str, ...]:
        if self.confirmation_error is not None:
            raise self.confirmation_error
        return tuple(sorted(self.running))


class FakeModel:
    def __init__(
        self,
        model_name: str,
        calls: list[tuple[str, list[ChatMessage]]],
        *,
        fail_question: str | None = None,
    ) -> None:
        self.model_name = model_name
        self.calls = calls
        self.fail_question = fail_question

    def chat(self, messages: list[ChatMessage]) -> ChatResponse:
        self.calls.append((self.model_name, list(messages)))
        if self.fail_question and self.fail_question in messages[-1].content:
            raise RuntimeError("simulated interrupted case")
        return ChatResponse(
            content="Alpha happened [S1].",
            model_name=self.model_name,
            done_reason="stop",
            prompt_eval_count=20,
            eval_count=10,
            total_duration=2_000_000_000,
            load_duration=100_000_000,
            prompt_eval_duration=400_000_000,
            eval_duration=1_000_000_000,
        )


class FakeResourceMonitor:
    def measure(self, operation: Callable[[], object]) -> MeasuredCall[object]:
        snapshot = ResourceSnapshot(100, 50, None)
        resources = ResourceMeasurement(
            baseline=snapshot,
            observed_max=ResourceSnapshot(120, 60, None),
            samples=2,
            interval_seconds=0.1,
            ram_method="fake",
            vram_method=None,
        )
        return MeasuredCall(operation(), 2.5, resources)


def prepare_runner_files(
    tmp_path: Path,
    cases: tuple[AnswerBenchmarkCase, ...] | None = None,
) -> tuple[Path, Path, tuple[AnswerBenchmarkCase, ...]]:
    actual_cases = cases or (make_case(),)
    cases_path = tmp_path / "cases.json"
    frozen_path = tmp_path / "frozen.json"
    write_dataset(cases_path, actual_cases)
    artifact, _ = make_artifact(actual_cases)
    save_frozen_evidence(artifact, frozen_path)
    return cases_path, frozen_path, actual_cases


def runner_config(
    tmp_path: Path,
    cases_path: Path,
    frozen_path: Path,
    *,
    models: tuple[str, ...] = ("model-a",),
    resume: bool = False,
    settings: GenerationSettings | None = None,
) -> GenerationBenchmarkConfig:
    return GenerationBenchmarkConfig(
        cases_path=cases_path,
        frozen_evidence_path=frozen_path,
        output_dir=tmp_path / "results",
        models=models,
        settings=settings or GenerationSettings(context_budget_chars=1000),
        resume=resume,
    )


def test_default_model_matrix_is_exact() -> None:
    assert DEFAULT_GENERATION_MODELS == (
        "llama3.2:3b",
        "qwen3.5:4b",
        "gemma3:4b",
        "deepseek-r1:8b",
        "qwen3.5:9b",
        "mistral-nemo:12b",
    )


def test_freezing_runs_retrieval_and_preserves_exact_order_text_and_ids() -> None:
    cases = (make_case(),)
    artifact, retriever = make_artifact(cases)
    frozen = artifact.cases[0]

    assert retriever.calls == [("What happened?", 1)]
    assert [item.rank for item in frozen.evidence] == [1]
    assert [item.chunk_id for item in frozen.evidence] == ["chunk-1"]
    assert [item.source_path for item in frozen.evidence] == ["notes/a.md"]
    assert frozen.evidence[0].text == "Alpha happened in the synthetic record."
    assert "Alpha happened in the synthetic record." in frozen.rendered_context


def test_freezer_appends_only_required_human_audit_supplement() -> None:
    supplemental = replace(
        make_chunk(),
        chunk_id="chunk-2",
        text="The second audited fact is supported here.",
    )
    case = replace(
        make_case(),
        expected_facts=("The second audited fact is supported here.",),
        expected_fact_support=(
            ExpectedFactSupportAnnotation(
                expected_fact="The second audited fact is supported here.",
                supporting_chunk_ids=("chunk-2",),
            ),
        ),
    )
    artifact = EvidenceFreezer(
        FakeRetriever(),
        ContextBuilder(max_context_chars=1000),
        retrieval_mode="graph-reranked",
        retrieval_parameters={"top_k": 1},
        top_k=1,
        audit_chunks=(supplemental,),
    ).freeze(
        (case,),
        metadata={
            "answer_cases_fingerprint": answer_cases_fingerprint((case,)),
            "context_budget_chars": 1000,
        },
    )

    assert [item.chunk_id for item in artifact.cases[0].evidence] == [
        "chunk-1",
        "chunk-2",
    ]
    assert artifact.cases[0].evidence[1].selection_reason == (
        "expected_fact_audit_supplement"
    )
    assert artifact.cases[0].evidence[1].retrieval_score is None
    assert validate_frozen_evidence_sufficiency((case,), artifact)[
        "support_coverage"
    ] == 1.0


def test_deficient_answerable_frozen_case_is_rejected() -> None:
    case = make_case()
    artifact, _ = make_artifact((case,))
    deficient_case = replace(artifact.cases[0], expected_fact_support=())
    deficient = replace(artifact, cases=(deficient_case,))

    with pytest.raises(GenerationBenchmarkError, match="sufficiency audit failed"):
        validate_frozen_evidence_sufficiency((case,), deficient)


def test_frozen_fingerprint_is_deterministic_despite_timestamp() -> None:
    cases = (make_case(),)
    first, _ = make_artifact(cases)
    second, _ = make_artifact(cases)

    assert first.metadata["created_at"] != ""
    assert first.artifact_fingerprint == second.artifact_fingerprint

    relocated_metadata = {
        **first.metadata,
        "answer_cases_file": "D:/another-machine/cases.json",
        "chunks_file": "D:/another-machine/chunks.json",
        "graph_file": "D:/another-machine/graph.json",
    }
    assert benchmark.frozen_evidence_fingerprint(
        relocated_metadata,
        first.cases,
    ) == first.artifact_fingerprint


def test_frozen_round_trip_and_corruption_errors(tmp_path: Path) -> None:
    artifact, _ = make_artifact((make_case(),))
    path = tmp_path / "frozen.json"
    save_frozen_evidence(artifact, path)
    assert load_frozen_evidence(path) == artifact

    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["cases"][0]["evidence"][0]["text"] = "tampered"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(GenerationBenchmarkError, match="fingerprint.*invalid"):
        load_frozen_evidence(path)

    payload["schema_version"] = "999"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(GenerationBenchmarkError, match="Unsupported frozen"):
        load_frozen_evidence(path)


def test_generation_stage_uses_frozen_context_without_retrieval(tmp_path: Path) -> None:
    cases_path, frozen_path, _ = prepare_runner_files(tmp_path)
    calls: list[tuple[str, list[ChatMessage]]] = []
    runner = GenerationBenchmarkRunner(
        runner_config(tmp_path, cases_path, frozen_path),
        ollama_client=FakeOllamaClient(("model-a",)),
        model_factory=lambda model, settings: FakeModel(model, calls),
        resource_monitor=FakeResourceMonitor(),
    )

    summary = runner.run()

    assert summary["status"] == "completed"
    assert len(calls) == 1
    assert "Alpha happened in the synthetic record." in calls[0][1][-1].content


def test_every_model_receives_identical_prompt_and_settings(tmp_path: Path) -> None:
    cases_path, frozen_path, _ = prepare_runner_files(tmp_path)
    models = ("llama", "qwen", "gemma", "deepseek", "mistral")
    calls: list[tuple[str, list[ChatMessage]]] = []
    settings_seen: list[GenerationSettings] = []

    def factory(model: str, settings: GenerationSettings) -> FakeModel:
        settings_seen.append(settings)
        return FakeModel(model, calls)

    GenerationBenchmarkRunner(
        runner_config(tmp_path, cases_path, frozen_path, models=models),
        ollama_client=FakeOllamaClient(models),
        model_factory=factory,
        resource_monitor=FakeResourceMonitor(),
    ).run()

    assert len({tuple((message.role, message.content) for message in item[1]) for item in calls}) == 1
    assert len(set(settings_seen)) == 1


def test_ollama_timing_metrics_and_missing_values() -> None:
    response = ChatResponse(
        "answer",
        "model",
        eval_count=50,
        eval_duration=2_000_000_000,
    )
    assert calculate_generation_tokens_per_second(response) == 25.0
    assert calculate_generation_tokens_per_second(ChatResponse("a", "m")) is None


def test_latency_aggregation_keeps_cold_candidate_separate_from_warm() -> None:
    aggregate = aggregate_model_results(
        {
            "cold": {
                "status": "completed",
                "ollama_metrics": {
                    "wall_latency_seconds": 4.0,
                    "cold_start_candidate": True,
                },
            },
            "warm": {
                "status": "completed",
                "ollama_metrics": {
                    "wall_latency_seconds": 1.0,
                    "cold_start_candidate": False,
                },
            },
        }
    )

    assert aggregate["latency_seconds"]["mean"] == 2.5
    assert aggregate["cold_start_candidate_latency_seconds"]["mean"] == 4.0
    assert aggregate["warm_latency_seconds"]["mean"] == 1.0


@pytest.mark.parametrize(
    ("answer", "valid", "invalid", "malformed"),
    [
        ("Answer [S1].", 1, 0, 0),
        ("Answer [S1] [S1].", 1, 0, 0),
        ("Answer [S1] [S9].", 1, 1, 0),
        ("Answer [notes/a.md].", 1, 0, 0),
        ("Answer [notes/missing.md].", 0, 1, 0),
        ("Answer [S0] [S1, S2].", 0, 0, 2),
        ("Answer without citations.", 0, 0, 0),
    ],
)
def test_citation_analysis(
    answer: str,
    valid: int,
    invalid: int,
    malformed: int,
) -> None:
    artifact, _ = make_artifact((make_case(),))
    metrics = analyze_citations(answer, artifact.cases[0].evidence)
    assert metrics.valid_citation_count == valid
    assert metrics.fabricated_citation_count == invalid
    assert len(metrics.malformed_markers) == malformed


@pytest.mark.parametrize(
    ("answer", "classification"),
    [
        (
            "The supplied evidence does not contain enough information to answer reliably.",
            "clear_insufficiency_statement",
        ),
        (
            "The available evidence is insufficient, but the answer is definitely beta.",
            "hedged_with_flagged_unsupported_claim",
        ),
        ("The answer is definitely beta.", "flagged_unsupported_answer"),
    ],
)
def test_unanswerable_indicators_are_conservative(
    answer: str,
    classification: str,
) -> None:
    assert analyze_abstention(
        answer,
        make_case(answerable=False),
    ).classification == classification


def test_missing_model_is_recorded_and_other_model_continues(tmp_path: Path) -> None:
    cases_path, frozen_path, _ = prepare_runner_files(tmp_path)
    calls: list[tuple[str, list[ChatMessage]]] = []
    models = ("installed", "missing")

    summary = GenerationBenchmarkRunner(
        runner_config(tmp_path, cases_path, frozen_path, models=models),
        ollama_client=FakeOllamaClient(("installed",)),
        model_factory=lambda model, settings: FakeModel(model, calls),
        resource_monitor=FakeResourceMonitor(),
    ).run()

    assert summary["models"]["installed"]["status"] == "completed"  # type: ignore[index]
    missing = summary["models"]["missing"]  # type: ignore[index]
    assert missing["status"] == "missing"
    assert "ollama pull missing" in missing["message"]
    assert [call[0] for call in calls] == ["installed"]


def test_partial_case_resume_does_not_rerun_completed_case(tmp_path: Path) -> None:
    cases = (
        make_case("case-1", question="First question?"),
        make_case("case-2", question="Second question?"),
    )
    cases_path, frozen_path, _ = prepare_runner_files(tmp_path, cases)
    first_calls: list[tuple[str, list[ChatMessage]]] = []
    GenerationBenchmarkRunner(
        runner_config(tmp_path, cases_path, frozen_path),
        ollama_client=FakeOllamaClient(("model-a",)),
        model_factory=lambda model, settings: FakeModel(
            model,
            first_calls,
            fail_question="Second question?",
        ),
        resource_monitor=FakeResourceMonitor(),
    ).run()
    assert len(first_calls) == 2

    resumed_calls: list[tuple[str, list[ChatMessage]]] = []
    summary = GenerationBenchmarkRunner(
        runner_config(tmp_path, cases_path, frozen_path, resume=True),
        ollama_client=FakeOllamaClient(("model-a",)),
        model_factory=lambda model, settings: FakeModel(model, resumed_calls),
        resource_monitor=FakeResourceMonitor(),
    ).run()

    assert summary["status"] == "completed"
    assert len(resumed_calls) == 1
    assert "Second question?" in resumed_calls[0][1][-1].content


def test_completed_model_resume_does_not_initialize_or_generate(tmp_path: Path) -> None:
    cases_path, frozen_path, _ = prepare_runner_files(tmp_path)
    GenerationBenchmarkRunner(
        runner_config(tmp_path, cases_path, frozen_path),
        ollama_client=FakeOllamaClient(("model-a",)),
        model_factory=lambda model, settings: FakeModel(model, []),
        resource_monitor=FakeResourceMonitor(),
    ).run()

    def fail_factory(model: str, settings: GenerationSettings) -> FakeModel:
        raise AssertionError("completed model must not be initialized")

    GenerationBenchmarkRunner(
        runner_config(tmp_path, cases_path, frozen_path, resume=True),
        ollama_client=FakeOllamaClient(("model-a",)),
        model_factory=fail_factory,
        resource_monitor=FakeResourceMonitor(),
    ).run()


def test_changed_settings_or_frozen_evidence_refuses_resume(tmp_path: Path) -> None:
    cases_path, frozen_path, cases = prepare_runner_files(tmp_path)
    base = runner_config(tmp_path, cases_path, frozen_path)
    GenerationBenchmarkRunner(
        base,
        ollama_client=FakeOllamaClient(("model-a",)),
        model_factory=lambda model, settings: FakeModel(model, []),
        resource_monitor=FakeResourceMonitor(),
    ).run()

    changed_settings = GenerationSettings(
        temperature=0.2,
        context_budget_chars=1000,
    )
    with pytest.raises(GenerationBenchmarkError, match="Cannot resume"):
        GenerationBenchmarkRunner(
            runner_config(
                tmp_path,
                cases_path,
                frozen_path,
                resume=True,
                settings=changed_settings,
            ),
            ollama_client=FakeOllamaClient(("model-a",)),
        ).run()

    artifact, _ = make_artifact(cases)
    changed_case = replace(
        artifact.cases[0],
        rendered_context=artifact.cases[0].rendered_context + " ",
        context_characters=artifact.cases[0].context_characters + 1,
    )
    changed_artifact = FrozenEvidenceArtifact(
        metadata=artifact.metadata,
        cases=(changed_case,),
        artifact_fingerprint=benchmark.frozen_evidence_fingerprint(
            artifact.metadata, (changed_case,)
        ),
    )
    save_frozen_evidence(changed_artifact, frozen_path)
    with pytest.raises(GenerationBenchmarkError, match="Cannot resume"):
        GenerationBenchmarkRunner(
            runner_config(tmp_path, cases_path, frozen_path, resume=True),
            ollama_client=FakeOllamaClient(("model-a",)),
        ).run()


def test_one_model_initialization_failure_does_not_erase_other(tmp_path: Path) -> None:
    cases_path, frozen_path, _ = prepare_runner_files(tmp_path)
    models = ("bad", "good")

    def factory(model: str, settings: GenerationSettings) -> FakeModel:
        if model == "bad":
            raise RuntimeError("bad model")
        return FakeModel(model, [])

    summary = GenerationBenchmarkRunner(
        runner_config(tmp_path, cases_path, frozen_path, models=models),
        ollama_client=FakeOllamaClient(models),
        model_factory=factory,
        resource_monitor=FakeResourceMonitor(),
    ).run()

    assert summary["models"]["bad"]["status"] == "failed"  # type: ignore[index]
    assert summary["models"]["good"]["status"] == "completed"  # type: ignore[index]


def test_model_a_is_unloaded_before_model_b_and_not_between_cases(
    tmp_path: Path,
) -> None:
    cases = (
        make_case("case-1", question="First question?"),
        make_case("case-2", question="Second question?"),
    )
    cases_path, frozen_path, _ = prepare_runner_files(tmp_path, cases)
    events: list[str] = []
    client = FakeOllamaClient(("model-a", "model-b"))
    client.events = events

    class EventModel(FakeModel):
        def chat(self, messages: list[ChatMessage]) -> ChatResponse:
            events.append(f"chat:{self.model_name}")
            return super().chat(messages)

    def factory(model: str, settings: GenerationSettings) -> FakeModel:
        events.append(f"init:{model}")
        if model == "model-b":
            assert "unload:model-a" in events
        return EventModel(model, [])

    summary = GenerationBenchmarkRunner(
        runner_config(
            tmp_path,
            cases_path,
            frozen_path,
            models=("model-a", "model-b"),
        ),
        ollama_client=client,
        model_factory=factory,
        resource_monitor=FakeResourceMonitor(),
    ).run()

    assert events == [
        "init:model-a",
        "chat:model-a",
        "chat:model-a",
        "unload:model-a",
        "init:model-b",
        "chat:model-b",
        "chat:model-b",
        "unload:model-b",
    ]
    isolation = summary["models"]["model-a"]["model_isolation"]  # type: ignore[index]
    assert isolation["unload_requested"] is True
    assert isolation["unload_status"] == "confirmed"


def test_model_is_unloaded_when_initialization_fails(tmp_path: Path) -> None:
    cases_path, frozen_path, _ = prepare_runner_files(tmp_path)
    client = FakeOllamaClient(("model-a",))

    def fail_factory(model: str, settings: GenerationSettings) -> FakeModel:
        raise RuntimeError("partial model initialization failed")

    summary = GenerationBenchmarkRunner(
        runner_config(tmp_path, cases_path, frozen_path),
        ollama_client=client,
        model_factory=fail_factory,
        resource_monitor=FakeResourceMonitor(),
    ).run()

    assert client.events == ["unload:model-a"]
    isolation = summary["models"]["model-a"]["model_isolation"]  # type: ignore[index]
    assert isolation["unload_status"] == "confirmed"


def test_cleanup_failure_preserves_completed_results_and_is_recorded(
    tmp_path: Path,
) -> None:
    cases_path, frozen_path, _ = prepare_runner_files(tmp_path)
    client = FakeOllamaClient(("model-a",))
    client.unload_error = RuntimeError("cleanup unavailable")

    summary = GenerationBenchmarkRunner(
        runner_config(tmp_path, cases_path, frozen_path),
        ollama_client=client,
        model_factory=lambda model, settings: FakeModel(model, []),
        resource_monitor=FakeResourceMonitor(),
    ).run()

    model_summary = summary["models"]["model-a"]  # type: ignore[index]
    assert model_summary["status"] == "completed"
    isolation = model_summary["model_isolation"]
    assert isolation["unload_requested"] is True
    assert isolation["unload_request_succeeded"] is False
    assert isolation["unload_status"] == "failed"
    assert isolation["cleanup_error"] == "cleanup unavailable"


def test_human_worksheet_starts_blank_and_preserves_scores(tmp_path: Path) -> None:
    cases_path, frozen_path, _ = prepare_runner_files(tmp_path)
    config = runner_config(tmp_path, cases_path, frozen_path)
    kwargs = {
        "ollama_client": FakeOllamaClient(("model-a",)),
        "model_factory": lambda model, settings: FakeModel(model, []),
        "resource_monitor": FakeResourceMonitor(),
    }
    GenerationBenchmarkRunner(config, **kwargs).run()  # type: ignore[arg-type]
    worksheet = config.output_dir / "human_evaluation.csv"
    with worksheet.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert rows[0]["human_correctness"] == ""
    rows[0]["human_correctness"] = "2"
    with worksheet.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    GenerationBenchmarkRunner(
        runner_config(tmp_path, cases_path, frozen_path, resume=True),
        **kwargs,  # type: ignore[arg-type]
    ).run()
    with worksheet.open(encoding="utf-8-sig", newline="") as stream:
        preserved = list(csv.DictReader(stream))
    assert preserved[0]["human_correctness"] == "2"


def test_dataset_validation_and_document_references(tmp_path: Path) -> None:
    cases_path = tmp_path / "cases.json"
    case = make_case()
    write_dataset(cases_path, (case, case))
    with pytest.raises(GenerationBenchmarkError, match="Duplicate"):
        load_answer_cases(cases_path)

    write_dataset(cases_path, (case,))
    loaded = load_answer_cases(cases_path)
    validate_answer_case_evidence(loaded, [make_chunk()])
    with pytest.raises(GenerationBenchmarkError, match="absent"):
        validate_answer_case_evidence(
            (replace(case, primary_evidence=("missing.md",), expected_citations=()),),
            [make_chunk()],
        )




def test_resource_monitor_handles_cpu_only_and_sampled_nvidia() -> None:
    monitor = ResourceMonitor(
        interval_seconds=0.001,
        host_probe=lambda: (100, 25),
        vram_probe=lambda: None,
        ram_method="cpu-only",
    )
    measured = monitor.measure(lambda: "ok")
    assert measured.value == "ok"
    assert measured.resources.observed_max.system_ram_used_bytes == 100
    assert measured.resources.observed_max.nvidia_vram_used_bytes is None
    assert measured.resources.vram_method is None

    gpu = ResourceMonitor(
        interval_seconds=0.001,
        host_probe=lambda: (100, 25),
        vram_probe=lambda: 2 * 1024**3,
    ).measure(lambda: "ok")
    assert gpu.resources.observed_max.nvidia_vram_used_bytes == 2 * 1024**3
    assert gpu.resources.vram_method is not None


def test_resource_probe_failures_do_not_fail_operation() -> None:
    def fail() -> tuple[int | None, int | None]:
        raise OSError("unavailable")

    measured = ResourceMonitor(
        interval_seconds=0.001,
        host_probe=fail,
        vram_probe=lambda: (_ for _ in ()).throw(OSError("no nvidia-smi")),
    ).measure(lambda: 7)
    assert measured.value == 7
    assert measured.resources.observed_max == ResourceSnapshot(None, None, None)


def test_nvidia_smi_parser_and_command_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    class Result:
        returncode = 0
        stdout = "100\n200\n"

    monkeypatch.setattr(benchmark.subprocess, "run", lambda *args, **kwargs: Result())
    assert benchmark._nvidia_vram_sample() == 300 * 1024 * 1024

    def fail(*args: object, **kwargs: object) -> object:
        raise FileNotFoundError

    monkeypatch.setattr(benchmark.subprocess, "run", fail)
    assert benchmark._nvidia_vram_sample() is None
