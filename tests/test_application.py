from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from pinakes import application
import pinakes.config as config_module
from pinakes.answering import AnswerGenerator, AnswerResult, SourceCitation
from pinakes.adaptive_retrieval import AdaptiveRetriever
from pinakes.application import (
    GenerationFailure,
    KnowledgeBaseState,
    LocalModelState,
    LocalModelStatus,
    PinakesApplication,
    RetrievalFailure,
    build_answer_generator,
    check_local_model,
)
from pinakes.config import (
    ApplicationConfig,
    load_application_config,
    save_application_config,
)
from pinakes.context import EvidenceContext, EvidenceSource
from pinakes.coverage_enforcement import CoverageEnforcementError
from pinakes.graph_models import KnowledgeGraph
from pinakes.incremental import UpdateReport
from pinakes.index_state import (
    DocumentIndexState,
    IndexConfiguration,
    IndexState,
    save_index_state,
)
from pinakes.llm import LLMConnectionError, LLMResponseError
from pinakes.prompting import GroundedPromptBuilder
from pinakes.retrieval import HybridRetriever, RerankedRetriever
from pinakes.role_scope import RoleScopeAwareRetriever
from pinakes.search_text import SEARCH_TEXT_VERSION
from pinakes.vector_store import INDEX_SCHEMA_VERSION


def ready_model(_: ApplicationConfig) -> LocalModelStatus:
    return LocalModelStatus(LocalModelState.READY, "Local model ready", "ready")


def report(
    *,
    added: tuple[str, ...] = (),
    modified: tuple[str, ...] = (),
    deleted: tuple[str, ...] = (),
    unchanged: tuple[str, ...] = ("note.md",),
    embedded: int = 0,
    rebuild: bool = False,
) -> UpdateReport:
    return UpdateReport(
        added_documents=added,
        modified_documents=modified,
        deleted_documents=deleted,
        unchanged_documents=unchanged,
        removed_chunks=0,
        embedded_chunks=embedded,
        total_documents=1,
        total_chunks=1,
        graph_nodes=1,
        graph_edges=0,
        unresolved_links=0,
        rebuild=rebuild,
    )


class FakeIndexer:
    def __init__(self, result: UpdateReport) -> None:
        self.result = result
        self.calls: list[dict[str, Any]] = []

    def update(self, vault: Path, **kwargs: Any) -> UpdateReport:
        self.calls.append({"vault": vault, **kwargs})
        return self.result


def configured_runtime(tmp_path: Path) -> ApplicationConfig:
    tmp_path.mkdir(parents=True, exist_ok=True)
    vault = tmp_path / "vault"
    vault.mkdir()
    (vault / "note.md").write_text("# Note\nEvidence", encoding="utf-8")
    config = ApplicationConfig(vault_path=vault, runtime_root=tmp_path)
    config.chunks_path.parent.mkdir(parents=True)
    config.chunks_path.write_text('{"documents": [], "chunks": []}', encoding="utf-8")
    config.persist_dir.mkdir(parents=True)
    config.graph_path.write_text("{}", encoding="utf-8")
    save_index_state(
        IndexState(
            configuration=index_configuration(config),
            documents={
                "note.md": DocumentIndexState("hash", "doc", ("chunk",)),
            },
            last_successful_update="2026-08-22T00:00:00Z",
            vault_root=str(vault.resolve()),
        ),
        config.state_path,
    )
    return config


def index_configuration(config: ApplicationConfig) -> IndexConfiguration:
    return IndexConfiguration.create(
        index_schema_version=INDEX_SCHEMA_VERSION,
        search_text_version=SEARCH_TEXT_VERSION,
        embedding_model=config.embedding_model,
        collection_name=config.collection_name,
        max_chunk_chars=config.max_chunk_chars,
        overlap_chars=config.overlap_chars,
        include_extensionless=config.include_extensionless,
    )


def make_result() -> AnswerResult:
    evidence = EvidenceSource(
        label="S1",
        chunk_id="chunk",
        source_path="note.md",
        title="Note",
        heading_path=("Note",),
        start_line=1,
        end_line=2,
        text="Evidence",
        retrieval_score=1.0,
    )
    context = EvidenceContext((evidence,), "[S1]\nEvidence", 13, False)
    citation = SourceCitation("S1", "note.md", ("Note",), 1, 2, "chunk")
    return AnswerResult(
        question="Question?",
        answer="Answer [S1].",
        citations=(citation,),
        all_sources=(citation,),
        unknown_citation_labels=(),
        model_name="qwen3.5:4b",
        evidence_truncated=False,
        evidence_context=context,
    )


def test_configuration_defaults_match_canonical_backend(tmp_path: Path) -> None:
    config = ApplicationConfig(runtime_root=tmp_path)

    assert config.vault_path is None
    assert config.runtime_root == tmp_path.resolve()
    assert config.chunks_path == tmp_path.resolve() / "output" / "chunks.json"
    assert config.persist_dir == tmp_path.resolve() / ".pinakes" / "index"
    assert config.graph_path == tmp_path.resolve() / ".pinakes" / "graph.json"
    assert config.state_path == tmp_path.resolve() / ".pinakes" / "index-state.json"
    assert config.journal_path == tmp_path.resolve() / ".pinakes" / "update-journal.json"
    assert config.model_cache_dir == (
        tmp_path.resolve() / ".pinakes" / "models" / "huggingface"
    )
    assert config.startup_log_path == (
        tmp_path.resolve() / ".pinakes" / "logs" / "pinakes-startup.log"
    )
    assert config.vault_kind == "laboratory"
    assert config.collection_name == "pinakes_chunks"
    assert config.embedding_model == "sentence-transformers/all-MiniLM-L6-v2"
    assert config.reranker_model == "cross-encoder/ms-marco-MiniLM-L-6-v2"
    assert config.ollama_model == "qwen3.5:4b"
    assert config.ollama_url == "http://localhost:11434"
    assert config.retrieval_mode == "graph-reranked"
    assert config.coverage_enforcement_enabled is False
    assert config.top_k == 5
    assert isinstance(hash(config), int)
    assert "pinakes-test" not in json.dumps(config.to_dict()).casefold()


def test_configuration_round_trip_paths_and_url_normalization(tmp_path: Path) -> None:
    config = ApplicationConfig(
        vault_path=str(tmp_path / "vault"),  # type: ignore[arg-type]
        runtime_root=str(tmp_path / "runtime"),  # type: ignore[arg-type]
        ollama_url="http://localhost:11434///",
    )
    path = tmp_path / "app-config.json"

    save_application_config(config, path)
    loaded = load_application_config(path)

    assert loaded == config
    assert loaded.vault_path == (tmp_path / "vault").resolve()
    assert loaded.runtime_root == (tmp_path / "runtime").resolve()
    assert loaded.ollama_url == "http://localhost:11434"
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["vault_path"] == str((tmp_path / "vault").resolve())
    assert payload["runtime_root"] == str((tmp_path / "runtime").resolve())
    assert not list(tmp_path.glob(".app-config.json.*.tmp"))


def test_configuration_migrates_schema_one_as_laboratory_mode(tmp_path: Path) -> None:
    payload = ApplicationConfig(runtime_root=tmp_path).to_dict()
    payload["schema_version"] = "1"
    payload.pop("vault_kind")

    loaded = ApplicationConfig.from_dict(payload)

    assert loaded.vault_kind == "laboratory"
    assert loaded.to_dict()["schema_version"] == "4"


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"retrieval_mode": "dense"}, "retrieval_mode"),
        ({"top_k": 0}, "top_k"),
        ({"candidate_k": 0}, "candidate_k"),
        ({"rerank_candidate_k": 0}, "rerank_candidate_k"),
        ({"graph_depth": -1}, "graph_depth"),
        ({"max_context_chars": 0}, "max_context_chars"),
        ({"max_chunk_chars": 0}, "max_chunk_chars"),
        ({"overlap_chars": -1}, "overlap_chars"),
        ({"ollama_timeout": 0}, "ollama_timeout"),
        ({"ollama_timeout": float("nan")}, "ollama_timeout"),
        ({"temperature": -0.1}, "temperature"),
        ({"temperature": 2.1}, "temperature"),
        ({"temperature": float("nan")}, "temperature"),
        ({"ollama_url": "localhost:11434"}, "ollama_url"),
        ({"ollama_model": " "}, "ollama_model"),
        ({"embedding_model": " "}, "embedding_model"),
        ({"coverage_enforcement_enabled": "yes"}, "coverage_enforcement_enabled"),
        ({"vault_kind": "production-demo"}, "vault_kind"),
    ],
)
def test_configuration_validation(
    tmp_path: Path,
    overrides: dict[str, object],
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        ApplicationConfig(runtime_root=tmp_path, **overrides)  # type: ignore[arg-type]


def test_configuration_loader_rejects_malformed_or_incomplete_data(
    tmp_path: Path,
) -> None:
    path = tmp_path / "app-config.json"
    path.write_text("{bad", encoding="utf-8")
    with pytest.raises(ValueError, match="Could not parse"):
        load_application_config(path)

    payload = ApplicationConfig(runtime_root=tmp_path).to_dict()
    payload.pop("ollama_model")
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="ollama_model"):
        load_application_config(path)

    payload["ollama_model"] = "model"
    payload["schema_version"] = "unsupported"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="schema version"):
        load_application_config(path)


def test_configuration_save_uses_atomic_json_writer(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[tuple[Path, object]] = []
    monkeypatch.setattr(
        config_module,
        "atomic_write_json",
        lambda path, payload: seen.append((Path(path), payload)),
    )
    config = ApplicationConfig(runtime_root=tmp_path)
    path = tmp_path / "app-config.json"

    result = save_application_config(config, path)

    assert result == path.resolve()
    assert seen == [(path, config.to_dict())]


def test_missing_configuration_and_missing_vault_are_clean_states(tmp_path: Path) -> None:
    unconfigured = PinakesApplication(
        ApplicationConfig(runtime_root=tmp_path),
        model_checker=ready_model,
    ).ensure_knowledge_base_ready()
    missing = PinakesApplication(
        ApplicationConfig(vault_path=tmp_path / "missing", runtime_root=tmp_path),
        model_checker=ready_model,
    ).ensure_knowledge_base_ready()

    assert unconfigured.state is KnowledgeBaseState.UNCONFIGURED
    assert "Administrator setup" in unconfigured.user_message
    assert missing.state is KnowledgeBaseState.VAULT_MISSING


def test_missing_index_requires_explicit_initial_build(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    vault.mkdir()
    fake = FakeIndexer(report(rebuild=True))
    app = PinakesApplication(
        ApplicationConfig(vault_path=vault, runtime_root=tmp_path),
        indexer_factory=lambda config: fake,  # type: ignore[arg-type]
        model_checker=ready_model,
    )

    status = app.ensure_knowledge_base_ready()

    assert status.state is KnowledgeBaseState.INITIAL_SETUP_REQUIRED
    assert fake.calls == []
    built = app.rebuild_index()
    assert built.ready
    assert fake.calls[0]["rebuild"] is True


@pytest.mark.parametrize("artifact", ("chunks", "index", "graph"))
def test_missing_required_index_artifact_requires_maintenance_without_rebuild(
    tmp_path: Path,
    artifact: str,
) -> None:
    config = configured_runtime(tmp_path)
    paths = {
        "chunks": config.chunks_path,
        "index": config.persist_dir,
        "graph": config.graph_path,
    }
    missing_path = paths[artifact]
    if missing_path.is_dir():
        missing_path.rmdir()
    else:
        missing_path.unlink()
    factory_calls: list[ApplicationConfig] = []
    app = PinakesApplication(
        config,
        indexer_factory=lambda value: factory_calls.append(value),  # type: ignore[arg-type,return-value]
        model_checker=ready_model,
    )

    status = app.ensure_knowledge_base_ready()

    assert status.state is KnowledgeBaseState.MAINTENANCE_REQUIRED
    assert str(missing_path) in status.admin_message
    assert "contact the Pinakes administrator" in status.user_message
    assert factory_calls == []


def test_unchanged_vault_uses_incremental_path_without_embedding(tmp_path: Path) -> None:
    config = configured_runtime(tmp_path)
    fake = FakeIndexer(report(embedded=0))
    app = PinakesApplication(
        config,
        indexer_factory=lambda config: fake,  # type: ignore[arg-type]
        model_checker=ready_model,
    )

    status = app.ensure_knowledge_base_ready()
    cached = app.ensure_knowledge_base_ready()

    assert status.state is KnowledgeBaseState.READY
    assert status.update_report is not None
    assert status.update_report.embedded_chunks == 0
    assert len(fake.calls) == 1
    assert fake.calls[0]["rebuild"] is False
    assert cached is status


def test_read_only_knowledge_inspection_does_not_invoke_indexer(tmp_path: Path) -> None:
    config = configured_runtime(tmp_path)
    factory_calls: list[ApplicationConfig] = []
    application = PinakesApplication(
        config,
        indexer_factory=lambda value: factory_calls.append(value),  # type: ignore[arg-type,return-value]
        model_checker=ready_model,
    )

    status = application.inspect_knowledge_base()

    assert status.state is KnowledgeBaseState.READY
    assert factory_calls == []


def test_changed_vault_invokes_existing_incremental_update(tmp_path: Path) -> None:
    config = configured_runtime(tmp_path)
    fake = FakeIndexer(
        report(modified=("note.md",), unchanged=(), embedded=1)
    )
    app = PinakesApplication(
        config,
        indexer_factory=lambda config: fake,  # type: ignore[arg-type]
        model_checker=ready_model,
    )

    status = app.ensure_knowledge_base_ready()

    assert status.state is KnowledgeBaseState.UPDATED
    assert status.update_report is not None
    assert status.update_report.modified_documents == ("note.md",)
    assert fake.calls[0]["rebuild"] is False


def test_incompatible_or_interrupted_state_never_rebuilds(tmp_path: Path) -> None:
    config = configured_runtime(tmp_path)
    incompatible = replace(
        load_application_config_from(config),
        embedding_model="different-model",
    )
    factory_calls: list[ApplicationConfig] = []
    app = PinakesApplication(
        incompatible,
        indexer_factory=lambda value: factory_calls.append(value),  # type: ignore[arg-type,return-value]
        model_checker=ready_model,
    )

    status = app.ensure_knowledge_base_ready()

    assert status.state is KnowledgeBaseState.MAINTENANCE_REQUIRED
    assert factory_calls == []

    config.journal_path.write_text("{}", encoding="utf-8")
    recovery = PinakesApplication(
        config,
        indexer_factory=lambda value: factory_calls.append(value),  # type: ignore[arg-type,return-value]
        model_checker=ready_model,
    ).ensure_knowledge_base_ready()
    assert recovery.state is KnowledgeBaseState.RECOVERY_REQUIRED
    assert factory_calls == []


def load_application_config_from(config: ApplicationConfig) -> ApplicationConfig:
    return ApplicationConfig.from_dict(config.to_dict())


class FakeOllamaClient:
    models: tuple[object, ...] = ()
    error: Exception | None = None

    def __init__(self, **kwargs: object) -> None:
        self.kwargs = kwargs

    def list_models(self) -> tuple[object, ...]:
        if self.error is not None:
            raise self.error
        return self.models


def test_ollama_ready_unavailable_and_configured_model_missing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = ApplicationConfig(runtime_root=tmp_path)
    monkeypatch.setattr(application, "OllamaClient", FakeOllamaClient)

    FakeOllamaClient.error = None
    FakeOllamaClient.models = (SimpleNamespace(name=config.ollama_model),)
    assert check_local_model(config).state is LocalModelState.READY

    FakeOllamaClient.error = LLMConnectionError("connection refused")
    assert check_local_model(config).state is LocalModelState.OLLAMA_UNAVAILABLE

    FakeOllamaClient.error = None
    FakeOllamaClient.models = (SimpleNamespace(name="another:model"),)
    missing = check_local_model(config)
    assert missing.state is LocalModelState.MODEL_MISSING
    assert config.ollama_model in missing.admin_message


def test_malformed_ollama_inventory_is_concise_for_users_and_detailed_for_admins(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = ApplicationConfig(runtime_root=tmp_path)
    monkeypatch.setattr(application, "OllamaClient", FakeOllamaClient)
    FakeOllamaClient.error = LLMResponseError("Ollama model inventory is malformed")

    status = check_local_model(config)

    assert status.state is LocalModelState.ERROR
    assert status.user_message == (
        "The local language model is currently unavailable. "
        "Please contact the Pinakes administrator."
    )
    assert "malformed" not in status.user_message
    assert "malformed" in status.admin_message
    assert "Traceback" not in status.user_message
    FakeOllamaClient.error = None


class FakeAnswerGenerator:
    def __init__(self, value: AnswerResult | Exception) -> None:
        self.value = value
        self.calls: list[tuple[str, int]] = []

    def answer(self, question: str, *, top_k: int) -> AnswerResult:
        self.calls.append((question, top_k))
        if isinstance(self.value, Exception):
            raise self.value
        return self.value


def ready_application(
    tmp_path: Path,
    generator: FakeAnswerGenerator,
) -> PinakesApplication:
    config = configured_runtime(tmp_path)
    fake_indexer = FakeIndexer(report())
    return PinakesApplication(
        config,
        indexer_factory=lambda config: fake_indexer,  # type: ignore[arg-type]
        answer_factory=lambda config: generator,  # type: ignore[arg-type,return-value]
        model_checker=ready_model,
    )


def test_ready_ask_returns_grounded_answer_with_citations_and_evidence(
    tmp_path: Path,
) -> None:
    generator = FakeAnswerGenerator(make_result())
    app = ready_application(tmp_path, generator)

    result = app.ask("  Question?  ")

    assert result.answer == "Answer [S1]."
    assert result.citations[0].source_path == "note.md"
    assert result.evidence_context.sources[0].text == "Evidence"
    assert generator.calls == [("Question?", 5)]


def test_retrieval_and_generation_failures_are_translated(tmp_path: Path) -> None:
    retrieval_app = ready_application(
        tmp_path / "retrieval",
        FakeAnswerGenerator(RuntimeError("dense failed")),
    )
    with pytest.raises(RetrievalFailure, match="supporting evidence") as retrieval:
        retrieval_app.ask("Question?")
    assert "dense failed" not in str(retrieval.value)
    retrieval_diagnostics = retrieval_app.get_admin_diagnostics()
    assert retrieval_diagnostics.last_application_error == "RuntimeError: dense failed"

    generation_app = ready_application(
        tmp_path / "generation",
        FakeAnswerGenerator(LLMConnectionError("Ollama stopped")),
    )
    with pytest.raises(GenerationFailure, match="generate an answer") as generation:
        generation_app.ask("Question?")
    assert "Ollama stopped" not in str(generation.value)
    generation_diagnostics = generation_app.get_admin_diagnostics()
    assert generation_diagnostics.last_application_error == (
        "LLMConnectionError: Ollama stopped"
    )

    unsafe_repair_app = ready_application(
        tmp_path / "unsafe-repair",
        FakeAnswerGenerator(CoverageEnforcementError("invalid repair citation")),
    )
    with pytest.raises(GenerationFailure, match="generate an answer"):
        unsafe_repair_app.ask("Question?")
    assert unsafe_repair_app.get_admin_diagnostics().last_application_error == (
        "CoverageEnforcementError: invalid repair citation"
    )


def test_admin_diagnostics_report_index_counts_update_and_model_detail(
    tmp_path: Path,
) -> None:
    config = configured_runtime(tmp_path)
    fake_indexer = FakeIndexer(report())
    app = PinakesApplication(
        config,
        indexer_factory=lambda config: fake_indexer,  # type: ignore[arg-type]
        model_checker=ready_model,
    )

    diagnostics = app.get_admin_diagnostics()

    assert diagnostics.configured_vault == str(config.vault_path)
    assert diagnostics.document_count == 1
    assert diagnostics.chunk_count == 1
    assert diagnostics.last_indexed == "2026-08-22T00:00:00Z"
    assert diagnostics.knowledge_state == "ready"
    assert "Embedded chunks: 0" in diagnostics.knowledge_detail
    assert diagnostics.model_state == "ready"
    assert diagnostics.model_detail == "ready"
    assert diagnostics.last_update is not None


class FactoryStore:
    instances: list["FactoryStore"] = []

    def __init__(self, *args: object, **kwargs: object) -> None:
        self.validated: str | None = None
        FactoryStore.instances.append(self)

    def count(self) -> int:
        return 1

    def validate_compatibility(self, model: str) -> None:
        self.validated = model


class FactoryEmbedding:
    def __init__(self, model_name: str) -> None:
        self.model_name = model_name


class FactoryReranker:
    def __init__(self, model_name: str) -> None:
        self.model_name = model_name


class FactoryChat:
    instances: list["FactoryChat"] = []

    def __init__(self, model_name: str, **kwargs: object) -> None:
        self.model_name = model_name
        self.kwargs = kwargs
        FactoryChat.instances.append(self)


def test_answer_factory_uses_adaptive_hybrid_graph_and_crossencoder_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    FactoryStore.instances = []
    FactoryChat.instances = []
    config = ApplicationConfig(vault_path=tmp_path, runtime_root=tmp_path)
    monkeypatch.setattr(application, "load_chunks", lambda path: [])
    monkeypatch.setattr(application, "ChromaVectorStore", FactoryStore)
    monkeypatch.setattr(application, "SentenceTransformerEmbeddingProvider", FactoryEmbedding)
    monkeypatch.setattr(application, "SentenceTransformerCrossEncoderReranker", FactoryReranker)
    monkeypatch.setattr(application, "OllamaChatModel", FactoryChat)
    monkeypatch.setattr(application, "load_graph", lambda path: KnowledgeGraph())

    generator = build_answer_generator(config)

    assert isinstance(generator, AnswerGenerator)
    adaptive = generator._retriever
    assert isinstance(adaptive, AdaptiveRetriever)
    assert isinstance(adaptive._dense, application.DenseRetriever)
    assert isinstance(adaptive._sparse, application.BM25Retriever)
    graph = adaptive._graph
    assert isinstance(graph, application.GraphAugmentedRetriever)
    assert isinstance(graph._seed_retriever, HybridRetriever)
    assert graph._max_depth == config.graph_depth
    assert isinstance(adaptive._reranker, FactoryReranker)
    assert adaptive._candidate_retriever is None
    assert adaptive._need_aware_admission is False
    assert isinstance(generator._prompt_builder, GroundedPromptBuilder)
    assert isinstance(generator._chat_model, FactoryChat)
    assert generator._chat_model.model_name == config.ollama_model
    assert generator._coverage_enforcer is None
    assert len(FactoryChat.instances) == 1
    assert FactoryStore.instances[0].validated == config.embedding_model


def test_answer_factory_opt_in_coverage_uses_configured_model_and_json_mode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    FactoryStore.instances = []
    FactoryChat.instances = []
    config = ApplicationConfig(
        vault_path=tmp_path,
        runtime_root=tmp_path,
        ollama_model="custom-local:9b",
        coverage_enforcement_enabled=True,
    )
    monkeypatch.setattr(application, "load_chunks", lambda path: [])
    monkeypatch.setattr(application, "ChromaVectorStore", FactoryStore)
    monkeypatch.setattr(application, "SentenceTransformerEmbeddingProvider", FactoryEmbedding)
    monkeypatch.setattr(application, "SentenceTransformerCrossEncoderReranker", FactoryReranker)
    monkeypatch.setattr(application, "OllamaChatModel", FactoryChat)
    monkeypatch.setattr(application, "load_graph", lambda path: KnowledgeGraph())

    generator = build_answer_generator(config)

    assert generator._coverage_enforcer is not None
    assert [model.model_name for model in FactoryChat.instances] == [
        "custom-local:9b",
        "custom-local:9b",
    ]
    assert FactoryChat.instances[0].kwargs["json_mode"] is True
    assert "json_mode" not in FactoryChat.instances[1].kwargs
