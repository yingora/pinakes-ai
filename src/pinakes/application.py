"""Application service that orchestrates Pinakes for the end-user UI."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from enum import Enum
from pathlib import Path
import time

from pinakes.adaptive_retrieval import AdaptiveRetriever, RouteBudget
from pinakes.answer_rendering import EntityNormalizer
from pinakes.answering import AnswerGenerator, AnswerResult
from pinakes.bm25 import BM25Retriever
from pinakes.config import ApplicationConfig
from pinakes.context import ContextBuilder
from pinakes.coverage_enforcement import (
    BoundedCoverageRepairer,
    CoverageEnforcementError,
    NeedCoverageVerifier,
    ProductionCoverageEnforcer,
)
from pinakes.evidence_assembly import EvidenceAssembler
from pinakes.embeddings import SentenceTransformerEmbeddingProvider
from pinakes.graph import GraphIndex, GraphLoadError, load_graph
from pinakes.graph_retrieval import GraphAugmentedRetriever
from pinakes.hierarchical_retrieval import HierarchicalRetriever
from pinakes.incremental import (
    IncrementalIndexError,
    IncrementalIndexer,
    InterruptedUpdateError,
    UpdateReport,
)
from pinakes.index_state import (
    IndexConfiguration,
    IndexState,
    IndexStateCompatibilityError,
    IndexStateError,
    load_index_state,
)
from pinakes.indexing import ChunkLoadError, SemanticSearcher, load_chunks
from pinakes.integrated_retrieval import IntegratedRetriever
from pinakes.llm import (
    LLMConnectionError,
    LLMError,
    LLMResponseError,
    OllamaChatModel,
    OllamaClient,
)
from pinakes.prompting import GroundedPromptBuilder
from pinakes.query_planning import QueryRoute
from pinakes.reranking import SentenceTransformerCrossEncoderReranker
from pinakes.retrieval import DenseRetriever, HybridRetriever, RerankedRetriever, Retriever
from pinakes.role_scope import (
    ROLE_SCOPE_PREFILTER_MIN_CANDIDATE_K,
    ROLE_SCOPE_PREFILTER_SCORE_SCALE,
    RoleScopeAwareRetriever,
)
from pinakes.search_text import SEARCH_TEXT_VERSION
from pinakes.vector_store import (
    INDEX_SCHEMA_VERSION,
    ChromaVectorStore,
    IndexCompatibilityError,
)


class KnowledgeBaseState(str, Enum):
    UNCONFIGURED = "unconfigured"
    VAULT_MISSING = "vault_missing"
    INITIAL_SETUP_REQUIRED = "initial_setup_required"
    READY = "ready"
    UPDATED = "updated"
    MAINTENANCE_REQUIRED = "maintenance_required"
    RECOVERY_REQUIRED = "recovery_required"
    ERROR = "error"


class LocalModelState(str, Enum):
    READY = "ready"
    OLLAMA_UNAVAILABLE = "ollama_unavailable"
    MODEL_MISSING = "model_missing"
    ERROR = "error"


@dataclass(frozen=True)
class KnowledgeBaseStatus:
    state: KnowledgeBaseState
    user_message: str
    admin_message: str
    update_report: UpdateReport | None = None

    @property
    def ready(self) -> bool:
        return self.state in {KnowledgeBaseState.READY, KnowledgeBaseState.UPDATED}


@dataclass(frozen=True)
class LocalModelStatus:
    state: LocalModelState
    user_message: str
    admin_message: str

    @property
    def ready(self) -> bool:
        return self.state is LocalModelState.READY


@dataclass(frozen=True)
class SystemStatus:
    knowledge_base: KnowledgeBaseStatus
    local_model: LocalModelStatus

    @property
    def ready(self) -> bool:
        return self.knowledge_base.ready and self.local_model.ready


@dataclass(frozen=True)
class AdminDiagnostics:
    configured_vault: str | None
    runtime_root: str
    document_count: int | None
    chunk_count: int | None
    last_indexed: str | None
    knowledge_state: str
    knowledge_detail: str
    model_state: str
    model_detail: str
    last_application_error: str | None
    last_update: UpdateReport | None


class ApplicationError(RuntimeError):
    """Base class for cleanly presentable application failures."""


class SystemNotReadyError(ApplicationError):
    """Raised when Ask is attempted before all local services are ready."""


class RetrievalFailure(ApplicationError):
    """Raised when the current evidence path cannot complete."""


class GenerationFailure(ApplicationError):
    """Raised when local grounded generation cannot complete."""


IndexerFactory = Callable[[ApplicationConfig], IncrementalIndexer]
AnswerFactory = Callable[[ApplicationConfig], AnswerGenerator]
ModelChecker = Callable[[ApplicationConfig], LocalModelStatus]


class PinakesApplication:
    """Coordinate readiness, safe freshness checks, Ask, and admin maintenance."""

    def __init__(
        self,
        config: ApplicationConfig,
        *,
        indexer_factory: IndexerFactory | None = None,
        answer_factory: AnswerFactory | None = None,
        model_checker: ModelChecker | None = None,
    ) -> None:
        self.config = config
        self._indexer_factory = indexer_factory or build_incremental_indexer
        self._answer_factory = answer_factory or build_answer_generator
        self._uses_default_indexer_factory = indexer_factory is None
        self._uses_default_answer_factory = answer_factory is None
        self._model_checker = model_checker or check_local_model
        self._knowledge_status: KnowledgeBaseStatus | None = None
        self._model_status: LocalModelStatus | None = None
        self._answer_generator: AnswerGenerator | None = None
        self._embedding_provider: SentenceTransformerEmbeddingProvider | None = None
        self._vector_store: ChromaVectorStore | None = None
        self._last_application_error: str | None = None

    def ensure_knowledge_base_ready(
        self,
        *,
        refresh: bool = False,
    ) -> KnowledgeBaseStatus:
        """Perform one safe incremental check; never rebuild implicitly."""

        if self._knowledge_status is not None and not refresh:
            return self._knowledge_status

        blocked = _knowledge_preflight(self.config)
        if blocked is not None:
            self._knowledge_status = blocked
            return blocked

        assert self.config.vault_path is not None
        try:
            indexer = (
                build_incremental_indexer(
                    self.config,
                    embedding_provider=self._session_embedding_provider(),
                    vector_store=self._session_vector_store(),
                )
                if self._uses_default_indexer_factory
                else self._indexer_factory(self.config)
            )
            report = indexer.update(
                self.config.vault_path,
                chunks_path=self.config.chunks_path,
                graph_path=self.config.graph_path,
                state_path=self.config.state_path,
                journal_path=self.config.journal_path,
                rebuild=False,
            )
        except InterruptedUpdateError as exc:
            status = _recovery_required(str(exc))
        except (IndexStateCompatibilityError, IndexCompatibilityError) as exc:
            status = _maintenance_required(str(exc))
        except (IncrementalIndexError, IndexStateError, GraphLoadError, ChunkLoadError) as exc:
            status = _maintenance_required(str(exc))
        except (FileNotFoundError, NotADirectoryError) as exc:
            status = KnowledgeBaseStatus(
                KnowledgeBaseState.VAULT_MISSING,
                "The configured knowledge base is unavailable. Please contact the Pinakes administrator.",
                str(exc),
            )
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            status = KnowledgeBaseStatus(
                KnowledgeBaseState.ERROR,
                "The knowledge base could not be prepared. Please contact the Pinakes administrator.",
                str(exc),
            )
        else:
            changed = bool(
                report.added_documents
                or report.modified_documents
                or report.deleted_documents
            )
            status = KnowledgeBaseStatus(
                KnowledgeBaseState.UPDATED if changed else KnowledgeBaseState.READY,
                "Knowledge base updated" if changed else "Knowledge base ready",
                _update_summary(report),
                report,
            )
            if changed:
                self._answer_generator = None
        self._knowledge_status = status
        return status

    def inspect_knowledge_base(self) -> KnowledgeBaseStatus:
        """Inspect persistent readiness without scanning or changing the Vault."""

        blocked = _knowledge_preflight(self.config)
        if blocked is not None:
            return blocked
        return KnowledgeBaseStatus(
            KnowledgeBaseState.READY,
            "Knowledge base ready",
            "Compatible local index artifacts are present; Vault freshness was not checked.",
        )

    def check_local_model(self, *, refresh: bool = False) -> LocalModelStatus:
        if self._model_status is None or refresh:
            self._model_status = self._model_checker(self.config)
        return self._model_status

    def get_system_status(self, *, refresh: bool = False) -> SystemStatus:
        return SystemStatus(
            self.ensure_knowledge_base_ready(refresh=refresh),
            self.check_local_model(refresh=refresh),
        )

    def ask(self, question: str) -> AnswerResult:
        """Run the canonical grounded answer path after readiness checks."""

        normalized = question.strip()
        if not normalized:
            raise ValueError("question cannot be empty")
        request_started = time.perf_counter()
        readiness_started = time.perf_counter()
        status = self.get_system_status()
        readiness_seconds = time.perf_counter() - readiness_started
        if not status.knowledge_base.ready:
            raise SystemNotReadyError(status.knowledge_base.user_message)
        if not status.local_model.ready:
            raise SystemNotReadyError(status.local_model.user_message)

        try:
            resource_seconds = 0.0
            if self._answer_generator is None:
                resource_started = time.perf_counter()
                self._answer_generator = (
                    build_answer_generator(
                        self.config,
                        embedding_provider=self._session_embedding_provider(),
                        vector_store=self._session_vector_store(),
                    )
                    if self._uses_default_answer_factory
                    else self._answer_factory(self.config)
                )
                resource_seconds = time.perf_counter() - resource_started
            result = self._answer_generator.answer(normalized, top_k=self.config.top_k)
            if result.diagnostics is not None:
                stages = dict(result.diagnostics.stage_seconds)
                stages["readiness"] = round(readiness_seconds, 6)
                stages["resource_initialization"] = round(resource_seconds, 6)
                stages["total_request"] = round(
                    time.perf_counter() - request_started,
                    6,
                )
                result = replace(
                    result,
                    diagnostics=replace(result.diagnostics, stage_seconds=stages),
                )
            self._last_application_error = None
            return result
        except (LLMError, CoverageEnforcementError) as exc:
            self._last_application_error = f"{type(exc).__name__}: {exc}"
            raise GenerationFailure(
                "The local language model could not generate an answer. Please try again or contact the Pinakes administrator."
            ) from exc
        except (KeyboardInterrupt, SystemExit):
            raise
        except Exception as exc:
            self._last_application_error = f"{type(exc).__name__}: {exc}"
            raise RetrievalFailure(
                "Pinakes could not retrieve supporting evidence. Please try again or contact the Pinakes administrator."
            ) from exc

    def rebuild_index(self) -> KnowledgeBaseStatus:
        """Run the explicit administrator-authorized initial build/rebuild."""

        vault = self.config.vault_path
        if vault is None:
            return KnowledgeBaseStatus(
                KnowledgeBaseState.UNCONFIGURED,
                "Pinakes has not been configured yet. Administrator setup is required.",
                "No Vault path is configured.",
            )
        if not vault.is_dir():
            return KnowledgeBaseStatus(
                KnowledgeBaseState.VAULT_MISSING,
                "The configured knowledge base is unavailable. Please contact the Pinakes administrator.",
                f"Configured Vault directory does not exist: {vault}",
            )
        try:
            indexer = (
                build_incremental_indexer(
                    self.config,
                    embedding_provider=self._session_embedding_provider(),
                    vector_store=self._session_vector_store(),
                )
                if self._uses_default_indexer_factory
                else self._indexer_factory(self.config)
            )
            report = indexer.update(
                vault,
                chunks_path=self.config.chunks_path,
                graph_path=self.config.graph_path,
                state_path=self.config.state_path,
                journal_path=self.config.journal_path,
                rebuild=True,
            )
        except (KeyboardInterrupt, SystemExit):
            raise
        except Exception as exc:
            detail = f"Administrator rebuild failed: {exc}"
            status = (
                _recovery_required(
                    detail + ". Review the retained update journal before retrying."
                )
                if self.config.journal_path.exists()
                else KnowledgeBaseStatus(
                    KnowledgeBaseState.ERROR,
                    "The knowledge base could not be prepared. Please contact the Pinakes administrator.",
                    detail,
                )
            )
        else:
            status = KnowledgeBaseStatus(
                KnowledgeBaseState.UPDATED,
                "Knowledge base updated",
                _update_summary(report),
                report,
            )
            self._answer_generator = None
        self._knowledge_status = status
        return status

    def _session_embedding_provider(self) -> SentenceTransformerEmbeddingProvider:
        if self._embedding_provider is None:
            self._embedding_provider = SentenceTransformerEmbeddingProvider(
                self.config.embedding_model
            )
        return self._embedding_provider

    def _session_vector_store(self) -> ChromaVectorStore:
        if self._vector_store is None:
            self._vector_store = ChromaVectorStore(
                self.config.persist_dir,
                collection_name=self.config.collection_name,
            )
        return self._vector_store

    def get_admin_diagnostics(self, *, refresh: bool = False) -> AdminDiagnostics:
        status = self.get_system_status(refresh=refresh)
        state = _load_state_for_diagnostics(self.config.state_path)
        document_count = len(state.documents) if state is not None else None
        chunk_count = (
            sum(len(document.chunk_ids) for document in state.documents.values())
            if state is not None
            else None
        )
        return AdminDiagnostics(
            configured_vault=(
                str(self.config.vault_path)
                if self.config.vault_path is not None
                else None
            ),
            runtime_root=str(self.config.runtime_root),
            document_count=document_count,
            chunk_count=chunk_count,
            last_indexed=state.last_successful_update if state is not None else None,
            knowledge_state=status.knowledge_base.state.value,
            knowledge_detail=status.knowledge_base.admin_message,
            model_state=status.local_model.state.value,
            model_detail=status.local_model.admin_message,
            last_application_error=self._last_application_error,
            last_update=status.knowledge_base.update_report,
        )


def build_incremental_indexer(
    config: ApplicationConfig,
    *,
    embedding_provider: SentenceTransformerEmbeddingProvider | None = None,
    vector_store: ChromaVectorStore | None = None,
) -> IncrementalIndexer:
    """Construct the existing document-level indexer with canonical settings."""

    provider = embedding_provider or SentenceTransformerEmbeddingProvider(
        config.embedding_model
    )
    store = vector_store or ChromaVectorStore(
        config.persist_dir, collection_name=config.collection_name
    )
    return IncrementalIndexer(
        provider,
        store,
        collection_name=config.collection_name,
        max_chunk_chars=config.max_chunk_chars,
        overlap_chars=config.overlap_chars,
        include_extensionless=config.include_extensionless,
    )


def build_answer_generator(
    config: ApplicationConfig,
    *,
    embedding_provider: SentenceTransformerEmbeddingProvider | None = None,
    vector_store: ChromaVectorStore | None = None,
) -> AnswerGenerator:
    """Assemble the same modern retrieval/generation components used by the CLI."""

    chunks = load_chunks(config.chunks_path)
    store = vector_store or ChromaVectorStore(
        config.persist_dir, collection_name=config.collection_name
    )
    if store.count() == 0:
        raise ValueError("No chunks found in the vector index. Administrator setup is required.")
    store.validate_compatibility(config.embedding_model)

    provider = embedding_provider or SentenceTransformerEmbeddingProvider(
        config.embedding_model
    )
    dense = DenseRetriever(SemanticSearcher(provider, store))
    sparse = BM25Retriever(chunks)
    hybrid: Retriever = HybridRetriever(
        dense,
        sparse,
        candidate_k=config.candidate_k,
    )
    candidate_retriever: Retriever | None = None
    if config.integrated_candidate_retrieval_enabled:
        hierarchy = HierarchicalRetriever(
            chunks,
            provider,
            document_k=config.hierarchical_document_k,
            chunks_per_document=config.hierarchical_chunks_per_document,
        )
        candidate_retriever = IntegratedRetriever(
            hybrid,
            hierarchy,
            hierarchical_candidate_k=config.hierarchical_candidate_k,
            crossencoder_complement_k=config.crossencoder_complement_k,
        )
    graph: GraphAugmentedRetriever | None = None
    if config.retrieval_mode == "graph-reranked":
        graph = GraphAugmentedRetriever(
            hybrid,
            GraphIndex(load_graph(config.graph_path)),
            chunks,
            seed_k=10,
            max_depth=config.graph_depth,
        )
    reranker = SentenceTransformerCrossEncoderReranker(config.reranker_model)
    route_budgets = {
        QueryRoute.FAST: RouteBudget(
            config.fast_candidate_k,
            min(config.rerank_candidate_k, config.fast_candidate_k),
            config.fast_evidence_k,
        ),
        QueryRoute.STANDARD: RouteBudget(
            config.standard_candidate_k,
            config.standard_rerank_candidate_k,
            config.standard_evidence_k,
        ),
        QueryRoute.SYNTHESIS: RouteBudget(
            config.synthesis_candidate_k,
            config.synthesis_rerank_candidate_k,
            config.synthesis_evidence_k,
        ),
    }
    retriever = AdaptiveRetriever(
        dense,
        sparse,
        reranker,
        chunks,
        graph_retriever=graph,
        route_budgets=route_budgets,
        max_complementary_passes=config.max_complementary_passes,
        candidate_retriever=candidate_retriever,
    )
    normalizer = EntityNormalizer(chunks)
    coverage_enforcer = None
    if config.coverage_enforcement_enabled:
        coverage_model = OllamaChatModel(
            config.ollama_model,
            base_url=config.ollama_url,
            timeout_seconds=config.ollama_timeout,
            temperature=0.0,
            top_p=0.9,
            seed=42,
            num_predict=512,
            think=False,
            keep_alive=config.ollama_keep_alive,
            json_mode=True,
        )
        coverage_enforcer = ProductionCoverageEnforcer(
            BoundedCoverageRepairer(
                coverage_model,
                NeedCoverageVerifier(coverage_model),
            )
        )
    return AnswerGenerator(
        retriever,
        ContextBuilder(
            max_context_chars=config.max_context_chars,
            entity_normalizer=normalizer,
        ),
        GroundedPromptBuilder(),
        OllamaChatModel(
            config.ollama_model,
            base_url=config.ollama_url,
            timeout_seconds=config.ollama_timeout,
            temperature=config.temperature,
            keep_alive=config.ollama_keep_alive,
        ),
        evidence_assembler=EvidenceAssembler(chunks),
        entity_normalizer=normalizer,
        context_budgets={
            QueryRoute.FAST: min(config.fast_context_chars, config.max_context_chars),
            QueryRoute.STANDARD: min(
                config.standard_context_chars, config.max_context_chars
            ),
            QueryRoute.SYNTHESIS: min(
                config.synthesis_context_chars, config.max_context_chars
            ),
        },
        source_budgets={
            QueryRoute.FAST: 1600,
            QueryRoute.STANDARD: 1600,
            QueryRoute.SYNTHESIS: 1400,
        },
        generation_budgets={
            QueryRoute.FAST: config.fast_num_predict,
            QueryRoute.STANDARD: config.standard_num_predict,
            QueryRoute.SYNTHESIS: config.synthesis_num_predict,
        },
        coverage_enforcer=coverage_enforcer,
    )


def check_local_model(config: ApplicationConfig) -> LocalModelStatus:
    """Check Ollama and the configured model through the existing local client."""

    try:
        models = OllamaClient(
            base_url=config.ollama_url,
            timeout_seconds=min(config.ollama_timeout, 2.0),
        ).list_models()
    except LLMConnectionError as exc:
        return LocalModelStatus(
            LocalModelState.OLLAMA_UNAVAILABLE,
            "The local language model is currently unavailable. Please contact the Pinakes administrator.",
            str(exc),
        )
    except (LLMResponseError, OSError, RuntimeError, ValueError) as exc:
        return LocalModelStatus(
            LocalModelState.ERROR,
            "The local language model is currently unavailable. Please contact the Pinakes administrator.",
            str(exc),
        )
    available = {model.name for model in models}
    if config.ollama_model not in available:
        return LocalModelStatus(
            LocalModelState.MODEL_MISSING,
            "The configured local language model is unavailable. Please contact the Pinakes administrator.",
            f"Configured Ollama model {config.ollama_model!r} is not installed.",
        )
    return LocalModelStatus(
        LocalModelState.READY,
        "Local model ready",
        f"Ollama is reachable and model {config.ollama_model!r} is installed.",
    )


def _knowledge_preflight(config: ApplicationConfig) -> KnowledgeBaseStatus | None:
    vault = config.vault_path
    if vault is None:
        return KnowledgeBaseStatus(
            KnowledgeBaseState.UNCONFIGURED,
            "Pinakes has not been configured yet. Administrator setup is required.",
            "No Vault path is configured.",
        )
    if not vault.is_dir():
        return KnowledgeBaseStatus(
            KnowledgeBaseState.VAULT_MISSING,
            "The configured knowledge base is unavailable. Please contact the Pinakes administrator.",
            f"Configured Vault directory does not exist: {vault}",
        )
    if config.journal_path.exists():
        return _recovery_required(
            f"Interrupted update journal exists: {config.journal_path}"
        )
    if not config.state_path.is_file():
        return KnowledgeBaseStatus(
            KnowledgeBaseState.INITIAL_SETUP_REQUIRED,
            "Initial administrator setup is required before the knowledge base can be used.",
            f"Index-state manifest is missing: {config.state_path}",
        )
    missing = [
        str(path)
        for path in (config.chunks_path, config.persist_dir, config.graph_path)
        if not (path.is_dir() if path == config.persist_dir else path.is_file())
    ]
    if missing:
        return _maintenance_required(
            "Required index artifacts are missing: " + ", ".join(missing)
        )
    try:
        state = load_index_state(config.state_path)
        state.configuration.require_compatible(_expected_index_configuration(config))
    except IndexStateCompatibilityError as exc:
        return _maintenance_required(str(exc))
    except IndexStateError as exc:
        return _maintenance_required(str(exc))
    if Path(state.vault_root).expanduser().resolve() != vault.resolve():
        return _maintenance_required(
            "The configured Vault differs from the Vault recorded by the current index. "
            "An explicit administrator rebuild is required."
        )
    return None


def _expected_index_configuration(config: ApplicationConfig) -> IndexConfiguration:
    return IndexConfiguration.create(
        index_schema_version=INDEX_SCHEMA_VERSION,
        search_text_version=SEARCH_TEXT_VERSION,
        embedding_model=config.embedding_model,
        collection_name=config.collection_name,
        max_chunk_chars=config.max_chunk_chars,
        overlap_chars=config.overlap_chars,
        include_extensionless=config.include_extensionless,
    )


def _maintenance_required(detail: str) -> KnowledgeBaseStatus:
    return KnowledgeBaseStatus(
        KnowledgeBaseState.MAINTENANCE_REQUIRED,
        "Knowledge base maintenance is required. Please contact the Pinakes administrator.",
        detail,
    )


def _recovery_required(detail: str) -> KnowledgeBaseStatus:
    return KnowledgeBaseStatus(
        KnowledgeBaseState.RECOVERY_REQUIRED,
        "Knowledge base maintenance is required. Please contact the Pinakes administrator.",
        detail,
    )


def _update_summary(report: UpdateReport) -> str:
    return (
        f"Added: {len(report.added_documents)}; "
        f"Modified: {len(report.modified_documents)}; "
        f"Deleted: {len(report.deleted_documents)}; "
        f"Unchanged: {len(report.unchanged_documents)}; "
        f"Embedded chunks: {report.embedded_chunks}."
    )


def _load_state_for_diagnostics(path: Path) -> IndexState | None:
    try:
        return load_index_state(path)
    except (FileNotFoundError, IndexStateError):
        return None


__all__ = [
    "AdminDiagnostics",
    "ApplicationError",
    "GenerationFailure",
    "KnowledgeBaseState",
    "KnowledgeBaseStatus",
    "LocalModelState",
    "LocalModelStatus",
    "PinakesApplication",
    "RetrievalFailure",
    "SystemNotReadyError",
    "SystemStatus",
    "build_answer_generator",
    "build_incremental_indexer",
    "check_local_model",
]
