"""Reproducible, isolated comparison of Pinakes dense embedding models."""

from __future__ import annotations

import gc
import hashlib
import json
import math
import platform
import statistics
import subprocess
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import TypeVar

from pinakes.bm25 import BM25Retriever
from pinakes.chunker import DEFAULT_MAX_CHUNK_CHARS, DEFAULT_OVERLAP_CHARS
from pinakes.embeddings import SentenceTransformerEmbeddingProvider
from pinakes.evaluation import (
    EvaluationReport,
    RetrievalEvaluator,
    load_evaluation_cases,
    validate_benchmark_documents,
)
from pinakes.graph import GraphIndex, load_graph
from pinakes.graph_retrieval import (
    DEFAULT_GRAPH_DISTANCE_DECAY,
    DEFAULT_NAVIGATION_PENALTY,
    GraphAugmentedRetriever,
)
from pinakes.indexing import SemanticSearcher, load_chunks
from pinakes.models import Chunk
from pinakes.reranking import (
    DEFAULT_RERANKER_MODEL,
    Reranker,
    SentenceTransformerCrossEncoderReranker,
)
from pinakes.retrieval import DenseRetriever, HybridRetriever, RerankedRetriever, Retriever
from pinakes.role_scope import (
    ROLE_SCOPE_PREFILTER_MIN_CANDIDATE_K,
    ROLE_SCOPE_PREFILTER_SCORE_SCALE,
    RoleScopeAwareRetriever,
)
from pinakes.search_text import SEARCH_TEXT_VERSION, build_search_text
from pinakes.vector_store import INDEX_SCHEMA_VERSION, ChromaVectorStore


EMBEDDING_BENCHMARK_MODELS = (
    "sentence-transformers/all-MiniLM-L6-v2",
    "BAAI/bge-m3",
    "Qwen/Qwen3-Embedding-0.6B",
)
DEFAULT_MODEL_BATCH_SIZES = {
    "sentence-transformers/all-MiniLM-L6-v2": 64,
    "BAAI/bge-m3": 16,
    "Qwen/Qwen3-Embedding-0.6B": 8,
}
MODEL_SLUGS = {
    "sentence-transformers/all-MiniLM-L6-v2": "minilm",
    "BAAI/bge-m3": "bge-m3",
    "Qwen/Qwen3-Embedding-0.6B": "qwen3-0.6b",
}
MODEL_DEPENDENT_MODES = (
    "dense",
    "hybrid",
    "reranked",
    "graph",
    "graph-reranked",
)
BENCHMARK_SCHEMA_VERSION = "1"
BENCHMARK_COLLECTION_PREFIX = "pinakes_embedding_benchmark"
INDEX_MANIFEST_NAME = "benchmark-index.json"


@dataclass(frozen=True)
class BenchmarkRetrievalConfig:
    """Frozen retrieval settings shared by every compared model."""

    retrieve_k: int = 10
    candidate_k: int = 20
    rrf_k: int = 60
    dense_weight: float = 1.0
    bm25_weight: float = 1.0
    rerank_candidate_k: int = 20
    graph_depth: int = 1
    graph_direction: str = "both"
    graph_seed_k: int = 10
    max_graph_nodes: int = 20
    max_chunks_per_graph_node: int = 2
    graph_weight: float = 0.5
    graph_distance_decay: float = DEFAULT_GRAPH_DISTANCE_DECAY
    graph_navigation_penalty: float = DEFAULT_NAVIGATION_PENALTY
    reranker_model: str = DEFAULT_RERANKER_MODEL
    reranker_batch_size: int = 16


@dataclass(frozen=True)
class EmbeddingBenchmarkConfig:
    """Input, output, and runtime configuration for one frozen comparison."""

    chunks_path: Path
    benchmark_path: Path
    graph_path: Path
    index_root: Path
    output_path: Path
    models: tuple[str, ...] = EMBEDDING_BENCHMARK_MODELS
    device: str | None = None
    reranker_device: str | None = None
    batch_size_overrides: Mapping[str, int] | None = None
    resume: bool = False
    vault_root: Path | None = None
    max_chunk_chars: int = DEFAULT_MAX_CHUNK_CHARS
    overlap_chars: int = DEFAULT_OVERLAP_CHARS
    retrieval: BenchmarkRetrievalConfig = BenchmarkRetrievalConfig()

    def __post_init__(self) -> None:
        if not self.models:
            raise ValueError("at least one embedding model must be selected")
        if len(set(self.models)) != len(self.models):
            raise ValueError("embedding model names cannot be duplicated")
        unsupported = sorted(set(self.models) - set(EMBEDDING_BENCHMARK_MODELS))
        if unsupported:
            raise ValueError(f"unsupported embedding model(s): {', '.join(unsupported)}")
        overrides = dict(self.batch_size_overrides or {})
        unknown_overrides = sorted(set(overrides) - set(self.models))
        if unknown_overrides:
            raise ValueError(
                "batch-size override supplied for an unselected model: "
                + ", ".join(unknown_overrides)
            )
        if any(value <= 0 for value in overrides.values()):
            raise ValueError("model batch sizes must be greater than zero")
        if self.max_chunk_chars <= 0:
            raise ValueError("max_chunk_chars must be greater than zero")
        if self.overlap_chars < 0 or self.overlap_chars >= self.max_chunk_chars:
            raise ValueError("overlap_chars must be non-negative and less than max_chunk_chars")


@dataclass(frozen=True)
class ModelIndexSpec:
    """Filesystem and collection identity reserved for one model."""

    model_name: str
    slug: str
    persist_directory: Path
    collection_name: str


@dataclass(frozen=True)
class LatencySummary:
    """Deterministic summary of synchronized wall-clock samples."""

    sample_count: int
    mean_ms: float
    median_ms: float
    p95_ms: float


class ModelBenchmarkError(RuntimeError):
    """Identify the stage at which a model benchmark failed."""

    def __init__(self, stage: str, cause: BaseException) -> None:
        super().__init__(str(cause))
        self.stage = stage
        self.cause = cause


_T = TypeVar("_T")


class LatencyRecorder:
    """Record CUDA-synchronized wall-clock latency when CUDA is in use."""

    def __init__(self, device: str | None) -> None:
        self.device = device
        self.samples_ms: list[float] = []

    def measure(self, operation: Callable[[], _T]) -> _T:
        value, elapsed_ms = measure_operation(operation, device=self.device)
        self.samples_ms.append(elapsed_ms)
        return value

    def summary(self) -> LatencySummary:
        return summarize_latencies(self.samples_ms)


class TimedRetriever:
    """Transparent retriever wrapper that records complete search latency."""

    def __init__(self, retriever: Retriever, recorder: LatencyRecorder) -> None:
        self.retriever = retriever
        self.recorder = recorder

    def search(self, query: str, *, top_k: int = 5):
        return self.recorder.measure(lambda: self.retriever.search(query, top_k=top_k))

    @property
    def graph_diagnostics(self) -> tuple[object, ...]:
        value = getattr(self.retriever, "graph_diagnostics", None)
        if value is None:
            value = getattr(self.retriever, "last_diagnostics", ())
        return tuple(value)

    @property
    def graph_summary(self) -> object | None:
        value = getattr(self.retriever, "graph_summary", None)
        if value is None:
            value = getattr(self.retriever, "last_summary", None)
        return value


class TimedReranker:
    """Transparent reranker wrapper that records only cross-encoder time."""

    def __init__(self, reranker: Reranker, recorder: LatencyRecorder) -> None:
        self.reranker = reranker
        self.recorder = recorder

    @property
    def model_name(self) -> str:
        return self.reranker.model_name

    def rerank(self, query: str, candidates, *, top_k: int):
        return self.recorder.measure(
            lambda: self.reranker.rerank(query, candidates, top_k=top_k)
        )


class EmbeddingBenchmarkRunner:
    """Build isolated indexes and evaluate fixed retrieval modes incrementally."""

    def __init__(self, config: EmbeddingBenchmarkConfig) -> None:
        self.config = config
        self._model_reranker: SentenceTransformerCrossEncoderReranker | None = None
        self._model_reranker_metadata: dict[str, object] | None = None

    def run(self) -> dict[str, object]:
        """Run or resume the benchmark and checkpoint every completed unit."""

        chunks = load_chunks(self.config.chunks_path)
        cases = load_evaluation_cases(self.config.benchmark_path)
        if not cases or any(case.benchmark_version != "2" for case in cases):
            raise ValueError("embedding benchmark requires Benchmark v2 cases")
        validate_benchmark_documents(
            cases,
            {chunk.source_path: chunk.is_template for chunk in chunks},
        )
        graph_index = GraphIndex(load_graph(self.config.graph_path))
        bm25_retriever = BM25Retriever(chunks)
        metadata = collect_experiment_metadata(self.config, len(chunks))
        metadata["number_of_cases"] = len(cases)
        graph = getattr(graph_index, "graph", None)
        if graph is not None:
            unresolved_links = tuple(getattr(graph, "unresolved_links", ()))
            metadata["graph_counts"] = {
                "nodes": len(tuple(getattr(graph, "nodes", ()))),
                "resolved_edges": len(tuple(getattr(graph, "edges", ()))),
                "unresolved_link_occurrences": len(unresolved_links),
                "ambiguous_link_occurrences": sum(
                    getattr(link, "reason", None) == "ambiguous"
                    for link in unresolved_links
                ),
            }
        result = self._load_or_initialize_result(metadata)
        self._checkpoint(result)

        reference = result.get("bm25_reference")
        if not isinstance(reference, dict) or reference.get("status") != "completed":
            try:
                result["bm25_reference"] = self._run_bm25_reference(
                    bm25_retriever,
                    cases,
                )
            except Exception as exc:
                result["bm25_reference"] = {
                    "status": "failed",
                    "failure": failure_payload("bm25", exc),
                }
                result["status"] = "failed"
                self._checkpoint(result)
                raise
            self._checkpoint(result)

        models_payload = result.setdefault("models", {})
        assert isinstance(models_payload, dict)
        for model_name in self.config.models:
            previous = models_payload.get(model_name)
            if (
                self.config.resume
                and isinstance(previous, dict)
                and previous.get("status") == "completed"
            ):
                continue

            models_payload[model_name] = {"status": "running", "modes": {}}
            self._checkpoint(result)

            def checkpoint_model(model_payload: dict[str, object]) -> None:
                models_payload[model_name] = model_payload
                self._checkpoint(result)

            try:
                models_payload[model_name] = self._run_model(
                    model_name,
                    chunks,
                    cases,
                    bm25_retriever,
                    graph_index,
                    checkpoint_model,
                )
            except ModelBenchmarkError as exc:
                models_payload[model_name] = {
                    "status": "failed",
                    "modes": {},
                    "failure": failure_payload(exc.stage, exc.cause),
                }
            except Exception as exc:
                models_payload[model_name] = {
                    "status": "failed",
                    "modes": {},
                    "failure": failure_payload("model", exc),
                }
            finally:
                gc.collect()
                empty_cuda_cache()
                self._checkpoint(result)

        case_comparisons = build_case_comparisons(models_payload)
        result["case_comparisons"] = case_comparisons
        result["interpretation"] = build_interpretation(case_comparisons)
        statuses = [
            value.get("status")
            for key, value in models_payload.items()
            if key in self.config.models and isinstance(value, dict)
        ]
        result["status"] = (
            "completed" if statuses and all(value == "completed" for value in statuses)
            else "completed_with_failures"
        )
        self._checkpoint(result)
        return result

    def _load_or_initialize_result(
        self,
        experiment_metadata: dict[str, object],
    ) -> dict[str, object]:
        if self.config.resume and self.config.output_path.expanduser().exists():
            payload = json.loads(
                self.config.output_path.expanduser().read_text(encoding="utf-8")
            )
            validate_resume_payload(payload, experiment_metadata, self.config.retrieval)
            payload["status"] = "running"
            selected = payload.setdefault("selected_models", [])
            if isinstance(selected, list):
                selected.extend(model for model in self.config.models if model not in selected)
            return payload
        return initial_result_payload(self.config, experiment_metadata)

    def _run_bm25_reference(self, retriever, cases) -> dict[str, object]:
        recorder = LatencyRecorder(None)
        report = RetrievalEvaluator().evaluate(
            TimedRetriever(retriever, recorder),
            cases,
            retrieve_k=self.config.retrieval.retrieve_k,
            retriever_name="bm25",
        )
        return {
            "status": "completed",
            "quality": evaluation_report_payload(report),
            "latency": {"total": asdict(recorder.summary())},
            "model_independent": True,
        }

    def _run_model(
        self,
        model_name: str,
        chunks,
        cases,
        bm25_retriever,
        graph_index: GraphIndex,
        checkpoint: Callable[[dict[str, object]], None],
    ) -> dict[str, object]:
        self._model_reranker = None
        self._model_reranker_metadata = None
        try:
            provider, store, index_metrics = self._build_index(model_name, chunks)
        except Exception as exc:
            raise ModelBenchmarkError("index", exc) from exc

        model_payload: dict[str, object] = {
            "status": "evaluating",
            "model_name": model_name,
            "index": index_metrics,
            "modes": {},
        }
        checkpoint(model_payload)
        modes_payload = model_payload["modes"]
        assert isinstance(modes_payload, dict)
        for mode in MODEL_DEPENDENT_MODES:
            try:
                modes_payload[mode] = self._evaluate_mode(
                    mode,
                    provider,
                    store,
                    chunks,
                    cases,
                    bm25_retriever,
                    graph_index,
                )
            except Exception as exc:
                modes_payload[mode] = {
                    "status": "failed",
                    "failure": failure_payload(f"evaluate:{mode}", exc),
                }
                empty_cuda_cache()
            checkpoint(model_payload)

        mode_statuses = [
            value.get("status")
            for value in modes_payload.values()
            if isinstance(value, dict)
        ]
        model_payload["status"] = (
            "completed"
            if len(mode_statuses) == len(MODEL_DEPENDENT_MODES)
            and all(value == "completed" for value in mode_statuses)
            else "completed_with_failures"
        )
        if self._model_reranker_metadata is not None:
            model_payload["reranker"] = self._model_reranker_metadata
        self._model_reranker = None
        checkpoint(model_payload)
        return model_payload

    def _build_index(
        self,
        model_name: str,
        chunks: Sequence[Chunk],
    ) -> tuple[SentenceTransformerEmbeddingProvider, ChromaVectorStore, dict[str, object]]:
        requested_batch_size = resolve_batch_sizes(
            (model_name,), self.config.batch_size_overrides
        )[model_name]
        require_requested_device(self.config.device)
        provider = SentenceTransformerEmbeddingProvider(
            model_name,
            device=self.config.device,
            batch_size=requested_batch_size,
            prompt="",
        )
        timing_device = automatic_timing_device(self.config.device)
        baseline_cuda_memory = current_cuda_memory(timing_device)
        reset_cuda_peak_memory(timing_device)
        load_recorder = LatencyRecorder(timing_device)
        load_recorder.measure(provider.load)
        resolved_device = provider.resolved_device
        if is_cuda_device(self.config.device) and not is_cuda_device(resolved_device):
            raise RuntimeError(
                f"requested CUDA for {model_name}, but the model resolved to {resolved_device!r}"
            )
        dimension = provider.embedding_dimension
        index_spec = model_index_spec(self.config.index_root, model_name)
        index_spec.persist_directory.mkdir(parents=True, exist_ok=True)
        validate_index_manifest(
            index_spec.persist_directory,
            model_name=model_name,
            embedding_dimension=dimension,
            collection_name=index_spec.collection_name,
        )

        store_holder: dict[str, ChromaVectorStore] = {}
        embedding_recorder = LatencyRecorder(resolved_device)

        def build() -> None:
            store = ChromaVectorStore(
                index_spec.persist_directory,
                collection_name=index_spec.collection_name,
            )
            store_holder["store"] = store
            store.prepare_index(model_name, rebuild=True)
            texts = [build_search_text(chunk) for chunk in chunks]
            while True:
                try:
                    embeddings = embedding_recorder.measure(
                        lambda: provider.embed_documents(texts)
                    )
                    break
                except RuntimeError as exc:
                    if not is_cuda_oom(exc) or provider.batch_size == 1:
                        raise
                    provider.set_batch_size(max(1, provider.batch_size // 2))
                    empty_cuda_cache()
            validate_embedding_matrix(
                embeddings,
                expected_count=len(chunks),
                expected_dimension=dimension,
            )
            store.upsert(chunks, embeddings)

        total_recorder = LatencyRecorder(resolved_device)
        total_recorder.measure(build)
        store = store_holder["store"]
        manifest = {
            "schema_version": BENCHMARK_SCHEMA_VERSION,
            "model_name": model_name,
            "model_revision": provider.model_revision,
            "embedding_dimension": dimension,
            "normalized_embeddings": True,
            "prompt": "",
            "batch_size": provider.batch_size,
            "collection_name": index_spec.collection_name,
            "index_schema_version": INDEX_SCHEMA_VERSION,
            "search_text_version": SEARCH_TEXT_VERSION,
        }
        write_index_manifest(index_spec.persist_directory, manifest)
        peak_total = peak_cuda_memory(resolved_device)
        peak_incremental = (
            max(0, peak_total - baseline_cuda_memory)
            if peak_total is not None and baseline_cuda_memory is not None
            else None
        )
        index_metrics: dict[str, object] = {
            **manifest,
            "model_load_seconds": load_recorder.summary().mean_ms / 1000.0,
            "index_embedding_seconds": sum(embedding_recorder.samples_ms) / 1000.0,
            "total_index_build_seconds": total_recorder.summary().mean_ms / 1000.0,
            "number_of_chunks": len(chunks),
            "requested_batch_size": requested_batch_size,
            "effective_batch_size": provider.batch_size,
            "requested_device": self.config.device,
            "device": resolved_device,
            "max_sequence_length": provider.max_sequence_length,
            "peak_cuda_memory_bytes": peak_incremental,
            "peak_cuda_memory_total_bytes": peak_total,
            "collection_size": store.count(),
            "collection_disk_bytes": directory_size(index_spec.persist_directory),
            "index_persistence_path": str(index_spec.persist_directory.resolve()),
            "cuda_synchronized_timing": is_cuda_device(resolved_device),
        }
        return provider, store, index_metrics

    def _evaluate_mode(
        self,
        mode: str,
        provider,
        store,
        chunks,
        cases,
        bm25_retriever,
        graph_index,
    ) -> dict[str, object]:
        config = self.config.retrieval
        device = provider.resolved_device
        dense_recorder = LatencyRecorder(device)
        dense: Retriever = TimedRetriever(
            DenseRetriever(SemanticSearcher(provider, store)),
            dense_recorder,
        )
        candidate: Retriever = dense
        if mode != "dense":
            candidate = HybridRetriever(
                dense,
                bm25_retriever,
                candidate_k=config.candidate_k,
                rrf_k=config.rrf_k,
                dense_weight=config.dense_weight,
                bm25_weight=config.bm25_weight,
            )
        if mode in {"graph", "graph-reranked"}:
            candidate = GraphAugmentedRetriever(
                candidate,
                graph_index,
                chunks,
                seed_k=config.graph_seed_k,
                max_depth=config.graph_depth,
                direction=config.graph_direction,
                max_graph_nodes=config.max_graph_nodes,
                max_chunks_per_graph_node=config.max_chunks_per_graph_node,
                graph_weight=config.graph_weight,
                distance_decay=config.graph_distance_decay,
                navigation_penalty=config.graph_navigation_penalty,
                rrf_k=config.rrf_k,
            )

        reranker_recorder: LatencyRecorder | None = None
        if mode in {"reranked", "graph-reranked"}:
            reranker = self._get_model_reranker()
            reranker_recorder = LatencyRecorder(reranker.resolved_device)
            candidate = RoleScopeAwareRetriever(
                RerankedRetriever(
                    RoleScopeAwareRetriever(
                        candidate,
                        candidate_k=max(
                            ROLE_SCOPE_PREFILTER_MIN_CANDIDATE_K,
                            config.rerank_candidate_k * 2,
                        ),
                        adjustment_scale=ROLE_SCOPE_PREFILTER_SCORE_SCALE,
                        focus_relation_clause=True,
                        supplemental_chunks=chunks,
                    ),
                    TimedReranker(reranker, reranker_recorder),
                    candidate_k=config.rerank_candidate_k,
                ),
                candidate_k=config.rerank_candidate_k,
                normalize_base_scores=True,
            )

        total_recorder = LatencyRecorder(device)
        report = RetrievalEvaluator().evaluate(
            TimedRetriever(candidate, total_recorder),
            cases,
            retrieve_k=config.retrieve_k,
            retriever_name=mode,
        )
        latency: dict[str, object] = {
            "total": asdict(total_recorder.summary()),
            "dense_component": asdict(dense_recorder.summary()),
        }
        if reranker_recorder is not None:
            latency["reranker_component"] = asdict(reranker_recorder.summary())
        return {
            "status": "completed",
            "quality": evaluation_report_payload(report),
            "latency": latency,
        }

    def _get_model_reranker(self) -> SentenceTransformerCrossEncoderReranker:
        if self._model_reranker is None:
            require_requested_device(self.config.reranker_device)
            reranker = SentenceTransformerCrossEncoderReranker(
                self.config.retrieval.reranker_model,
                device=self.config.reranker_device,
                batch_size=self.config.retrieval.reranker_batch_size,
            )
            recorder = LatencyRecorder(automatic_timing_device(self.config.reranker_device))
            recorder.measure(reranker.load)
            if is_cuda_device(self.config.reranker_device) and not is_cuda_device(
                reranker.resolved_device
            ):
                raise RuntimeError(
                    "requested CUDA for the reranker, but it resolved to "
                    f"{reranker.resolved_device!r}"
                )
            self._model_reranker = reranker
            self._model_reranker_metadata = {
                "model_name": reranker.model_name,
                "device": reranker.resolved_device,
                "batch_size": self.config.retrieval.reranker_batch_size,
                "load_seconds": recorder.summary().mean_ms / 1000.0,
            }
        return self._model_reranker

    def _checkpoint(self, result: dict[str, object]) -> None:
        result["updated_at"] = utc_timestamp()
        write_json_atomic(self.config.output_path, result)


def model_index_spec(index_root: Path, model_name: str) -> ModelIndexSpec:
    """Return a stable, dimension-isolated index identity for a supported model."""

    try:
        slug = MODEL_SLUGS[model_name]
    except KeyError as exc:
        raise ValueError(f"unsupported embedding model: {model_name}") from exc
    return ModelIndexSpec(
        model_name=model_name,
        slug=slug,
        persist_directory=index_root.expanduser() / slug,
        collection_name=f"{BENCHMARK_COLLECTION_PREFIX}_{slug.replace('-', '_')}",
    )


def resolve_batch_sizes(
    models: Sequence[str],
    overrides: Mapping[str, int] | None = None,
) -> dict[str, int]:
    """Resolve conservative defaults plus explicit per-model overrides."""

    selected = tuple(models)
    unsupported = sorted(set(selected) - set(DEFAULT_MODEL_BATCH_SIZES))
    if unsupported:
        raise ValueError(f"unsupported embedding model(s): {', '.join(unsupported)}")
    result = {model: DEFAULT_MODEL_BATCH_SIZES[model] for model in selected}
    for model, value in dict(overrides or {}).items():
        if model not in result:
            raise ValueError(f"batch-size override supplied for unselected model {model!r}")
        if value <= 0:
            raise ValueError("model batch sizes must be greater than zero")
        result[model] = value
    return result


def summarize_latencies(samples_ms: Sequence[float]) -> LatencySummary:
    """Return mean, median, and nearest-rank p95 in milliseconds."""

    values = [float(value) for value in samples_ms]
    if not values:
        return LatencySummary(0, 0.0, 0.0, 0.0)
    if not all(math.isfinite(value) and value >= 0 for value in values):
        raise ValueError("latency samples must be finite and non-negative")
    ordered = sorted(values)
    p95_index = max(0, math.ceil(0.95 * len(ordered)) - 1)
    return LatencySummary(
        sample_count=len(ordered),
        mean_ms=statistics.fmean(ordered),
        median_ms=statistics.median(ordered),
        p95_ms=ordered[p95_index],
    )


def measure_operation(
    operation: Callable[[], _T],
    *,
    device: str | None,
) -> tuple[_T, float]:
    """Measure one operation with CUDA synchronization when available."""

    cuda_synchronize(device)
    started = time.perf_counter()
    try:
        value = operation()
    finally:
        cuda_synchronize(device)
    return value, (time.perf_counter() - started) * 1000.0


def cuda_synchronize(device: str | None, torch_module: object | None = None) -> bool:
    """Synchronize CUDA safely; return false without importing/using unavailable CUDA."""

    if not is_cuda_device(device):
        return False
    torch = torch_module if torch_module is not None else optional_torch()
    cuda = getattr(torch, "cuda", None)
    if cuda is None or not bool(cuda.is_available()):
        return False
    try:
        cuda.synchronize(device)
    except TypeError:
        cuda.synchronize()
    return True


def is_cuda_device(device: str | None) -> bool:
    return isinstance(device, str) and device.casefold().startswith("cuda")


def automatic_timing_device(device: str | None) -> str | None:
    """Mirror Sentence Transformers' automatic CUDA preference for timing."""

    if device is not None:
        return device
    torch = optional_torch()
    if torch is not None and torch.cuda.is_available():
        return "cuda"
    return None


def require_requested_device(device: str | None) -> None:
    """Reject a requested CUDA run instead of silently falling back to CPU."""

    if not is_cuda_device(device):
        return
    torch = optional_torch()
    if torch is None or not bool(torch.cuda.is_available()):
        raise RuntimeError("CUDA was requested but PyTorch reports that CUDA is unavailable")


def validate_embedding_matrix(
    embeddings: Sequence[Sequence[float]],
    *,
    expected_count: int,
    expected_dimension: int,
) -> None:
    """Reject invalid shapes before Chroma can create a misleading collection."""

    if len(embeddings) != expected_count:
        raise ValueError(
            f"embedding count {len(embeddings)} does not match chunk count {expected_count}"
        )
    for index, embedding in enumerate(embeddings):
        if len(embedding) != expected_dimension:
            raise ValueError(
                f"embedding at index {index} has dimension {len(embedding)}; "
                f"expected native dimension {expected_dimension}"
            )
        if not all(math.isfinite(float(value)) for value in embedding):
            raise ValueError(f"embedding at index {index} contains a non-finite value")


def write_index_manifest(directory: Path, payload: Mapping[str, object]) -> None:
    """Persist and validate model/dimension identity beside the Chroma index."""

    validate_index_manifest(
        directory,
        model_name=str(payload.get("model_name", "")),
        embedding_dimension=int(payload.get("embedding_dimension", 0)),
        collection_name=str(payload.get("collection_name", "")),
    )
    write_json_atomic(directory / INDEX_MANIFEST_NAME, dict(payload))


def validate_index_manifest(
    directory: Path,
    *,
    model_name: str,
    embedding_dimension: int,
    collection_name: str,
) -> None:
    """Reject reuse of a benchmark path with incompatible model vectors."""

    path = directory / INDEX_MANIFEST_NAME
    if not path.exists():
        return
    existing = json.loads(path.read_text(encoding="utf-8"))
    expected = {
        "model_name": model_name,
        "embedding_dimension": embedding_dimension,
        "collection_name": collection_name,
    }
    for key, value in expected.items():
        if existing.get(key) != value:
            raise ValueError(
                f"benchmark index metadata mismatch for {key}: "
                f"{existing.get(key)!r} != {value!r}"
            )


def evaluation_report_payload(report: EvaluationReport) -> dict[str, object]:
    """Serialize the existing Benchmark v2 aggregation without redefining metrics."""

    return asdict(report)


def initial_result_payload(
    config: EmbeddingBenchmarkConfig,
    experiment_metadata: dict[str, object],
) -> dict[str, object]:
    """Create a result shape with BM25 outside model-specific results."""

    return {
        "schema_version": BENCHMARK_SCHEMA_VERSION,
        "status": "running",
        "created_at": utc_timestamp(),
        "updated_at": utc_timestamp(),
        "selected_models": list(config.models),
        "model_dependent_modes": list(MODEL_DEPENDENT_MODES),
        "retrieval_configuration": asdict(config.retrieval),
        "fairness": {
            "dense_only": True,
            "normalize_embeddings": True,
            "native_dimensions": True,
            "query_instructions": False,
            "bge_sparse": False,
            "bge_colbert": False,
            "dimension_truncation": False,
            "shared_bm25": True,
            "shared_graph": True,
            "shared_cross_encoder": config.retrieval.reranker_model,
        },
        "experiment_metadata": experiment_metadata,
        "bm25_reference": None,
        "models": {},
        "case_comparisons": [],
        "interpretation": {},
    }


def validate_resume_payload(
    payload: object,
    experiment_metadata: Mapping[str, object],
    retrieval_config: BenchmarkRetrievalConfig,
) -> None:
    """Prevent resuming into results produced from different frozen inputs."""

    if not isinstance(payload, dict):
        raise ValueError("resume result JSON must contain an object")
    if payload.get("schema_version") != BENCHMARK_SCHEMA_VERSION:
        raise ValueError("resume result schema version is incompatible")
    if payload.get("retrieval_configuration") != asdict(retrieval_config):
        raise ValueError("resume result uses different retrieval settings")
    previous_metadata = payload.get("experiment_metadata")
    if not isinstance(previous_metadata, dict):
        raise ValueError("resume result is missing experiment metadata")
    for key in (
        "pinakes_git_commit",
        "vault_git_commit",
        "chunks_sha256",
        "benchmark_sha256",
        "graph_sha256",
        "chunk_configuration",
        "sentence_transformers_version",
        "transformers_version",
        "torch_version",
        "cuda_runtime",
        "gpu_name",
    ):
        if previous_metadata.get(key) != experiment_metadata.get(key):
            raise ValueError(
                f"resume result uses different experiment metadata for {key}"
            )
    for key in ("requested_device", "requested_reranker_device"):
        if previous_metadata.get(key) != experiment_metadata.get(key):
            raise ValueError(f"resume result uses a different {key}")
    previous_batches = previous_metadata.get("batch_sizes")
    current_batches = experiment_metadata.get("batch_sizes")
    if isinstance(previous_batches, dict) and isinstance(current_batches, dict):
        for model_name in set(previous_batches) & set(current_batches):
            if previous_batches[model_name] != current_batches[model_name]:
                raise ValueError(
                    f"resume result uses a different batch size for {model_name}"
                )


def build_case_comparisons(models_payload: Mapping[str, object]) -> list[dict[str, object]]:
    """Record per-case rank winners and ties without inventing a combined score."""

    comparisons: list[dict[str, object]] = []
    for mode in MODEL_DEPENDENT_MODES:
        ranks_by_case: dict[str, dict[str, int | None]] = {}
        for model_name, raw_model in models_payload.items():
            if not isinstance(raw_model, dict):
                continue
            raw_modes = raw_model.get("modes")
            raw_mode = raw_modes.get(mode) if isinstance(raw_modes, dict) else None
            quality = raw_mode.get("quality") if isinstance(raw_mode, dict) else None
            query_results = quality.get("query_results") if isinstance(quality, dict) else None
            if not isinstance(query_results, (list, tuple)):
                continue
            for query_result in query_results:
                if not isinstance(query_result, dict):
                    continue
                case_id = query_result.get("case_id")
                rank = query_result.get("first_relevant_rank")
                if isinstance(case_id, str):
                    ranks_by_case.setdefault(case_id, {})[model_name] = (
                        rank if isinstance(rank, int) else None
                    )
        for case_id in sorted(ranks_by_case):
            ranks = ranks_by_case[case_id]
            finite_ranks = [rank for rank in ranks.values() if rank is not None]
            best_rank = min(finite_ranks) if finite_ranks else None
            winners = sorted(
                model for model, rank in ranks.items() if rank == best_rank
            ) if best_rank is not None else []
            comparisons.append(
                {
                    "mode": mode,
                    "case_id": case_id,
                    "first_relevant_rank_by_model": ranks,
                    "best_rank": best_rank,
                    "winners": winners,
                    "tie": len(winners) > 1,
                }
            )
    return comparisons


def build_interpretation(
    comparisons: Sequence[Mapping[str, object]],
) -> dict[str, object]:
    """Group case wins, ties, and rank convergence without scoring models."""

    wins_by_mode: dict[str, dict[str, object]] = {}
    by_mode_case: dict[tuple[str, str], Mapping[str, object]] = {}
    for comparison in comparisons:
        mode = comparison.get("mode")
        case_id = comparison.get("case_id")
        winners = comparison.get("winners")
        if not isinstance(mode, str) or not isinstance(case_id, str):
            continue
        by_mode_case[(mode, case_id)] = comparison
        mode_summary = wins_by_mode.setdefault(
            mode,
            {
                "unique_wins": {model: [] for model in EMBEDDING_BENCHMARK_MODELS},
                "ties": [],
                "no_model_hit": [],
            },
        )
        if not isinstance(winners, list) or not winners:
            mode_summary["no_model_hit"].append(case_id)  # type: ignore[union-attr]
        elif len(winners) > 1:
            mode_summary["ties"].append(case_id)  # type: ignore[union-attr]
        else:
            unique_wins = mode_summary["unique_wins"]
            if isinstance(unique_wins, dict):
                unique_wins.setdefault(str(winners[0]), []).append(case_id)

    collapsed: list[str] = []
    graph_reranked_equal: list[str] = []
    case_ids = sorted({case_id for _, case_id in by_mode_case})
    for case_id in case_ids:
        dense = by_mode_case.get(("dense", case_id))
        reranked = by_mode_case.get(("reranked", case_id))
        dense_ranks = _comparison_ranks(dense)
        reranked_ranks = _comparison_ranks(reranked)
        if (
            len(dense_ranks) >= 2
            and len(set(dense_ranks.values())) > 1
            and len(reranked_ranks) == len(dense_ranks)
            and len(set(reranked_ranks.values())) == 1
        ):
            collapsed.append(case_id)
        graph_ranks = _comparison_ranks(
            by_mode_case.get(("graph-reranked", case_id))
        )
        if len(graph_ranks) >= 2 and len(set(graph_ranks.values())) == 1:
            graph_reranked_equal.append(case_id)

    return {
        "wins_by_mode": wins_by_mode,
        "dense_rank_differences_collapsed_after_reranking": collapsed,
        "equal_graph_reranked_ranks_across_models": graph_reranked_equal,
        "note": "Case comparisons use first-relevant rank only; no combined model score is computed.",
    }


def _comparison_ranks(
    comparison: Mapping[str, object] | None,
) -> dict[str, int | None]:
    if not isinstance(comparison, Mapping):
        return {}
    ranks = comparison.get("first_relevant_rank_by_model")
    if not isinstance(ranks, dict):
        return {}
    return {
        str(model): rank if isinstance(rank, int) else None
        for model, rank in ranks.items()
    }


def collect_experiment_metadata(
    config: EmbeddingBenchmarkConfig,
    number_of_chunks: int,
) -> dict[str, object]:
    """Collect reproducibility metadata locally, without model-hub requests."""

    torch = optional_torch()
    cuda_available = bool(torch is not None and torch.cuda.is_available())
    gpu_name = None
    if cuda_available:
        try:
            gpu_name = str(torch.cuda.get_device_name())
        except (AssertionError, RuntimeError):
            gpu_name = None
    chunk_configuration = chunk_file_configuration(config.chunks_path)
    if chunk_configuration is not None:
        expected_chunk_configuration = {
            "max_chunk_chars": config.max_chunk_chars,
            "overlap_chars": config.overlap_chars,
        }
        if chunk_configuration != expected_chunk_configuration:
            raise ValueError(
                "chunks file uses a non-canonical chunk configuration: "
                f"{chunk_configuration!r}"
            )
    return {
        "pinakes_git_commit": git_commit(Path(__file__).resolve().parents[2]),
        "vault_git_commit": git_commit(config.vault_root) if config.vault_root else None,
        "chunks_file": str(config.chunks_path.expanduser().resolve()),
        "chunks_sha256": file_sha256(config.chunks_path),
        "benchmark_file": str(config.benchmark_path.expanduser().resolve()),
        "benchmark_sha256": file_sha256(config.benchmark_path),
        "graph_file": str(config.graph_path.expanduser().resolve()),
        "graph_sha256": file_sha256(config.graph_path),
        "chunk_configuration": chunk_configuration
        or {
            "max_chunk_chars": config.max_chunk_chars,
            "overlap_chars": config.overlap_chars,
            "source": "declared_for_legacy_chunks_file",
        },
        "number_of_chunks": number_of_chunks,
        "sentence_transformers_version": package_version("sentence-transformers"),
        "transformers_version": package_version("transformers"),
        "torch_version": getattr(torch, "__version__", None),
        "cuda_available": cuda_available,
        "cuda_runtime": getattr(getattr(torch, "version", None), "cuda", None),
        "gpu_name": gpu_name,
        "python_version": platform.python_version(),
        "operating_system": platform.platform(),
        "requested_device": config.device,
        "requested_reranker_device": config.reranker_device,
        "batch_sizes": resolve_batch_sizes(config.models, config.batch_size_overrides),
        "timestamp": utc_timestamp(),
    }


def render_comparison_tables(result: Mapping[str, object]) -> str:
    """Render concise quality and efficiency tables from machine results."""

    quality_rows: list[list[str]] = []
    reference = result.get("bm25_reference")
    if isinstance(reference, dict) and reference.get("status") == "completed":
        quality_rows.append(_quality_row("REFERENCE", "bm25", reference))
    models = result.get("models")
    if isinstance(models, dict):
        for model_name, model_payload in models.items():
            if not isinstance(model_payload, dict):
                continue
            modes = model_payload.get("modes")
            if not isinstance(modes, dict):
                continue
            for mode in MODEL_DEPENDENT_MODES:
                mode_payload = modes.get(mode)
                if isinstance(mode_payload, dict) and mode_payload.get("status") == "completed":
                    quality_rows.append(_quality_row(model_name, mode, mode_payload))

    quality_header = [
        "Model", "Mode", "Hit@1", "Hit@3", "Hit@5", "MRR", "Coverage@5", "Mean ms"
    ]
    sections = ["Quality", _format_table(quality_header, quality_rows)]

    efficiency_rows: list[list[str]] = []
    if isinstance(models, dict):
        for model_name, model_payload in models.items():
            if not isinstance(model_payload, dict):
                continue
            index = model_payload.get("index")
            modes = model_payload.get("modes")
            dense = modes.get("dense") if isinstance(modes, dict) else None
            if not isinstance(index, dict):
                continue
            dense_mean = _nested_number(dense, "latency", "total", "mean_ms")
            peak = index.get("peak_cuda_memory_bytes")
            efficiency_rows.append(
                [
                    model_name,
                    str(index.get("embedding_dimension", "-")),
                    _number(index.get("total_index_build_seconds"), digits=3),
                    _bytes(peak),
                    _number(dense_mean, digits=3),
                ]
            )
    sections.extend(
        [
            "",
            "Efficiency",
            _format_table(
                ["Model", "Dimension", "Index s", "Peak VRAM", "Dense mean ms"],
                efficiency_rows,
            ),
        ]
    )
    failures = _collect_failure_lines(result)
    if failures:
        sections.extend(["", "Failures", *failures])
    return "\n".join(sections)


def benchmark_succeeded(result: Mapping[str, object], models: Sequence[str]) -> bool:
    raw_models = result.get("models")
    return bool(
        isinstance(raw_models, dict)
        and all(
            isinstance(raw_models.get(model), dict)
            and raw_models[model].get("status") == "completed"
            for model in models
        )
    )


def failure_payload(stage: str, exc: BaseException) -> dict[str, object]:
    return {
        "stage": stage,
        "error_type": type(exc).__name__,
        "message": str(exc),
        "timestamp": utc_timestamp(),
    }


def write_json_atomic(path: Path, payload: Mapping[str, object]) -> None:
    output_path = path.expanduser()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(f".{output_path.name}.tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    temporary.replace(output_path)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.expanduser().open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def chunk_file_configuration(path: Path) -> dict[str, int] | None:
    """Read scanner-persisted chunk settings, retaining legacy compatibility."""

    payload = json.loads(path.expanduser().read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("chunks JSON must contain a top-level object")
    value = payload.get("chunking")
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValueError("chunks JSON field 'chunking' must be an object")
    max_chunk_chars = value.get("max_chunk_chars")
    overlap_chars = value.get("overlap_chars")
    if not isinstance(max_chunk_chars, int) or not isinstance(overlap_chars, int):
        raise ValueError("chunks JSON chunking values must be integers")
    return {
        "max_chunk_chars": max_chunk_chars,
        "overlap_chars": overlap_chars,
    }


def git_commit(path: Path | None) -> str | None:
    if path is None:
        return None
    try:
        completed = subprocess.run(
            ["git", "-C", str(path.expanduser()), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (FileNotFoundError, OSError, subprocess.SubprocessError):
        return None
    value = completed.stdout.strip()
    return value or None


def package_version(name: str) -> str | None:
    try:
        return importlib_metadata.version(name)
    except importlib_metadata.PackageNotFoundError:
        return None


def optional_torch():
    try:
        import torch
    except ImportError:
        return None
    return torch


def reset_cuda_peak_memory(device: str | None) -> None:
    torch = optional_torch()
    if is_cuda_device(device) and torch is not None and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)


def peak_cuda_memory(device: str | None) -> int | None:
    torch = optional_torch()
    if not is_cuda_device(device) or torch is None or not torch.cuda.is_available():
        return None
    return int(torch.cuda.max_memory_allocated(device))


def current_cuda_memory(device: str | None) -> int | None:
    torch = optional_torch()
    if not is_cuda_device(device) or torch is None or not torch.cuda.is_available():
        return None
    return int(torch.cuda.memory_allocated(device))


def empty_cuda_cache() -> None:
    torch = optional_torch()
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()


def is_cuda_oom(exc: BaseException) -> bool:
    return "cuda" in str(exc).casefold() and "out of memory" in str(exc).casefold()


def directory_size(path: Path) -> int:
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


def utc_timestamp() -> str:
    return datetime.now(UTC).isoformat()


def _quality_row(model_name: str, mode: str, payload: Mapping[str, object]) -> list[str]:
    quality = payload.get("quality")
    return [
        model_name,
        mode,
        _number(quality.get("hit_at_1") if isinstance(quality, dict) else None),
        _number(quality.get("hit_at_3") if isinstance(quality, dict) else None),
        _number(quality.get("hit_at_5") if isinstance(quality, dict) else None),
        _number(
            quality.get("mean_reciprocal_rank") if isinstance(quality, dict) else None
        ),
        _number(
            quality.get("document_coverage_at_5") if isinstance(quality, dict) else None
        ),
        _number(_nested_number(payload, "latency", "total", "mean_ms"), digits=3),
    ]


def _nested_number(value: object, *keys: str) -> float | int | None:
    current = value
    for key in keys:
        if not isinstance(current, dict):
            return None
        current = current.get(key)
    return current if isinstance(current, (float, int)) else None


def _number(value: object, *, digits: int = 4) -> str:
    return f"{float(value):.{digits}f}" if isinstance(value, (float, int)) else "-"


def _bytes(value: object) -> str:
    if not isinstance(value, int):
        return "-"
    return f"{value / (1024 ** 2):.1f} MiB"


def _format_table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    if not rows:
        return "(no completed results)"
    widths = [
        max(len(headers[index]), *(len(row[index]) for row in rows))
        for index in range(len(headers))
    ]
    lines = [
        " | ".join(value.ljust(widths[index]) for index, value in enumerate(headers)),
        "-+-".join("-" * width for width in widths),
    ]
    lines.extend(
        " | ".join(value.ljust(widths[index]) for index, value in enumerate(row))
        for row in rows
    )
    return "\n".join(lines)


def _collect_failure_lines(result: Mapping[str, object]) -> list[str]:
    failures: list[str] = []
    models = result.get("models")
    if not isinstance(models, dict):
        return failures
    for model_name, model_payload in models.items():
        if not isinstance(model_payload, dict):
            continue
        failure = model_payload.get("failure")
        if isinstance(failure, dict):
            failures.append(
                f"- {model_name} [{failure.get('stage')}]: {failure.get('message')}"
            )
        modes = model_payload.get("modes")
        if isinstance(modes, dict):
            for mode, mode_payload in modes.items():
                mode_failure = (
                    mode_payload.get("failure") if isinstance(mode_payload, dict) else None
                )
                if isinstance(mode_failure, dict):
                    failures.append(
                        f"- {model_name}/{mode} [{mode_failure.get('stage')}]: "
                        f"{mode_failure.get('message')}"
                    )
    return failures
