from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import pytest

from pinakes import cli, embedding_benchmark
from pinakes.embedding_benchmark import (
    EMBEDDING_BENCHMARK_MODELS,
    BenchmarkRetrievalConfig,
    EmbeddingBenchmarkConfig,
    EmbeddingBenchmarkRunner,
    ModelBenchmarkError,
    build_case_comparisons,
    build_interpretation,
    chunk_file_configuration,
    cuda_synchronize,
    evaluation_report_payload,
    initial_result_payload,
    model_index_spec,
    resolve_batch_sizes,
    summarize_latencies,
    validate_embedding_matrix,
    validate_index_manifest,
    write_index_manifest,
    write_json_atomic,
)
from pinakes.evaluation import EvaluationCase, RetrievalEvaluator
from pinakes.models import Chunk
from pinakes.vector_store import SearchResult


def make_chunk(
    *,
    chunk_id: str = "chunk-1",
    source_path: str = "Projects/Atlas.md",
) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        doc_id=f"doc-{chunk_id}",
        text="Atlas evidence",
        source_path=source_path,
        title="Atlas",
        heading_path=["Result"],
        start_line=1,
        end_line=2,
        vault_section="Projects",
        doc_type="project",
        is_template=False,
        content_hash=f"hash-{chunk_id}",
        wikilinks=[],
        has_table=False,
        has_code_block=False,
        has_list=False,
    )


class StaticRetriever:
    def __init__(self, results: list[SearchResult]) -> None:
        self.results = results

    def search(self, query: str, *, top_k: int = 5) -> list[SearchResult]:
        return self.results[:top_k]


def benchmark_config(tmp_path: Path, **kwargs: object) -> EmbeddingBenchmarkConfig:
    values: dict[str, object] = {
        "chunks_path": tmp_path / "chunks.json",
        "benchmark_path": tmp_path / "benchmark.json",
        "graph_path": tmp_path / "graph.json",
        "index_root": tmp_path / "indexes",
        "output_path": tmp_path / "results.json",
    }
    values.update(kwargs)
    return EmbeddingBenchmarkConfig(**values)


def test_each_model_has_a_separate_directory_and_collection(tmp_path: Path) -> None:
    specs = [model_index_spec(tmp_path, model) for model in EMBEDDING_BENCHMARK_MODELS]

    assert [spec.slug for spec in specs] == ["minilm", "bge-m3", "qwen3-0.6b"]
    assert len({spec.persist_directory for spec in specs}) == 3
    assert len({spec.collection_name for spec in specs}) == 3


def test_index_manifests_are_isolated_by_model(tmp_path: Path) -> None:
    minilm = model_index_spec(tmp_path, EMBEDDING_BENCHMARK_MODELS[0])
    bge = model_index_spec(tmp_path, EMBEDDING_BENCHMARK_MODELS[1])
    minilm.persist_directory.mkdir(parents=True)
    bge.persist_directory.mkdir(parents=True)

    write_index_manifest(
        minilm.persist_directory,
        {
            "model_name": minilm.model_name,
            "embedding_dimension": 384,
            "collection_name": minilm.collection_name,
        },
    )
    write_index_manifest(
        bge.persist_directory,
        {
            "model_name": bge.model_name,
            "embedding_dimension": 1024,
            "collection_name": bge.collection_name,
        },
    )

    assert json.loads(
        (minilm.persist_directory / "benchmark-index.json").read_text(encoding="utf-8")
    )["model_name"] == EMBEDDING_BENCHMARK_MODELS[0]
    assert json.loads(
        (bge.persist_directory / "benchmark-index.json").read_text(encoding="utf-8")
    )["embedding_dimension"] == 1024


def test_incompatible_dimensions_cannot_reuse_a_benchmark_index(tmp_path: Path) -> None:
    directory = tmp_path / "index"
    directory.mkdir()
    write_index_manifest(
        directory,
        {
            "model_name": "model-a",
            "embedding_dimension": 384,
            "collection_name": "collection-a",
        },
    )

    with pytest.raises(ValueError, match="embedding_dimension"):
        validate_index_manifest(
            directory,
            model_name="model-a",
            embedding_dimension=1024,
            collection_name="collection-a",
        )


def test_embedding_shape_validation_rejects_non_native_dimensions() -> None:
    with pytest.raises(ValueError, match="expected native dimension 3"):
        validate_embedding_matrix([[1.0, 2.0]], expected_count=1, expected_dimension=3)


def test_benchmark_result_serialization_reuses_evaluation_report(tmp_path: Path) -> None:
    chunk = make_chunk()
    cases = [
        EvaluationCase(
            case_id="case-1",
            query="Atlas",
            relevant_chunk_ids=frozenset(),
            relevant_sources=frozenset({"Projects/Atlas.md"}),
            category="factual_lookup",
            requires_graph=False,
            difficulty="easy",
            primary_sources=frozenset({"Projects/Atlas.md", "Projects/Beta.md"}),
            benchmark_version="2",
        )
    ]
    report = RetrievalEvaluator().evaluate(
        StaticRetriever([SearchResult(chunk, 1.0)]),
        cases,
        retrieve_k=10,
        retriever_name="dense",
    )
    payload = evaluation_report_payload(report)
    output = tmp_path / "result.json"

    write_json_atomic(output, payload)
    restored = json.loads(output.read_text(encoding="utf-8"))

    assert restored["hit_at_1"] == 1.0
    assert restored["category_metrics"][0]["group"] == "factual_lookup"
    assert restored["graph_requirement_metrics"][0]["group"] == "false"
    assert restored["difficulty_metrics"][0]["group"] == "easy"
    assert restored["document_coverage_at_5"] == 0.5


def test_chunk_file_configuration_is_read_without_changing_chunks(tmp_path: Path) -> None:
    path = tmp_path / "chunks.json"
    path.write_text(
        json.dumps(
            {
                "chunking": {"max_chunk_chars": 2000, "overlap_chars": 250},
                "documents": [],
                "chunks": [],
            }
        ),
        encoding="utf-8",
    )

    assert chunk_file_configuration(path) == {
        "max_chunk_chars": 2000,
        "overlap_chars": 250,
    }


def test_latency_summary_uses_nearest_rank_p95() -> None:
    summary = summarize_latencies(range(1, 21))

    assert summary.sample_count == 20
    assert summary.mean_ms == 10.5
    assert summary.median_ms == 10.5
    assert summary.p95_ms == 19.0


def test_cuda_timing_helper_is_a_noop_when_cuda_is_unavailable() -> None:
    class UnavailableCuda:
        def is_available(self) -> bool:
            return False

        def synchronize(self, device: str | None = None) -> None:
            raise AssertionError("synchronize must not be called")

    class FakeTorch:
        cuda = UnavailableCuda()

    assert cuda_synchronize("cuda", FakeTorch()) is False
    assert cuda_synchronize("cpu", FakeTorch()) is False


def test_model_batch_size_defaults_and_overrides() -> None:
    resolved = resolve_batch_sizes(
        EMBEDDING_BENCHMARK_MODELS,
        {"BAAI/bge-m3": 4},
    )

    assert resolved == {
        "sentence-transformers/all-MiniLM-L6-v2": 64,
        "BAAI/bge-m3": 4,
        "Qwen/Qwen3-Embedding-0.6B": 8,
    }


def test_index_build_uses_native_dimension_normalization_and_isolated_metadata(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model_name = EMBEDDING_BENCHMARK_MODELS[0]

    class FakeProvider:
        instance: "FakeProvider | None" = None

        def __init__(self, selected_model, *, device, batch_size, prompt) -> None:
            self.model_name = selected_model
            self.requested_device = device
            self.batch_size = batch_size
            self.prompt = prompt
            self.resolved_device = "cpu"
            self.embedding_dimension = 3
            self.max_sequence_length = 256
            self.model_revision = "cached-revision"
            FakeProvider.instance = self

        def load(self) -> None:
            return None

        def embed_documents(self, texts):
            return [[1.0, 0.0, 0.0] for _ in texts]

        def set_batch_size(self, batch_size: int) -> None:
            self.batch_size = batch_size

    class FakeStore:
        instance: "FakeStore | None" = None

        def __init__(self, persist_directory, *, collection_name) -> None:
            self.persist_directory = persist_directory
            self.collection_name = collection_name
            self.embeddings = []
            FakeStore.instance = self

        def prepare_index(self, embedding_model: str, *, rebuild: bool = False) -> bool:
            assert embedding_model == model_name
            assert rebuild is True
            return True

        def upsert(self, chunks, embeddings) -> None:
            self.embeddings = list(embeddings)

        def count(self) -> int:
            return len(self.embeddings)

    monkeypatch.setattr(
        embedding_benchmark,
        "SentenceTransformerEmbeddingProvider",
        FakeProvider,
    )
    monkeypatch.setattr(embedding_benchmark, "ChromaVectorStore", FakeStore)
    monkeypatch.setattr(embedding_benchmark, "optional_torch", lambda: None)
    config = benchmark_config(tmp_path, models=(model_name,))

    _, _, metrics = EmbeddingBenchmarkRunner(config)._build_index(
        model_name,
        [make_chunk()],
    )

    assert FakeProvider.instance is not None
    assert FakeProvider.instance.prompt == ""
    assert metrics["embedding_dimension"] == 3
    assert metrics["normalized_embeddings"] is True
    assert metrics["model_revision"] == "cached-revision"
    assert metrics["collection_size"] == 1
    assert metrics["effective_batch_size"] == 64
    assert metrics["collection_name"] == model_index_spec(
        config.index_root, model_name
    ).collection_name


def test_bm25_is_a_single_model_independent_reference(tmp_path: Path) -> None:
    config = benchmark_config(tmp_path)
    result = initial_result_payload(
        config,
        {"chunks_sha256": "a", "benchmark_sha256": "b", "graph_sha256": "c"},
    )

    assert result["bm25_reference"] is None
    assert "bm25" not in result["model_dependent_modes"]
    assert result["fairness"]["shared_bm25"] is True


def test_retrieval_parameters_are_global_and_frozen_for_all_models(tmp_path: Path) -> None:
    config = benchmark_config(tmp_path)
    result = initial_result_payload(config, {})

    assert result["retrieval_configuration"] == asdict(BenchmarkRetrievalConfig())
    assert result["retrieval_configuration"]["candidate_k"] == 20
    assert result["retrieval_configuration"]["graph_weight"] == 0.5
    with pytest.raises(Exception):
        config.retrieval.candidate_k = 99  # type: ignore[misc]


def test_partial_results_survive_when_a_later_model_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    selected = EMBEDDING_BENCHMARK_MODELS[:2]
    config = benchmark_config(tmp_path, models=selected)
    chunk = make_chunk()
    monkeypatch.setattr(embedding_benchmark, "load_chunks", lambda path: [chunk])
    monkeypatch.setattr(
        embedding_benchmark,
        "load_evaluation_cases",
        lambda path: [
            EvaluationCase(
                case_id="case-1",
                query="Atlas",
                relevant_chunk_ids=frozenset(),
                relevant_sources=frozenset({chunk.source_path}),
                benchmark_version="2",
            )
        ],
    )
    monkeypatch.setattr(embedding_benchmark, "validate_benchmark_documents", lambda *args: None)
    monkeypatch.setattr(embedding_benchmark, "load_graph", lambda path: object())
    monkeypatch.setattr(embedding_benchmark, "GraphIndex", lambda graph: object())
    monkeypatch.setattr(embedding_benchmark, "BM25Retriever", lambda chunks: object())
    monkeypatch.setattr(
        embedding_benchmark,
        "collect_experiment_metadata",
        lambda config, count: {
            "chunks_sha256": "a",
            "benchmark_sha256": "b",
            "graph_sha256": "c",
        },
    )
    monkeypatch.setattr(embedding_benchmark, "empty_cuda_cache", lambda: None)

    class StubRunner(EmbeddingBenchmarkRunner):
        def _run_bm25_reference(self, retriever, cases):
            return {"status": "completed", "model_independent": True}

        def _run_model(
            self,
            model_name,
            chunks,
            cases,
            bm25_retriever,
            graph_index,
            checkpoint,
        ):
            if model_name == selected[1]:
                raise ModelBenchmarkError("load", RuntimeError("offline model missing"))
            payload = {"status": "completed", "modes": {}}
            checkpoint(payload)
            return payload

    result = StubRunner(config).run()
    restored = json.loads(config.output_path.read_text(encoding="utf-8"))

    assert result["status"] == "completed_with_failures"
    assert restored["models"][selected[0]]["status"] == "completed"
    assert restored["models"][selected[1]]["failure"]["stage"] == "load"
    assert "offline model missing" in restored["models"][selected[1]]["failure"]["message"]


def test_case_comparison_records_wins_and_ties() -> None:
    models = {
        "model-a": {
            "modes": {
                "dense": {
                    "quality": {"query_results": [{"case_id": "q1", "first_relevant_rank": 1}]}
                }
            }
        },
        "model-b": {
            "modes": {
                "dense": {
                    "quality": {"query_results": [{"case_id": "q1", "first_relevant_rank": 1}]}
                }
            }
        },
    }

    comparison = build_case_comparisons(models)[0]

    assert comparison["winners"] == ["model-a", "model-b"]
    assert comparison["tie"] is True


def test_interpretation_records_rank_differences_that_reranking_collapses() -> None:
    comparisons = [
        {
            "mode": "dense",
            "case_id": "q1",
            "first_relevant_rank_by_model": {"model-a": 1, "model-b": 3},
            "winners": ["model-a"],
        },
        {
            "mode": "reranked",
            "case_id": "q1",
            "first_relevant_rank_by_model": {"model-a": 1, "model-b": 1},
            "winners": ["model-a", "model-b"],
        },
        {
            "mode": "graph-reranked",
            "case_id": "q1",
            "first_relevant_rank_by_model": {"model-a": 2, "model-b": 2},
            "winners": ["model-a", "model-b"],
        },
    ]

    interpretation = build_interpretation(comparisons)

    assert interpretation["dense_rank_differences_collapsed_after_reranking"] == ["q1"]
    assert interpretation["equal_graph_reranked_ranks_across_models"] == ["q1"]


def test_benchmark_cli_parses_models_and_batch_override() -> None:
    args = cli._build_parser().parse_args(
        [
            "benchmark-embeddings",
            "--models",
            "BAAI/bge-m3",
            "--batch-size",
            "BAAI/bge-m3=4",
            "--device",
            "cuda",
        ]
    )

    assert args.command == "benchmark-embeddings"
    assert args.models == ["BAAI/bge-m3"]
    assert args.model_batch_sizes == [("BAAI/bge-m3", 4)]
    assert args.device == "cuda"


def test_benchmark_cli_dispatches_without_downloading_models(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    selected = EMBEDDING_BENCHMARK_MODELS[0]
    seen: dict[str, object] = {}

    class FakeRunner:
        def __init__(self, config) -> None:
            seen["config"] = config

        def run(self):
            return {
                "bm25_reference": None,
                "models": {selected: {"status": "completed", "modes": {}}},
            }

    monkeypatch.setattr(cli, "EmbeddingBenchmarkRunner", FakeRunner)
    output = tmp_path / "result.json"

    status = cli.main(
        [
            "benchmark-embeddings",
            "--models",
            selected,
            "--output",
            str(output),
        ]
    )

    assert status == 0
    assert seen["config"].models == (selected,)
    assert "Quality" in capsys.readouterr().out


@pytest.mark.parametrize(
    "arguments",
    [
        ["--models", "unknown/model"],
        ["--batch-size", "BAAI/bge-m3=0"],
        ["--batch-size", "unknown/model=8"],
    ],
)
def test_benchmark_cli_rejects_invalid_model_arguments(arguments: list[str]) -> None:
    with pytest.raises(SystemExit):
        cli._build_parser().parse_args(["benchmark-embeddings", *arguments])
