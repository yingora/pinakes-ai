import argparse
import json
from dataclasses import replace
from pathlib import Path

import pytest

from pinakes import cli
from pinakes.answering import (
    INSUFFICIENT_EVIDENCE_ANSWER,
    AnswerResult,
    GroundingStatus,
    SourceCitation,
)
from pinakes.context import EvidenceContext, EvidenceSource
from pinakes.evaluation import (
    EvaluationCase,
    EvaluationReport,
    GroupedEvaluationMetrics,
    QueryEvaluationResult,
)
from pinakes.graph import GraphIndex, KnowledgeGraphBuilder, save_graph
from pinakes.graph_models import GraphDocument
from pinakes.indexing import IndexingReport
from pinakes.incremental import UpdateReport
from pinakes.llm import LLMConnectionError
from pinakes.models import Chunk
from pinakes.models import WikiLink
from pinakes.search_text import SEARCH_TEXT_VERSION
from pinakes.vector_store import INDEX_SCHEMA_VERSION, SearchResult


def make_chunk() -> Chunk:
    return Chunk(
        chunk_id="chunk_1",
        doc_id="doc_1",
        text="Important lab note.",
        source_path="projects/example.md",
        title="Example",
        heading_path=["Example"],
        start_line=1,
        end_line=2,
        vault_section="projects",
        doc_type="project",
        is_template=False,
        content_hash="abc",
        wikilinks=[],
        has_table=False,
        has_code_block=False,
        has_list=False,
    )


class FakeProvider:
    def __init__(self, model_name: str, *, device: str | None = None, batch_size: int = 32) -> None:
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size


class FakeStore:
    count_value = 1

    def __init__(self, persist_dir: Path, *, collection_name: str) -> None:
        self.persist_dir = persist_dir
        self.collection_name = collection_name

    def count(self) -> int:
        return self.count_value

    def validate_compatibility(self, embedding_model: str) -> None:
        return None


class FakeIndexer:
    seen_chunks: list[Chunk] = []
    seen_rebuild = False

    def __init__(self, provider: FakeProvider, store: FakeStore) -> None:
        self.provider = provider
        self.store = store

    def index(self, chunks: list[Chunk], *, rebuild: bool = False) -> IndexingReport:
        FakeIndexer.seen_chunks = chunks
        FakeIndexer.seen_rebuild = rebuild
        return IndexingReport(
            input_chunks=len(chunks),
            indexed_chunks=len(chunks),
            collection_size=len(chunks),
            embedding_model=self.provider.model_name,
            search_text_version=SEARCH_TEXT_VERSION,
            index_schema_version=INDEX_SCHEMA_VERSION,
            rebuilt=rebuild,
        )


class FakeIncrementalIndexer:
    seen_init: dict[str, object] = {}
    seen_update: dict[str, object] = {}

    def __init__(self, provider: FakeProvider, store: FakeStore, **kwargs: object) -> None:
        self.seen_init = {"provider": provider, "store": store, **kwargs}
        FakeIncrementalIndexer.seen_init = self.seen_init

    def update(self, vault: Path, **kwargs: object) -> UpdateReport:
        FakeIncrementalIndexer.seen_update = {"vault": vault, **kwargs}
        return UpdateReport(
            added_documents=("C.md",),
            modified_documents=("A.md",),
            deleted_documents=("B.md",),
            unchanged_documents=("D.md", "E.md"),
            removed_chunks=3,
            embedded_chunks=4,
            total_documents=4,
            total_chunks=8,
            graph_nodes=4,
            graph_edges=2,
            unresolved_links=1,
            rebuild=bool(kwargs.get("rebuild")),
        )


class FakeSearcher:
    results: list[SearchResult] = [SearchResult(chunk=make_chunk(), score=0.81234)]
    seen_query = ""
    seen_top_k = 0

    def __init__(self, provider: FakeProvider, store: FakeStore) -> None:
        self.provider = provider
        self.store = store

    def search(self, query: str, *, top_k: int = 5) -> list[SearchResult]:
        FakeSearcher.seen_query = query
        FakeSearcher.seen_top_k = top_k
        return self.results


class FakeBM25Retriever:
    results: list[SearchResult] = [SearchResult(chunk=make_chunk(), score=2.5)]

    def __init__(self, chunks: list[Chunk]) -> None:
        self.chunks = chunks

    def search(self, query: str, *, top_k: int = 5) -> list[SearchResult]:
        return self.results[:top_k]


class FakeCrossEncoderReranker:
    instances: list["FakeCrossEncoderReranker"] = []

    def __init__(
        self,
        model_name: str,
        *,
        device: str | None = None,
        batch_size: int = 16,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self.calls: list[tuple[str, list[SearchResult], int]] = []
        self.instances.append(self)

    def rerank(
        self,
        query: str,
        candidates: list[SearchResult],
        *,
        top_k: int,
    ) -> list[SearchResult]:
        self.calls.append((query, list(candidates), top_k))
        return [
            SearchResult(chunk=result.chunk, score=0.75)
            for result in candidates[:top_k]
        ]


def test_existing_scan_command_still_dispatches(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, argparse.Namespace] = {}

    def fake_scan(args: argparse.Namespace) -> int:
        seen["args"] = args
        return 0

    monkeypatch.setattr(cli, "_scan", fake_scan)

    assert cli.main(["scan", "--vault", "vault", "--output", "chunks.json"]) == 0
    assert seen["args"].vault == Path("vault")


def test_scan_persists_chunk_configuration(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    output = tmp_path / "chunks.json"
    monkeypatch.setattr(cli, "_load_vault", lambda *args, **kwargs: ([], [], 0))

    assert cli.main(
        [
            "scan",
            "--vault",
            "vault",
            "--output",
            str(output),
            "--max-chunk-chars",
            "2000",
            "--overlap-chars",
            "250",
        ]
    ) == 0

    assert json.loads(output.read_text(encoding="utf-8"))["chunking"] == {
        "max_chunk_chars": 2000,
        "overlap_chars": 250,
    }


def test_existing_inspect_command_still_dispatches(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, argparse.Namespace] = {}

    def fake_inspect(args: argparse.Namespace) -> int:
        seen["args"] = args
        return 0

    monkeypatch.setattr(cli, "_inspect", fake_inspect)

    assert cli.main(["inspect", "--vault", "vault"]) == 0
    assert seen["args"].vault == Path("vault")


def test_update_command_delegates_and_prints_typed_report(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(cli, "SentenceTransformerEmbeddingProvider", FakeProvider)
    monkeypatch.setattr(cli, "ChromaVectorStore", FakeStore)
    monkeypatch.setattr(cli, "IncrementalIndexer", FakeIncrementalIndexer)

    result = cli.main(
        [
            "update",
            "--vault",
            "vault",
            "--chunks",
            "custom-chunks.json",
            "--persist-dir",
            "custom-index",
            "--graph",
            "custom-graph.json",
            "--state",
            "custom-state.json",
            "--journal",
            "custom-journal.json",
            "--collection",
            "lab",
            "--model",
            "fake-model",
            "--device",
            "cpu",
            "--batch-size",
            "4",
            "--max-chunk-chars",
            "1000",
            "--overlap-chars",
            "100",
            "--include-extensionless",
            "--rebuild",
        ]
    )

    assert result == 0
    assert FakeIncrementalIndexer.seen_init["collection_name"] == "lab"
    assert FakeIncrementalIndexer.seen_init["max_chunk_chars"] == 1000
    assert FakeIncrementalIndexer.seen_init["overlap_chars"] == 100
    assert FakeIncrementalIndexer.seen_init["include_extensionless"] is True
    assert FakeIncrementalIndexer.seen_update == {
        "vault": Path("vault"),
        "chunks_path": Path("custom-chunks.json"),
        "graph_path": Path("custom-graph.json"),
        "state_path": Path("custom-state.json"),
        "journal_path": Path("custom-journal.json"),
        "rebuild": True,
    }
    output = capsys.readouterr().out
    assert "Added documents: 1" in output
    assert "Modified documents: 1" in output
    assert "Deleted documents: 1" in output
    assert "Unchanged documents: 2" in output
    assert "Removed stale chunks: 3" in output
    assert "Embedded chunks: 4" in output
    assert "Index mode: full rebuild" in output


def test_update_command_defaults_are_canonical() -> None:
    args = cli._build_parser().parse_args(["update", "--vault", "vault"])

    assert args.chunks == Path("output/chunks.json")
    assert args.persist_dir == Path(".pinakes/index")
    assert args.graph == Path(".pinakes/graph.json")
    assert args.state == Path(".pinakes/index-state.json")
    assert args.journal == Path(".pinakes/update-journal.json")
    assert args.max_chunk_chars == 2000
    assert args.overlap_chars == 250
    assert args.rebuild is False


def test_index_command_parses_main_arguments(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    chunk = make_chunk()
    monkeypatch.setattr(cli, "load_chunks", lambda path: [chunk])
    monkeypatch.setattr(cli, "SentenceTransformerEmbeddingProvider", FakeProvider)
    monkeypatch.setattr(cli, "ChromaVectorStore", FakeStore)
    monkeypatch.setattr(cli, "Indexer", FakeIndexer)

    result = cli.main(
        [
            "index",
            "--input",
            "chunks.json",
            "--persist-dir",
            "index-dir",
            "--collection",
            "lab_chunks",
            "--model",
            "fake-model",
            "--device",
            "cpu",
            "--batch-size",
            "4",
            "--rebuild",
        ]
    )

    assert result == 0
    assert FakeIndexer.seen_chunks == [chunk]
    assert FakeIndexer.seen_rebuild is True
    output = capsys.readouterr().out
    assert "Indexed 1 chunks" in output
    assert "Search-text version: 1" in output
    assert "Index schema version: 3" in output
    assert "Collection rebuilt: yes" in output


def test_search_command_parses_arguments_and_prints_result(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(cli, "SentenceTransformerEmbeddingProvider", FakeProvider)
    monkeypatch.setattr(cli, "ChromaVectorStore", FakeStore)
    monkeypatch.setattr(cli, "SemanticSearcher", FakeSearcher)

    result = cli.main(
        [
            "search",
            "--query",
            "failed experiment",
            "--persist-dir",
            "index-dir",
            "--collection",
            "lab_chunks",
            "--model",
            "fake-model",
            "--device",
            "cpu",
            "--top-k",
            "3",
        ]
    )

    output = capsys.readouterr().out
    assert result == 0
    assert FakeSearcher.seen_query == "failed experiment"
    assert FakeSearcher.seen_top_k == 3
    assert "source: projects/example.md" in output
    assert "score=0.8123" in output


def test_invalid_top_k_produces_nonzero_result() -> None:
    with pytest.raises(SystemExit) as excinfo:
        cli.main(["search", "--query", "query", "--top-k", "0"])

    assert excinfo.value.code == 2


def test_missing_chunks_file_produces_clear_failure(capsys: pytest.CaptureFixture[str]) -> None:
    result = cli.main(["index", "--input", "missing.json"])

    assert result == 1
    assert "Chunk JSON file does not exist" in capsys.readouterr().err


def test_search_empty_result_is_handled(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(cli, "SentenceTransformerEmbeddingProvider", FakeProvider)
    monkeypatch.setattr(cli, "ChromaVectorStore", FakeStore)
    monkeypatch.setattr(cli, "SemanticSearcher", FakeSearcher)
    FakeSearcher.results = []

    result = cli.main(["search", "--query", "nothing"])

    assert result == 0
    assert "No search results found." in capsys.readouterr().out
    FakeSearcher.results = [SearchResult(chunk=make_chunk(), score=0.81234)]


@pytest.mark.parametrize("mode", ["dense", "bm25", "hybrid", "reranked", "all"])
def test_evaluate_command_and_modes_parse(mode: str) -> None:
    args = cli._build_parser().parse_args(["evaluate", "--mode", mode])

    assert args.command == "evaluate"
    assert args.mode == mode


def test_invalid_evaluation_mode_is_rejected() -> None:
    with pytest.raises(SystemExit) as excinfo:
        cli.main(["evaluate", "--mode", "invalid"])

    assert excinfo.value.code == 2


def test_search_dense_is_default_and_other_modes_parse() -> None:
    parser = cli._build_parser()

    assert parser.parse_args(["search", "--query", "q"]).mode == "dense"
    assert parser.parse_args(["search", "--query", "q", "--mode", "bm25"]).mode == "bm25"
    assert parser.parse_args(["search", "--query", "q", "--mode", "hybrid"]).mode == "hybrid"
    assert parser.parse_args(["search", "--query", "q", "--mode", "reranked"]).mode == "reranked"


def test_reranker_arguments_parse_for_search_and_evaluate() -> None:
    parser = cli._build_parser()
    arguments = [
        "--reranker-model",
        "lab/model",
        "--reranker-device",
        "cpu",
        "--reranker-batch-size",
        "4",
        "--rerank-candidate-k",
        "12",
    ]

    for command in ("search", "evaluate"):
        prefix = [command]
        if command == "search":
            prefix.extend(["--query", "q"])
        args = parser.parse_args([*prefix, *arguments])
        assert args.reranker_model == "lab/model"
        assert args.reranker_device == "cpu"
        assert args.reranker_batch_size == 4
        assert args.rerank_candidate_k == 12


def test_missing_evaluation_file_produces_clear_failure(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    result = cli.main(["evaluate", "--evaluation", str(tmp_path / "missing.json")])

    assert result == 1
    assert "Evaluation JSON file does not exist" in capsys.readouterr().err


@pytest.mark.parametrize("command", ["search", "evaluate"])
def test_missing_chunks_file_is_clear_for_bm25_modes(
    command: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    arguments = [command, "--mode", "bm25", "--chunks", str(tmp_path / "missing.json")]
    if command == "search":
        arguments.extend(["--query", "q"])
    else:
        case = EvaluationCase("case", "q", frozenset({"chunk_1"}), frozenset())
        monkeypatch.setattr(cli, "load_evaluation_cases", lambda path: [case])

    result = cli.main(arguments)

    assert result == 1
    assert "Chunk JSON file does not exist" in capsys.readouterr().err


def test_empty_dense_index_is_handled(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(FakeStore, "count_value", 0)
    monkeypatch.setattr(cli, "ChromaVectorStore", FakeStore)

    result = cli.main(["search", "--query", "q"])

    assert result == 1
    assert "Run the index command first" in capsys.readouterr().err


def test_bm25_search_does_not_instantiate_embedding_provider(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(cli, "load_chunks", lambda path: [make_chunk()])
    monkeypatch.setattr(cli, "BM25Retriever", FakeBM25Retriever)

    def fail_provider(*args: object, **kwargs: object) -> None:
        raise AssertionError("embedding provider should not be created")

    monkeypatch.setattr(cli, "SentenceTransformerEmbeddingProvider", fail_provider)

    result = cli.main(["search", "--query", "ZEPHYR", "--mode", "bm25"])

    output = capsys.readouterr().out
    assert result == 0
    assert "score=2.5000" in output
    assert "source: projects/example.md" in output


def test_bm25_evaluation_does_not_instantiate_embedding_provider(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    case = EvaluationCase("case", "ZEPHYR", frozenset({"chunk_1"}), frozenset())
    monkeypatch.setattr(cli, "load_evaluation_cases", lambda path: [case])
    monkeypatch.setattr(cli, "load_chunks", lambda path: [make_chunk()])
    monkeypatch.setattr(cli, "BM25Retriever", FakeBM25Retriever)

    def fail_provider(*args: object, **kwargs: object) -> None:
        raise AssertionError("embedding provider should not be created")

    monkeypatch.setattr(cli, "SentenceTransformerEmbeddingProvider", fail_provider)

    result = cli.main(["evaluate", "--mode", "bm25"])

    assert result == 0
    assert "bm25" in capsys.readouterr().out


@pytest.mark.parametrize("mode", ["dense", "hybrid"])
def test_non_reranked_search_modes_do_not_instantiate_reranker(
    mode: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(cli, "SentenceTransformerEmbeddingProvider", FakeProvider)
    monkeypatch.setattr(cli, "ChromaVectorStore", FakeStore)
    monkeypatch.setattr(cli, "SemanticSearcher", FakeSearcher)
    monkeypatch.setattr(cli, "load_chunks", lambda path: [make_chunk()])
    monkeypatch.setattr(cli, "BM25Retriever", FakeBM25Retriever)

    def fail_reranker(*args: object, **kwargs: object) -> None:
        raise AssertionError("reranker should not be created")

    monkeypatch.setattr(cli, "SentenceTransformerCrossEncoderReranker", fail_reranker)

    assert cli.main(["search", "--query", "q", "--mode", mode]) == 0


def test_reranked_search_constructs_pipeline_and_labels_score(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    FakeCrossEncoderReranker.instances = []
    monkeypatch.setattr(cli, "SentenceTransformerEmbeddingProvider", FakeProvider)
    monkeypatch.setattr(cli, "ChromaVectorStore", FakeStore)
    monkeypatch.setattr(cli, "SemanticSearcher", FakeSearcher)
    monkeypatch.setattr(cli, "load_chunks", lambda path: [make_chunk()])
    monkeypatch.setattr(cli, "BM25Retriever", FakeBM25Retriever)
    monkeypatch.setattr(
        cli,
        "SentenceTransformerCrossEncoderReranker",
        FakeCrossEncoderReranker,
    )

    result = cli.main(
        [
            "search",
            "--query",
            "ZEPHYR",
            "--mode",
            "reranked",
            "--reranker-model",
            "fake-reranker",
            "--reranker-device",
            "cpu",
            "--reranker-batch-size",
            "3",
            "--rerank-candidate-k",
            "9",
        ]
    )

    output = capsys.readouterr().out
    assert result == 0
    assert len(FakeCrossEncoderReranker.instances) == 1
    instance = FakeCrossEncoderReranker.instances[0]
    assert (instance.model_name, instance.device, instance.batch_size) == (
        "fake-reranker",
        "cpu",
        3,
    )
    assert instance.calls[0][0] == "ZEPHYR"
    assert instance.calls[0][2] == 5
    assert "reranker_score=0.7500" in output
    assert "source: projects/example.md" in output


def test_incompatible_dense_index_has_clear_cli_error(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    class IncompatibleStore(FakeStore):
        def validate_compatibility(self, embedding_model: str) -> None:
            raise ValueError("existing index is incompatible; use --rebuild")

    monkeypatch.setattr(cli, "ChromaVectorStore", IncompatibleStore)

    assert cli.main(["search", "--query", "q"]) == 1
    assert "--rebuild" in capsys.readouterr().err


def test_all_mode_prints_summary_and_failed_queries(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    case = EvaluationCase("failed-case", "question", frozenset({"missing"}), frozenset())
    monkeypatch.setattr(cli, "load_evaluation_cases", lambda path: [case])
    monkeypatch.setattr(cli, "load_chunks", lambda path: [make_chunk()])
    monkeypatch.setattr(cli, "BM25Retriever", FakeBM25Retriever)
    monkeypatch.setattr(cli, "_build_dense_retriever", lambda args: FakeBM25Retriever([make_chunk()]))

    class FakeEvaluator:
        def evaluate(
            self,
            retriever: object,
            cases: list[EvaluationCase],
            *,
            retrieve_k: int,
            retriever_name: str,
        ) -> EvaluationReport:
            query_result = QueryEvaluationResult(
                case_id="failed-case",
                query="question",
                first_relevant_rank=None,
                returned_chunk_ids=("chunk_1",),
                returned_source_paths=("projects/example.md",),
                hit_at_1=False,
                hit_at_3=False,
                hit_at_5=False,
                reciprocal_rank=0.0,
            )
            return EvaluationReport(
                retriever_name=retriever_name,
                number_of_cases=1,
                retrieve_k=retrieve_k,
                hit_at_1=0.1,
                hit_at_3=0.2,
                hit_at_5=0.3,
                mean_reciprocal_rank=0.4,
                query_results=(query_result,),
                strict_chunk_case_count=1,
                strict_chunk_hit_at_1=0.5,
                strict_chunk_hit_at_3=0.6,
                strict_chunk_hit_at_5=0.7,
                strict_chunk_mean_reciprocal_rank=0.8,
            )

    monkeypatch.setattr(cli, "RetrievalEvaluator", FakeEvaluator)

    result = cli.main(["evaluate", "--mode", "all"])

    output = capsys.readouterr().out
    assert result == 0
    assert "Retriever  Hit@1  Hit@3  Hit@5  MRR" in output
    assert "dense" in output
    assert "bm25" in output
    assert "hybrid" in output
    assert "reranked" in output
    assert "Strict chunk relevance" in output
    assert "Failed queries (dense" in output
    assert "failed-case: question" in output


def test_evaluation_output_includes_v2_grouped_metrics_and_coverage(
    capsys: pytest.CaptureFixture[str],
) -> None:
    metric = GroupedEvaluationMetrics(
        group="factual_lookup",
        number_of_cases=2,
        hit_at_1=0.5,
        hit_at_3=1.0,
        hit_at_5=1.0,
        mean_reciprocal_rank=0.75,
        coverage_case_count=1,
        document_coverage_at_5=0.5,
    )
    report = EvaluationReport(
        retriever_name="fake",
        number_of_cases=2,
        retrieve_k=10,
        hit_at_1=0.5,
        hit_at_3=1.0,
        hit_at_5=1.0,
        mean_reciprocal_rank=0.75,
        query_results=(),
        coverage_case_count=1,
        document_coverage_at_5=0.5,
        category_metrics=(metric,),
        graph_requirement_metrics=(replace(metric, group="true"),),
        difficulty_metrics=(replace(metric, group="hard"),),
    )

    cli._print_evaluation_reports([report])

    output = capsys.readouterr().out
    assert "Retriever  Hit@1  Hit@3  Hit@5  MRR  Coverage@5" in output
    assert "Per-category metrics (fake)" in output
    assert "Graph-required split (fake)" in output
    assert "requires_graph=true" in output
    assert "Difficulty split (fake)" in output


def test_ask_command_registered_with_expected_defaults() -> None:
    args = cli._build_parser().parse_args(["ask", "--question", "What happened?"])

    assert args.command == "ask"
    assert args.embedding_model == "sentence-transformers/all-MiniLM-L6-v2"
    assert args.reranker_model == "cross-encoder/ms-marco-MiniLM-L-6-v2"
    assert args.ollama_model == "qwen3.5:4b"
    assert args.ollama_url == "http://localhost:11434"
    assert args.ollama_timeout == 120.0
    assert args.temperature == 0.1
    assert args.top_k == 5
    assert args.candidate_k == 20
    assert args.rerank_candidate_k == 20
    assert args.max_context_chars == 12000


def test_ask_explicit_model_and_generation_arguments_parse() -> None:
    args = cli._build_parser().parse_args(
        [
            "ask",
            "--question",
            "q",
            "--embedding-model",
            "embed",
            "--embedding-device",
            "cpu",
            "--embedding-batch-size",
            "3",
            "--reranker-model",
            "rerank",
            "--reranker-device",
            "cpu",
            "--reranker-batch-size",
            "4",
            "--ollama-model",
            "local",
            "--ollama-url",
            "http://localhost:9999",
            "--ollama-timeout",
            "5",
            "--temperature",
            "0",
            "--keep-alive",
            "10m",
            "--max-context-chars",
            "500",
            "--max-context-chunk-chars",
            "100",
            "--show-evidence",
        ]
    )

    assert args.embedding_model == "embed"
    assert args.embedding_device == "cpu"
    assert args.embedding_batch_size == 3
    assert args.reranker_model == "rerank"
    assert args.ollama_model == "local"
    assert args.ollama_url == "http://localhost:9999"
    assert args.temperature == 0
    assert args.keep_alive == "10m"
    assert args.max_context_chunk_chars == 100
    assert args.show_evidence is True


@pytest.mark.parametrize(
    "arguments",
    [
        ["--top-k", "0"],
        ["--max-context-chars", "0"],
        ["--max-context-chunk-chars", "0"],
        ["--ollama-timeout", "0"],
        ["--temperature", "-1"],
    ],
)
def test_ask_invalid_numeric_arguments_are_rejected(arguments: list[str]) -> None:
    with pytest.raises(SystemExit) as excinfo:
        cli.main(["ask", "--question", "q", *arguments])
    assert excinfo.value.code == 2


def _ask_result(*, unknown: tuple[str, ...] = ()) -> AnswerResult:
    source = EvidenceSource(
        "S1",
        "chunk_1",
        r"notes\evidence.md",
        "Evidence",
        ("Evidence", "Result"),
        4,
        6,
        "Raw evidence.",
        0.8,
    )
    context = EvidenceContext(
        (source,),
        "[S1]\nSource: notes/evidence.md\nContent:\nRaw evidence.",
        56,
        False,
    )
    citation = SourceCitation(
        "S1",
        source.source_path,
        source.heading_path,
        source.start_line,
        source.end_line,
        source.chunk_id,
    )
    return AnswerResult(
        "question",
        "Grounded response [S1].",
        (citation,),
        (citation,),
        unknown,
        "fake",
        False,
        context,
    )


def test_ask_prints_answer_sources_grounding_and_evidence(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    result = _ask_result(unknown=("S9",))
    monkeypatch.setattr(cli, "_build_ask_retriever", lambda args: object())

    class FakeAnswerGenerator:
        def __init__(self, *args: object) -> None:
            pass

        def answer(self, question: str, *, top_k: int) -> AnswerResult:
            assert question == "question"
            assert top_k == 3
            return result

    monkeypatch.setattr(cli, "AnswerGenerator", FakeAnswerGenerator)

    status = cli.main(
        ["ask", "--question", "question", "--top-k", "3", "--show-evidence"]
    )

    output = capsys.readouterr().out
    assert status == 0
    assert "Answer:" in output
    assert "Grounded response [S1]." in output
    assert "Sources:" in output
    assert "[S1] notes/evidence.md" in output
    assert "Evidence chunks supplied: 1" in output
    assert "Valid citations used: 1" in output
    assert "Grounding status: grounded" in output
    assert output.count("unknown citation labels were found: [S9]") == 1
    assert "no valid citation labels were produced" not in output
    assert "Evidence supplied to model:" in output
    assert "Raw evidence." in output


def test_substantive_uncited_answer_prints_warning_exactly_once(
    capsys: pytest.CaptureFixture[str],
) -> None:
    result = replace(
        _ask_result(),
        answer="The project is active.",
        citations=(),
    )

    cli._print_answer(result, show_evidence=False)

    output = capsys.readouterr().out
    assert result.grounding_status is GroundingStatus.UNCITED
    assert output.count("Warning: no valid citation labels were produced.") == 1
    assert "Evidence supplied:" in output
    assert "Evidence chunks supplied: 1" in output
    assert "Valid citations used: 0" in output
    assert "Evidence truncated: no" in output


def test_model_refusal_prints_insufficient_status_without_uncited_warning(
    capsys: pytest.CaptureFixture[str],
) -> None:
    result = replace(
        _ask_result(),
        answer=(
            "The available evidence does not provide information about the "
            "laboratory's annual electricity bill."
        ),
        citations=(),
    )

    cli._print_answer(result, show_evidence=False)

    output = capsys.readouterr().out
    assert result.grounding_status is GroundingStatus.INSUFFICIENT_EVIDENCE
    assert "Grounding status: insufficient evidence" in output
    assert "Warning: no valid citation labels were produced." not in output
    assert "Evidence supplied:" in output
    assert "Evidence chunks supplied: 1" in output
    assert "Valid citations used: 0" in output
    assert "Evidence truncated: no" in output


def test_deterministic_empty_evidence_refusal_has_status_without_warning(
    capsys: pytest.CaptureFixture[str],
) -> None:
    result = replace(
        _ask_result(),
        answer=INSUFFICIENT_EVIDENCE_ANSWER,
        citations=(),
        all_sources=(),
        evidence_context=EvidenceContext((), "", 0, False),
    )

    cli._print_answer(result, show_evidence=False)

    output = capsys.readouterr().out
    assert result.grounding_status is GroundingStatus.INSUFFICIENT_EVIDENCE
    assert "Grounding status: insufficient evidence" in output
    assert "Warning: no valid citation labels were produced." not in output
    assert "Evidence chunks supplied: 0" in output
    assert "Valid citations used: 0" in output


def test_ask_ollama_connection_error_is_concise(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(cli, "_build_ask_retriever", lambda args: object())

    class FailingGenerator:
        def __init__(self, *args: object) -> None:
            pass

        def answer(self, question: str, *, top_k: int) -> AnswerResult:
            raise LLMConnectionError(
                "Could not connect to Ollama at http://localhost:11434. "
                "Make sure Ollama is installed and running."
            )

    monkeypatch.setattr(cli, "AnswerGenerator", FailingGenerator)

    assert cli.main(["ask", "--question", "question"]) == 1
    error = capsys.readouterr().err
    assert "Could not connect to Ollama" in error
    assert "Traceback" not in error


def test_ask_missing_chunks_file_is_clear(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(FakeStore, "count_value", 1)
    result = cli.main(
        ["ask", "--question", "q", "--retrieval-mode", "reranked", "--chunks", str(tmp_path / "missing.json")]
    )

    assert result == 1
    assert "Chunk JSON file does not exist" in capsys.readouterr().err


def test_ask_empty_dense_index_is_clear(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(cli, "load_chunks", lambda path: [make_chunk()])
    monkeypatch.setattr(FakeStore, "count_value", 0)
    monkeypatch.setattr(cli, "ChromaVectorStore", FakeStore)

    result = cli.main(["ask", "--question", "q", "--retrieval-mode", "reranked"])

    assert result == 1
    assert "Run the index command first" in capsys.readouterr().err


def test_graph_commands_and_retrieval_modes_are_registered() -> None:
    parser = cli._build_parser()

    build = parser.parse_args(["graph-build"])
    inspect = parser.parse_args(["graph-inspect", "--source", "note.md"])
    graph_search = parser.parse_args(
        ["search", "--query", "q", "--mode", "graph-reranked"]
    )
    graph_evaluate = parser.parse_args(["evaluate", "--mode", "graph"])
    graph_ask = parser.parse_args(
        ["ask", "--question", "q", "--retrieval-mode", "graph-reranked"]
    )

    assert build.output == Path(".pinakes/graph.json")
    assert inspect.depth == 1
    assert inspect.direction == "both"
    assert graph_search.graph_seed_k == 10
    assert graph_search.max_graph_nodes == 20
    assert graph_search.max_chunks_per_graph_node == 2
    assert graph_search.graph_weight == 0.5
    assert graph_search.graph_distance_decay == 0.5
    assert graph_search.graph_navigation_penalty == 0.25
    assert graph_evaluate.mode == "graph"
    assert graph_ask.retrieval_mode == "graph-reranked"


def test_graph_build_prints_summary_and_writes_graph(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    source = replace(
        make_chunk(),
        source_path="source.md",
        title="Source",
        wikilinks=[WikiLink("target")],
    )
    target = replace(
        make_chunk(),
        chunk_id="chunk_2",
        doc_id="doc_2",
        source_path="target.md",
        title="Target",
    )
    output = tmp_path / "nested" / "graph.json"
    monkeypatch.setattr(cli, "load_chunks", lambda path: [source, target])
    monkeypatch.setattr(
        cli,
        "load_document_inventory",
        lambda path: (
            GraphDocument("source.md", "Source"),
            GraphDocument("target.md", "Target"),
        ),
    )

    status = cli.main(["graph-build", "--output", str(output)])

    text = capsys.readouterr().out
    assert status == 0
    assert output.exists()
    assert "Schema version: 1" in text
    assert "Resolved document nodes: 2" in text
    assert "Edges: 1" in text


def test_graph_inspect_prints_outgoing_backlinks_and_unresolved(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    source = replace(
        make_chunk(),
        source_path="source.md",
        title="Source",
        wikilinks=[WikiLink("target"), WikiLink("missing")],
    )
    target = replace(
        make_chunk(),
        chunk_id="chunk_2",
        doc_id="doc_2",
        source_path="target.md",
        title="Target",
    )
    path = tmp_path / "graph.json"
    save_graph(KnowledgeGraphBuilder().build([source, target]), path)

    status = cli.main(
        [
            "graph-inspect",
            "--graph",
            str(path),
            "--source",
            "target.md",
            "--depth",
            "1",
            "--direction",
            "both",
        ]
    )

    text = capsys.readouterr().out
    assert status == 0
    assert "Selected node: target.md" in text
    assert "Backlinks: 1" in text
    assert "source.md" in text

    cli.main(
        ["graph-inspect", "--graph", str(path), "--source", "source.md"]
    )
    assert "missing: not_found" in capsys.readouterr().out


def test_graph_search_missing_or_malformed_graph_is_clear(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(cli, "load_chunks", lambda path: [make_chunk()])
    monkeypatch.setattr(
        cli,
        "_build_dense_retriever",
        lambda args: FakeBM25Retriever([make_chunk()]),
    )
    malformed = tmp_path / "bad.json"
    malformed.write_text("{bad", encoding="utf-8")

    missing_status = cli.main(
        [
            "search",
            "--query",
            "q",
            "--mode",
            "graph",
            "--graph",
            str(tmp_path / "missing.json"),
        ]
    )
    missing_error = capsys.readouterr().err
    malformed_status = cli.main(
        [
            "search",
            "--query",
            "q",
            "--mode",
            "graph",
            "--graph",
            str(malformed),
        ]
    )
    malformed_error = capsys.readouterr().err

    assert missing_status == 1
    assert "Graph JSON file does not exist" in missing_error
    assert malformed_status == 1
    assert "Could not parse graph JSON" in malformed_error


@pytest.mark.parametrize("mode", ["dense", "bm25", "hybrid", "reranked"])
def test_non_graph_search_modes_do_not_load_graph(
    mode: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(cli, "SentenceTransformerEmbeddingProvider", FakeProvider)
    monkeypatch.setattr(cli, "ChromaVectorStore", FakeStore)
    monkeypatch.setattr(cli, "SemanticSearcher", FakeSearcher)
    monkeypatch.setattr(cli, "load_chunks", lambda path: [make_chunk()])
    monkeypatch.setattr(cli, "BM25Retriever", FakeBM25Retriever)
    monkeypatch.setattr(
        cli,
        "SentenceTransformerCrossEncoderReranker",
        FakeCrossEncoderReranker,
    )

    def fail_load_graph(path: Path) -> object:
        raise AssertionError("non-graph mode must not load graph")

    monkeypatch.setattr(cli, "load_graph", fail_load_graph)

    assert cli.main(["search", "--query", "q", "--mode", mode]) == 0


def test_graph_reranked_ask_is_the_canonical_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(cli, "load_chunks", lambda path: [make_chunk()])
    monkeypatch.setattr(
        cli,
        "_build_dense_retriever_from_settings",
        lambda **kwargs: FakeBM25Retriever([make_chunk()]),
    )
    monkeypatch.setattr(cli, "BM25Retriever", FakeBM25Retriever)
    monkeypatch.setattr(
        cli,
        "SentenceTransformerCrossEncoderReranker",
        FakeCrossEncoderReranker,
    )
    monkeypatch.setattr(
        cli,
        "load_graph",
        lambda path: KnowledgeGraphBuilder().build([make_chunk()]),
    )

    args = cli._build_parser().parse_args(["ask", "--question", "q"])
    built = cli._build_ask_retriever(args)

    assert args.retrieval_mode == "graph-reranked"
    assert isinstance(built, cli.RoleScopeAwareRetriever)
    reranked = built._base_retriever
    assert isinstance(reranked, cli.RerankedRetriever)
    prefiltered = reranked._candidate_retriever
    assert isinstance(prefiltered, cli.RoleScopeAwareRetriever)
    assert isinstance(prefiltered._base_retriever, cli.GraphAugmentedRetriever)


def test_llm_benchmark_default_matrix_and_paths() -> None:
    args = cli._build_parser().parse_args(
        ["benchmark-llms", "--use-frozen-evidence"]
    )

    assert tuple(args.models) == (
        "llama3.2:3b",
        "qwen3.5:4b",
        "gemma3:4b",
        "deepseek-r1:8b",
        "qwen3.5:9b",
        "mistral-nemo:12b",
    )
    assert args.use_frozen_evidence == Path(
        "evaluation/frozen_generation_evidence_v1.json"
    )
    assert args.cases == Path("evaluation/answer_cases_v1.json")
    assert args.output_dir == Path("evaluation/generation_benchmark")
    assert args.context_budget == 12000


def test_llm_benchmark_custom_models_and_resume_parse() -> None:
    args = cli._build_parser().parse_args(
        [
            "benchmark-llms",
            "--use-frozen-evidence",
            "custom-frozen.json",
            "--models",
            "custom:a",
            "custom:b",
            "--resume",
            "--output-dir",
            "custom-output",
        ]
    )

    assert args.use_frozen_evidence == Path("custom-frozen.json")
    assert args.models == ["custom:a", "custom:b"]
    assert args.resume is True
    assert args.output_dir == Path("custom-output")


def test_llm_benchmark_rejects_conflicting_or_missing_modes() -> None:
    parser = cli._build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["benchmark-llms"])
    with pytest.raises(SystemExit):
        parser.parse_args(
            [
                "benchmark-llms",
                "--freeze-evidence",
                "--use-frozen-evidence",
            ]
        )


def test_llm_generation_only_mode_never_builds_retrieval(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    seen: dict[str, object] = {}

    class FakeGenerationRunner:
        def __init__(self, config: object) -> None:
            seen["config"] = config

        def run(self) -> dict[str, object]:
            return {
                "status": "completed",
                "models": {"custom:model": {"status": "completed"}},
            }

    monkeypatch.setattr(cli, "GenerationBenchmarkRunner", FakeGenerationRunner)
    monkeypatch.setattr(
        cli,
        "_build_ask_retriever",
        lambda args: pytest.fail("generation stage must not build retrieval"),
    )
    monkeypatch.setattr(
        cli,
        "load_chunks",
        lambda path: pytest.fail("generation stage must not load chunks"),
    )

    status = cli.main(
        [
            "benchmark-llms",
            "--use-frozen-evidence",
            "frozen.json",
            "--models",
            "custom:model",
        ]
    )

    assert status == 0
    config = seen["config"]
    assert config.frozen_evidence_path == Path("frozen.json")  # type: ignore[union-attr]
    assert config.models == ("custom:model",)  # type: ignore[union-attr]
    assert "Benchmark status: completed" in capsys.readouterr().out


def test_llm_freeze_mode_runs_retrieval_and_saves_artifact(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    seen: dict[str, object] = {}
    fake_case = object()
    fake_chunk = make_chunk()

    class FakeArtifact:
        cases = (fake_case,)
        artifact_fingerprint = "fingerprint"

    class FakeFreezer:
        def __init__(self, retriever: object, context_builder: object, **kwargs: object) -> None:
            seen["retriever"] = retriever
            seen["freezer_kwargs"] = kwargs

        def freeze(self, cases: object, *, metadata: object) -> FakeArtifact:
            seen["cases"] = cases
            seen["metadata"] = metadata
            return FakeArtifact()

    monkeypatch.setattr(cli, "load_answer_cases", lambda path: (fake_case,))
    monkeypatch.setattr(cli, "load_chunks", lambda path: [fake_chunk])
    monkeypatch.setattr(cli, "validate_answer_case_evidence", lambda *args: None)
    monkeypatch.setattr(cli, "_build_ask_retriever", lambda args: "retriever")
    monkeypatch.setattr(cli, "EvidenceFreezer", FakeFreezer)
    monkeypatch.setattr(cli, "chunk_file_configuration", lambda path: {"max_chunk_chars": 2000, "overlap_chars": 250})
    monkeypatch.setattr(cli, "file_sha256", lambda path: "sha")
    monkeypatch.setattr(cli, "load_document_inventory", lambda path: (object(),))
    monkeypatch.setattr(cli, "answer_cases_fingerprint", lambda cases: "cases-fp")
    monkeypatch.setattr(
        cli,
        "save_frozen_evidence",
        lambda artifact, path: seen.update({"saved": (artifact, path)}),
    )

    status = cli.main(
        [
            "benchmark-llms",
            "--freeze-evidence",
            "--cases",
            "cases.json",
            "--chunks",
            "chunks.json",
            "--graph",
            "graph.json",
            "--frozen-evidence",
            "frozen.json",
        ]
    )

    assert status == 0
    assert seen["retriever"] == "retriever"
    assert seen["saved"][1] == Path("frozen.json")  # type: ignore[index]
    assert "Frozen cases: 1" in capsys.readouterr().out


def test_llm_freeze_rejects_resume(capsys: pytest.CaptureFixture[str]) -> None:
    status = cli.main(
        ["benchmark-llms", "--freeze-evidence", "--resume"]
    )

    assert status == 1
    assert "--resume applies only" in capsys.readouterr().err


def test_llm_missing_model_summary_is_actionable(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    class MissingRunner:
        def __init__(self, config: object) -> None:
            pass

        def run(self) -> dict[str, object]:
            return {
                "status": "completed_with_missing_or_failures",
                "models": {
                    "missing:model": {
                        "status": "missing",
                        "message": (
                            "Model missing:model is not installed locally.\n\n"
                            "Install it manually with:\n\nollama pull missing:model"
                        ),
                    }
                },
            }

    monkeypatch.setattr(cli, "GenerationBenchmarkRunner", MissingRunner)

    status = cli.main(
        [
            "benchmark-llms",
            "--use-frozen-evidence",
            "frozen.json",
            "--models",
            "missing:model",
        ]
    )

    assert status == 1
    assert "ollama pull missing:model" in capsys.readouterr().out


def test_llm_benchmark_missing_ollama_is_clear(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    class UnreachableRunner:
        def __init__(self, config: object) -> None:
            pass

        def run(self) -> dict[str, object]:
            raise LLMConnectionError(
                "Could not connect to Ollama at http://localhost:11434. "
                "Make sure Ollama is installed and running."
            )

    monkeypatch.setattr(cli, "GenerationBenchmarkRunner", UnreachableRunner)

    status = cli.main(
        ["benchmark-llms", "--use-frozen-evidence", "frozen.json"]
    )

    assert status == 1
    error = capsys.readouterr().err
    assert "Could not connect to Ollama" in error
    assert "Traceback" not in error
