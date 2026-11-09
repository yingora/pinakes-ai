"""Command-line interface for ingestion, retrieval, and evaluation."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

from pinakes.answering import (
    AnswerGenerator,
    AnswerResult,
    GroundingStatus,
    render_sources,
)
from pinakes.bm25 import BM25Retriever
from pinakes.chunker import DEFAULT_MAX_CHUNK_CHARS, DEFAULT_OVERLAP_CHARS, chunk_document
from pinakes.context import ContextBuilder
from pinakes.discovery import discover_markdown_files, read_vault_file
from pinakes.embeddings import DEFAULT_EMBEDDING_MODEL, SentenceTransformerEmbeddingProvider
from pinakes.embedding_benchmark import (
    EMBEDDING_BENCHMARK_MODELS,
    EmbeddingBenchmarkConfig,
    EmbeddingBenchmarkRunner,
    benchmark_succeeded,
    chunk_file_configuration,
    file_sha256,
    render_comparison_tables,
)
from pinakes.evaluation import (
    EvaluationReport,
    GroupedEvaluationMetrics,
    RetrievalEvaluator,
    load_evaluation_cases,
    validate_benchmark_documents,
)
from pinakes.graph import (
    GraphIndex,
    GraphLoadError,
    KnowledgeGraphBuilder,
    load_document_inventory,
    load_graph,
    save_graph,
)
from pinakes.graph_models import GRAPH_SCHEMA_VERSION
from pinakes.graph_retrieval import (
    DEFAULT_GRAPH_DISTANCE_DECAY,
    DEFAULT_NAVIGATION_PENALTY,
    GraphAugmentedRetriever,
)
from pinakes.generation_benchmark import (
    DEFAULT_GENERATION_MODELS,
    EvidenceFreezer,
    GenerationBenchmarkConfig,
    GenerationBenchmarkRunner,
    GenerationSettings,
    answer_cases_fingerprint,
    load_answer_cases,
    save_frozen_evidence,
    validate_answer_case_evidence,
)
from pinakes.indexing import ChunkLoadError, Indexer, SemanticSearcher, load_chunks
from pinakes.incremental import IncrementalIndexer, UpdateReport
from pinakes.llm import (
    DEFAULT_OLLAMA_MODEL,
    DEFAULT_OLLAMA_URL,
    LLMError,
    OllamaChatModel,
)
from pinakes.markdown_parser import parse_document
from pinakes.models import Chunk, ParsedDocument, to_jsonable
from pinakes.prompting import GroundedPromptBuilder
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
from pinakes.vector_store import DEFAULT_COLLECTION_NAME, ChromaVectorStore, SearchResult


def main(argv: list[str] | None = None) -> int:
    """Run the Pinakes CLI."""

    _configure_console_streams()
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.command == "scan":
        return _scan(args)
    if args.command == "update":
        return _update(args)
    if args.command == "inspect":
        return _inspect(args)
    if args.command == "index":
        return _index(args)
    if args.command == "search":
        return _search(args)
    if args.command == "evaluate":
        return _evaluate(args)
    if args.command == "ask":
        return _ask(args)
    if args.command == "graph-build":
        return _graph_build(args)
    if args.command == "graph-inspect":
        return _graph_inspect(args)
    if args.command == "benchmark-embeddings":
        return _benchmark_embeddings(args)
    if args.command == "benchmark-llms":
        return _benchmark_llms(args)
    parser.error("Unknown command")
    return 2


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="pinakes", description="Scan and chunk a Markdown research vault.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    scan = subparsers.add_parser("scan", help="Scan a vault and write chunks as JSON.")
    _add_common_args(scan)
    scan.add_argument("--output", required=True, type=Path, help="Path to the output JSON file.")
    scan.add_argument("--max-chunk-chars", type=int, default=DEFAULT_MAX_CHUNK_CHARS)
    scan.add_argument("--overlap-chars", type=int, default=DEFAULT_OVERLAP_CHARS)

    update = subparsers.add_parser(
        "update",
        help="Incrementally synchronize the Vault, vector index, chunks, and graph.",
    )
    _add_common_args(update)
    update.add_argument("--chunks", type=Path, default=Path("output/chunks.json"))
    update.add_argument("--persist-dir", type=Path, default=Path(".pinakes/index"))
    update.add_argument("--graph", type=Path, default=Path(".pinakes/graph.json"))
    update.add_argument(
        "--state",
        type=Path,
        default=Path(".pinakes/index-state.json"),
    )
    update.add_argument(
        "--journal",
        type=Path,
        default=Path(".pinakes/update-journal.json"),
    )
    update.add_argument("--collection", default=DEFAULT_COLLECTION_NAME)
    update.add_argument("--model", default=DEFAULT_EMBEDDING_MODEL)
    update.add_argument("--device", default=None)
    update.add_argument("--batch-size", type=_positive_int, default=32)
    update.add_argument(
        "--max-chunk-chars",
        type=_positive_int,
        default=DEFAULT_MAX_CHUNK_CHARS,
    )
    update.add_argument(
        "--overlap-chars",
        type=_non_negative_int,
        default=DEFAULT_OVERLAP_CHARS,
    )
    update.add_argument(
        "--rebuild",
        action="store_true",
        help="Cleanly rebuild only the selected collection and all snapshots.",
    )

    inspect = subparsers.add_parser("inspect", help="Print a per-document vault summary.")
    _add_common_args(inspect)

    index = subparsers.add_parser("index", help="Embed chunks and write a persistent vector index.")
    index.add_argument("--input", required=True, type=Path, help="Path to Sprint 1 chunks JSON.")
    index.add_argument("--persist-dir", type=Path, default=Path(".pinakes/index"))
    index.add_argument("--collection", default=DEFAULT_COLLECTION_NAME)
    index.add_argument("--model", default=DEFAULT_EMBEDDING_MODEL)
    index.add_argument("--device", default=None)
    index.add_argument("--batch-size", type=_positive_int, default=32)
    index.add_argument(
        "--rebuild",
        action="store_true",
        help="Delete and recreate only the selected Chroma collection.",
    )

    search = subparsers.add_parser(
        "search",
        help="Search with dense, BM25, hybrid, reranked, or graph retrieval.",
    )
    search.add_argument("--query", required=True)
    search.add_argument(
        "--mode",
        choices=("dense", "bm25", "hybrid", "reranked", "graph", "graph-reranked"),
        default="dense",
    )
    search.add_argument("--chunks", type=Path, default=Path("output/chunks.json"))
    search.add_argument("--persist-dir", type=Path, default=Path(".pinakes/index"))
    search.add_argument("--collection", default=DEFAULT_COLLECTION_NAME)
    search.add_argument("--model", default=DEFAULT_EMBEDDING_MODEL)
    search.add_argument("--device", default=None)
    search.add_argument("--batch-size", type=_positive_int, default=32)
    search.add_argument("--top-k", type=_positive_int, default=5)
    _add_hybrid_args(search)
    _add_reranker_args(search)
    _add_graph_args(search)

    evaluate = subparsers.add_parser(
        "evaluate",
        help="Compare retrieval methods on a labelled JSON benchmark.",
    )
    evaluate.add_argument("--chunks", type=Path, default=Path("output/chunks.json"))
    evaluate.add_argument(
        "--evaluation",
        type=Path,
        default=Path("evaluation/retrieval_cases.json"),
    )
    evaluate.add_argument("--persist-dir", type=Path, default=Path(".pinakes/index"))
    evaluate.add_argument("--collection", default=DEFAULT_COLLECTION_NAME)
    evaluate.add_argument("--model", default=DEFAULT_EMBEDDING_MODEL)
    evaluate.add_argument("--device", default=None)
    evaluate.add_argument("--batch-size", type=_positive_int, default=32)
    evaluate.add_argument(
        "--mode",
        choices=(
            "dense",
            "bm25",
            "hybrid",
            "reranked",
            "graph",
            "graph-reranked",
            "all",
        ),
        default="all",
    )
    evaluate.add_argument("--retrieve-k", type=_positive_int, default=10)
    _add_hybrid_args(evaluate)
    _add_reranker_args(evaluate)
    _add_graph_args(evaluate)

    ask = subparsers.add_parser(
        "ask",
        help="Answer a question from reranked evidence using local Ollama.",
    )
    ask.add_argument("--question", required=True)
    ask.add_argument("--chunks", type=Path, default=Path("output/chunks.json"))
    ask.add_argument("--persist-dir", type=Path, default=Path(".pinakes/index"))
    ask.add_argument("--collection", default=DEFAULT_COLLECTION_NAME)
    ask.add_argument("--embedding-model", default=DEFAULT_EMBEDDING_MODEL)
    ask.add_argument("--embedding-device", default=None)
    ask.add_argument("--embedding-batch-size", type=_positive_int, default=32)
    ask.add_argument("--top-k", type=_positive_int, default=5)
    _add_hybrid_args(ask)
    _add_reranker_args(ask)
    _add_graph_args(ask)
    ask.add_argument(
        "--retrieval-mode",
        choices=("reranked", "graph-reranked"),
        default="graph-reranked",
        help="Use the canonical graph-augmented reranked path by default.",
    )
    ask.add_argument("--ollama-model", default=DEFAULT_OLLAMA_MODEL)
    ask.add_argument("--ollama-url", default=DEFAULT_OLLAMA_URL)
    ask.add_argument("--ollama-timeout", type=_positive_float, default=120.0)
    ask.add_argument("--temperature", type=_non_negative_float, default=0.1)
    ask.add_argument("--keep-alive", default=None)
    ask.add_argument("--max-context-chars", type=_positive_int, default=12000)
    ask.add_argument("--max-context-chunk-chars", type=_positive_int, default=None)
    ask.add_argument(
        "--show-evidence",
        action="store_true",
        help="Print the exact evidence supplied to Ollama.",
    )

    graph_build = subparsers.add_parser(
        "graph-build",
        help="Build a deterministic document graph from chunks JSON.",
    )
    graph_build.add_argument(
        "--chunks",
        type=Path,
        default=Path("output/chunks.json"),
    )
    graph_build.add_argument(
        "--output",
        type=Path,
        default=Path(".pinakes/graph.json"),
    )

    graph_inspect = subparsers.add_parser(
        "graph-inspect",
        help="Inspect links, backlinks, and traversal for one graph document.",
    )
    graph_inspect.add_argument(
        "--graph",
        type=Path,
        default=Path(".pinakes/graph.json"),
    )
    graph_inspect.add_argument("--source", required=True)
    graph_inspect.add_argument("--depth", type=_non_negative_int, default=1)
    graph_inspect.add_argument(
        "--direction",
        choices=("outgoing", "incoming", "both"),
        default="both",
    )
    graph_inspect.add_argument("--max-nodes", type=_positive_int, default=50)

    embedding_benchmark = subparsers.add_parser(
        "benchmark-embeddings",
        help="Compare the frozen set of dense embedding models on Benchmark v2.",
    )
    embedding_benchmark.add_argument(
        "--chunks",
        type=Path,
        default=Path(".pinakes/embedding-benchmark/chunks.json"),
    )
    embedding_benchmark.add_argument(
        "--benchmark",
        type=Path,
        default=Path("evaluation/retrieval_cases_v2.json"),
    )
    embedding_benchmark.add_argument(
        "--graph",
        type=Path,
        default=Path(".pinakes/embedding-benchmark/graph.json"),
    )
    embedding_benchmark.add_argument(
        "--index-root",
        type=Path,
        default=Path(".pinakes/embedding-benchmark"),
    )
    embedding_benchmark.add_argument(
        "--output",
        type=Path,
        default=Path(".pinakes/embedding-benchmark/results.json"),
    )
    embedding_benchmark.add_argument(
        "--models",
        nargs="+",
        choices=EMBEDDING_BENCHMARK_MODELS,
        default=list(EMBEDDING_BENCHMARK_MODELS),
    )
    embedding_benchmark.add_argument("--device", default=None)
    embedding_benchmark.add_argument("--reranker-device", default=None)
    embedding_benchmark.add_argument(
        "--batch-size",
        dest="model_batch_sizes",
        action="append",
        type=_model_batch_size,
        default=[],
        metavar="MODEL=SIZE",
        help="Override one selected model's conservative default batch size.",
    )
    embedding_benchmark.add_argument(
        "--resume",
        action="store_true",
        help="Reuse completed model results and retry incomplete models.",
    )
    embedding_benchmark.add_argument(
        "--vault-root",
        type=Path,
        default=None,
        help="Optional read-only Vault path used only to record its Git commit.",
    )

    llm_benchmark = subparsers.add_parser(
        "benchmark-llms",
        help="Freeze retrieval evidence or benchmark local Ollama generation.",
    )
    benchmark_mode = llm_benchmark.add_mutually_exclusive_group(required=True)
    benchmark_mode.add_argument(
        "--freeze-evidence",
        action="store_true",
        help="Run canonical retrieval once and write a frozen evidence artifact.",
    )
    benchmark_mode.add_argument(
        "--use-frozen-evidence",
        type=Path,
        nargs="?",
        const=Path("evaluation/frozen_generation_evidence_v1.json"),
        help="Run generation only, optionally selecting the frozen artifact path.",
    )
    llm_benchmark.add_argument(
        "--frozen-evidence",
        type=Path,
        default=Path("evaluation/frozen_generation_evidence_v1.json"),
        help="Output path used by --freeze-evidence.",
    )
    llm_benchmark.add_argument(
        "--cases",
        type=Path,
        default=Path("evaluation/answer_cases_v1.json"),
    )
    llm_benchmark.add_argument("--chunks", type=Path, default=Path("output/chunks.json"))
    llm_benchmark.add_argument("--persist-dir", type=Path, default=Path(".pinakes/index"))
    llm_benchmark.add_argument("--collection", default=DEFAULT_COLLECTION_NAME)
    llm_benchmark.add_argument("--embedding-model", default=DEFAULT_EMBEDDING_MODEL)
    llm_benchmark.add_argument("--embedding-device", default=None)
    llm_benchmark.add_argument("--embedding-batch-size", type=_positive_int, default=32)
    llm_benchmark.add_argument("--top-k", type=_positive_int, default=5)
    llm_benchmark.add_argument(
        "--context-budget",
        type=_positive_int,
        default=12000,
        help="Fixed maximum evidence characters supplied identically to every model.",
    )
    _add_hybrid_args(llm_benchmark)
    _add_reranker_args(llm_benchmark)
    _add_graph_args(llm_benchmark)
    llm_benchmark.add_argument(
        "--models",
        nargs="+",
        default=list(DEFAULT_GENERATION_MODELS),
    )
    llm_benchmark.add_argument(
        "--output-dir",
        type=Path,
        default=Path("evaluation/generation_benchmark"),
    )
    llm_benchmark.add_argument("--resume", action="store_true")
    llm_benchmark.add_argument("--temperature", type=_non_negative_float, default=0.0)
    llm_benchmark.add_argument("--top-p", type=_unit_interval_float, default=0.9)
    llm_benchmark.add_argument("--seed", type=int, default=42)
    llm_benchmark.add_argument("--num-predict", type=_positive_int, default=512)
    llm_benchmark.add_argument("--keep-alive", default=None)
    llm_benchmark.add_argument(
        "--thinking",
        choices=("disabled", "enabled", "omit"),
        default="disabled",
        help="Request one shared Ollama thinking setting for all selected models.",
    )
    llm_benchmark.add_argument("--ollama-url", default=DEFAULT_OLLAMA_URL)
    llm_benchmark.add_argument("--ollama-timeout", type=_positive_float, default=300.0)
    return parser


def _add_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--vault", required=True, type=Path, help="Path to the Markdown vault.")
    parser.add_argument(
        "--include-extensionless",
        action="store_true",
        help="Include extensionless Markdown-like files.",
    )


def _add_hybrid_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--candidate-k", type=_positive_int, default=20)
    parser.add_argument("--rrf-k", type=_positive_int, default=60)
    parser.add_argument("--dense-weight", type=float, default=1.0)
    parser.add_argument("--bm25-weight", type=float, default=1.0)


def _add_reranker_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--reranker-model", default=DEFAULT_RERANKER_MODEL)
    parser.add_argument("--reranker-device", default=None)
    parser.add_argument("--reranker-batch-size", type=_positive_int, default=16)
    parser.add_argument("--rerank-candidate-k", type=_positive_int, default=20)


def _add_graph_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--graph", type=Path, default=Path(".pinakes/graph.json"))
    parser.add_argument("--graph-depth", type=_non_negative_int, default=1)
    parser.add_argument(
        "--graph-direction",
        choices=("outgoing", "incoming", "both"),
        default="both",
    )
    parser.add_argument("--graph-seed-k", type=_positive_int, default=10)
    parser.add_argument("--max-graph-nodes", type=_positive_int, default=20)
    parser.add_argument(
        "--max-chunks-per-graph-node",
        type=_positive_int,
        default=2,
    )
    parser.add_argument("--graph-weight", type=_non_negative_float, default=0.5)
    parser.add_argument(
        "--graph-distance-decay",
        type=_unit_interval_float,
        default=DEFAULT_GRAPH_DISTANCE_DECAY,
        help="Multiply inherited graph evidence for each hop after the first.",
    )
    parser.add_argument(
        "--graph-navigation-penalty",
        type=_unit_interval_float,
        default=DEFAULT_NAVIGATION_PENALTY,
        help="Penalize neighbors introduced directly by a navigation seed.",
    )


def _scan(args: argparse.Namespace) -> int:
    documents, chunks, discovered_count = _load_vault(
        args.vault,
        include_extensionless=args.include_extensionless,
        max_chunk_chars=args.max_chunk_chars,
        overlap_chars=args.overlap_chars,
    )
    output_path = args.output.expanduser()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "chunking": {
            "max_chunk_chars": args.max_chunk_chars,
            "overlap_chars": args.overlap_chars,
        },
        "documents": [_document_metadata(document) for document in documents],
        "chunks": [to_jsonable(chunk) for chunk in chunks],
    }
    output_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    _print_summary(documents, chunks, discovered_count, output_path)
    return 0


def _update(args: argparse.Namespace) -> int:
    try:
        provider = SentenceTransformerEmbeddingProvider(
            args.model,
            device=args.device,
            batch_size=args.batch_size,
        )
        store = ChromaVectorStore(
            args.persist_dir,
            collection_name=args.collection,
        )
        report = IncrementalIndexer(
            provider,
            store,
            collection_name=args.collection,
            max_chunk_chars=args.max_chunk_chars,
            overlap_chars=args.overlap_chars,
            include_extensionless=args.include_extensionless,
        ).update(
            args.vault,
            chunks_path=args.chunks,
            graph_path=args.graph,
            state_path=args.state,
            journal_path=args.journal,
            rebuild=args.rebuild,
        )
    except (
        FileNotFoundError,
        ValueError,
        ImportError,
        OSError,
        RuntimeError,
    ) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    _print_update_report(report, args)
    return 0


def _inspect(args: argparse.Namespace) -> int:
    documents, chunks, discovered_count = _load_vault(
        args.vault,
        include_extensionless=args.include_extensionless,
        max_chunk_chars=DEFAULT_MAX_CHUNK_CHARS,
        overlap_chars=DEFAULT_OVERLAP_CHARS,
    )
    print(f"Discovered files: {discovered_count}")
    for document in documents:
        doc_chunks = [chunk for chunk in chunks if chunk.doc_id == document.doc_id]
        print(
            f"- {document.source_path}: title={document.title!r}, type={document.doc_type}, "
            f"empty={document.is_empty}, chunks={len(doc_chunks)}, wikilinks={len(document.wikilinks)}"
        )
    return 0


def _index(args: argparse.Namespace) -> int:
    try:
        chunks = load_chunks(args.input)
        provider = SentenceTransformerEmbeddingProvider(
            args.model,
            device=args.device,
            batch_size=args.batch_size,
        )
        store = ChromaVectorStore(args.persist_dir, collection_name=args.collection)
        report = Indexer(provider, store).index(chunks, rebuild=args.rebuild)
    except (FileNotFoundError, ChunkLoadError, ValueError, ImportError, OSError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(f"Indexed {report.indexed_chunks} chunks")
    print(f"Collection size: {report.collection_size}")
    print(f"Embedding model: {report.embedding_model}")
    print(f"Search-text version: {report.search_text_version}")
    print(f"Index schema version: {report.index_schema_version}")
    print(f"Persisted at: {args.persist_dir.expanduser().resolve()}")
    print(f"Collection rebuilt: {'yes' if report.rebuilt else 'no'}")
    return 0


def _search(args: argparse.Namespace) -> int:
    try:
        if not args.query.strip():
            raise ValueError("query cannot be empty")
        retriever = _build_search_retriever(args)
        results = retriever.search(args.query, top_k=args.top_k)
    except (FileNotFoundError, ChunkLoadError, ValueError, ImportError, OSError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if not results:
        print("No search results found.")
        return 0

    for rank, result in enumerate(results, start=1):
        score_label = (
            "reranker_score"
            if args.mode in {"reranked", "graph-reranked"}
            else "graph_score"
            if args.mode == "graph"
            else "score"
        )
        _print_search_result(rank, result, score_label=score_label)
    return 0


def _evaluate(args: argparse.Namespace) -> int:
    try:
        cases = load_evaluation_cases(args.evaluation)
        graph_index = (
            GraphIndex(load_graph(args.graph))
            if args.mode in {"graph", "graph-reranked"}
            else None
        )
        dense_retriever: Retriever | None = None
        bm25_retriever: Retriever | None = None
        chunks: list[Chunk] | None = None

        chunk_modes = {
            "bm25",
            "hybrid",
            "reranked",
            "graph",
            "graph-reranked",
            "all",
        }
        if args.mode in chunk_modes or any(
            case.benchmark_version == "2" for case in cases
        ):
            chunks = load_chunks(args.chunks)
        if any(case.benchmark_version == "2" for case in cases):
            assert chunks is not None
            validate_benchmark_documents(
                cases,
                {chunk.source_path: chunk.is_template for chunk in chunks},
            )
        if args.mode in chunk_modes:
            assert chunks is not None
            bm25_retriever = BM25Retriever(chunks)
        if args.mode in {
            "dense",
            "hybrid",
            "reranked",
            "graph",
            "graph-reranked",
            "all",
        }:
            dense_retriever = _build_dense_retriever(args)

        retrievers: list[tuple[str, Retriever]] = []
        if args.mode in {"dense", "all"}:
            assert dense_retriever is not None
            retrievers.append(("dense", dense_retriever))
        if args.mode in {"bm25", "all"}:
            assert bm25_retriever is not None
            retrievers.append(("bm25", bm25_retriever))
        hybrid_retriever: Retriever | None = None
        if args.mode in {
            "hybrid",
            "reranked",
            "graph",
            "graph-reranked",
            "all",
        }:
            assert dense_retriever is not None
            assert bm25_retriever is not None
            hybrid_retriever = HybridRetriever(
                dense_retriever,
                bm25_retriever,
                candidate_k=args.candidate_k,
                rrf_k=args.rrf_k,
                dense_weight=args.dense_weight,
                bm25_weight=args.bm25_weight,
            )
        if args.mode in {"hybrid", "all"}:
            assert hybrid_retriever is not None
            retrievers.append(("hybrid", hybrid_retriever))
        if args.mode in {"reranked", "all"}:
            assert hybrid_retriever is not None
            retrievers.append(
                (
                    "reranked",
                    _build_role_scope_retriever(
                        hybrid_retriever,
                        _build_reranker(args),
                        candidate_k=args.rerank_candidate_k,
                        chunks=chunks,
                    ),
                )
            )
        if args.mode in {"graph", "graph-reranked"}:
            assert hybrid_retriever is not None
            assert chunks is not None
            graph_retriever = _build_graph_retriever(
                hybrid_retriever,
                chunks,
                args,
                graph_index=graph_index,
            )
            if args.mode == "graph":
                retrievers.append(("graph", graph_retriever))
            else:
                retrievers.append(
                    (
                        "graph-reranked",
                        _build_role_scope_retriever(
                            graph_retriever,
                            _build_reranker(args),
                            candidate_k=args.rerank_candidate_k,
                            chunks=chunks,
                        ),
                    )
                )

        evaluator = RetrievalEvaluator()
        reports = [
            evaluator.evaluate(
                retriever,
                cases,
                retrieve_k=args.retrieve_k,
                retriever_name=name,
            )
            for name, retriever in retrievers
        ]
    except (FileNotFoundError, ChunkLoadError, ValueError, ImportError, OSError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    _print_evaluation_reports(reports)
    return 0


def _ask(args: argparse.Namespace) -> int:
    try:
        if not args.question.strip():
            raise ValueError("question cannot be empty")
        retriever = _build_ask_retriever(args)
        context_builder = ContextBuilder(
            max_context_chars=args.max_context_chars,
            max_chunk_chars=args.max_context_chunk_chars,
        )
        chat_model = OllamaChatModel(
            args.ollama_model,
            base_url=args.ollama_url,
            timeout_seconds=args.ollama_timeout,
            temperature=args.temperature,
            keep_alive=args.keep_alive,
        )
        result = AnswerGenerator(
            retriever,
            context_builder,
            GroundedPromptBuilder(),
            chat_model,
        ).answer(args.question, top_k=args.top_k)
    except LLMError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except (FileNotFoundError, ChunkLoadError, ValueError, ImportError, OSError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    _print_answer(result, show_evidence=args.show_evidence)
    return 0


def _build_search_retriever(args: argparse.Namespace) -> Retriever:
    if args.mode == "dense":
        return _build_dense_retriever(args)

    graph_index = (
        GraphIndex(load_graph(args.graph))
        if args.mode in {"graph", "graph-reranked"}
        else None
    )
    chunks = load_chunks(args.chunks)
    sparse_retriever = BM25Retriever(chunks)
    if args.mode == "bm25":
        return sparse_retriever

    hybrid_retriever = HybridRetriever(
        _build_dense_retriever(args),
        sparse_retriever,
        candidate_k=args.candidate_k,
        rrf_k=args.rrf_k,
        dense_weight=args.dense_weight,
        bm25_weight=args.bm25_weight,
    )
    if args.mode == "hybrid":
        return hybrid_retriever
    if args.mode in {"graph", "graph-reranked"}:
        graph_retriever = _build_graph_retriever(
            hybrid_retriever,
            chunks,
            args,
            graph_index=graph_index,
        )
        if args.mode == "graph":
            return graph_retriever
        return _build_role_scope_retriever(
            graph_retriever,
            _build_reranker(args),
            candidate_k=args.rerank_candidate_k,
            chunks=chunks,
        )
    return _build_role_scope_retriever(
        hybrid_retriever,
        _build_reranker(args),
        candidate_k=args.rerank_candidate_k,
        chunks=chunks,
    )


def _build_dense_retriever(args: argparse.Namespace) -> DenseRetriever:
    return _build_dense_retriever_from_settings(
        persist_dir=args.persist_dir,
        collection=args.collection,
        model=args.model,
        device=args.device,
        batch_size=args.batch_size,
    )


def _build_dense_retriever_from_settings(
    *,
    persist_dir: Path,
    collection: str,
    model: str,
    device: str | None,
    batch_size: int,
) -> DenseRetriever:
    store = ChromaVectorStore(persist_dir, collection_name=collection)
    if store.count() == 0:
        raise ValueError("No chunks found in the vector index. Run the index command first.")
    store.validate_compatibility(model)
    provider = SentenceTransformerEmbeddingProvider(
        model,
        device=device,
        batch_size=batch_size,
    )
    return DenseRetriever(SemanticSearcher(provider, store))


def _build_ask_retriever(args: argparse.Namespace) -> RoleScopeAwareRetriever:
    graph_index = (
        GraphIndex(load_graph(args.graph))
        if args.retrieval_mode == "graph-reranked"
        else None
    )
    chunks = load_chunks(args.chunks)
    dense = _build_dense_retriever_from_settings(
        persist_dir=args.persist_dir,
        collection=args.collection,
        model=args.embedding_model,
        device=args.embedding_device,
        batch_size=args.embedding_batch_size,
    )
    hybrid = HybridRetriever(
        dense,
        BM25Retriever(chunks),
        candidate_k=args.candidate_k,
        rrf_k=args.rrf_k,
        dense_weight=args.dense_weight,
        bm25_weight=args.bm25_weight,
    )
    candidate_retriever: Retriever = hybrid
    if args.retrieval_mode == "graph-reranked":
        candidate_retriever = _build_graph_retriever(
            hybrid,
            chunks,
            args,
            graph_index=graph_index,
        )
    return _build_role_scope_retriever(
        candidate_retriever,
        _build_reranker(args),
        candidate_k=args.rerank_candidate_k,
        chunks=chunks,
    )


def _build_role_scope_retriever(
    candidate_retriever: Retriever,
    reranker: Reranker,
    *,
    candidate_k: int,
    chunks: list[Chunk] | None = None,
) -> RoleScopeAwareRetriever:
    """Add low-scale candidate admission and final relation/scope adjustment."""

    prefiltered = RoleScopeAwareRetriever(
        candidate_retriever,
        candidate_k=max(ROLE_SCOPE_PREFILTER_MIN_CANDIDATE_K, candidate_k * 2),
        adjustment_scale=ROLE_SCOPE_PREFILTER_SCORE_SCALE,
        focus_relation_clause=True,
        supplemental_chunks=chunks or (),
    )
    return RoleScopeAwareRetriever(
        RerankedRetriever(
            prefiltered,
            reranker,
            candidate_k=candidate_k,
        ),
        candidate_k=candidate_k,
        normalize_base_scores=True,
    )


def _build_graph_retriever(
    seed_retriever: Retriever,
    chunks: list[Chunk],
    args: argparse.Namespace,
    *,
    graph_index: GraphIndex | None = None,
) -> GraphAugmentedRetriever:
    return GraphAugmentedRetriever(
        seed_retriever,
        graph_index or GraphIndex(load_graph(args.graph)),
        chunks,
        seed_k=args.graph_seed_k,
        max_depth=args.graph_depth,
        direction=args.graph_direction,
        max_graph_nodes=args.max_graph_nodes,
        max_chunks_per_graph_node=args.max_chunks_per_graph_node,
        graph_weight=args.graph_weight,
        distance_decay=args.graph_distance_decay,
        navigation_penalty=args.graph_navigation_penalty,
        rrf_k=args.rrf_k,
    )


def _graph_build(args: argparse.Namespace) -> int:
    try:
        chunks = load_chunks(args.chunks)
        graph = KnowledgeGraphBuilder().build(
            chunks,
            documents=load_document_inventory(args.chunks),
        )
        save_graph(graph, args.output)
    except (
        FileNotFoundError,
        ChunkLoadError,
        GraphLoadError,
        ValueError,
        OSError,
    ) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    ambiguous = sum(
        link.reason == "ambiguous" for link in graph.unresolved_links
    )
    print(f"Schema version: {GRAPH_SCHEMA_VERSION}")
    print(f"Resolved document nodes: {len(graph.nodes)}")
    print(f"Edges: {len(graph.edges)}")
    print(f"Unresolved links: {len(graph.unresolved_links)}")
    print(f"Ambiguous links: {ambiguous}")
    print(f"Output path: {args.output.expanduser().resolve()}")
    return 0


def _graph_inspect(args: argparse.Namespace) -> int:
    try:
        graph = load_graph(args.graph)
        index = GraphIndex(graph)
        node = index.lookup(args.source)
        outgoing = index.neighbors(node.node_id, direction="outgoing")
        incoming = index.neighbors(node.node_id, direction="incoming")
        traversal = index.traverse(
            [node.node_id],
            max_depth=args.depth,
            direction=args.direction,
            max_nodes=args.max_nodes,
        )
    except (FileNotFoundError, GraphLoadError, KeyError, ValueError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(f"Selected node: {node.source_path}")
    print(f"Title: {node.title}")
    print(f"Node ID: {node.node_id}")
    print(f"Outgoing links: {len(outgoing)}")
    for node_id in outgoing:
        print(f"- {index.nodes_by_id[node_id].source_path}")
    print(f"Backlinks: {len(incoming)}")
    for node_id in incoming:
        print(f"- {index.nodes_by_id[node_id].source_path}")
    print(f"Traversal depth: {args.depth}")
    print(f"Traversal direction: {args.direction}")
    print("Traversal:")
    for result in traversal:
        reached = index.nodes_by_id[result.node_id]
        print(
            f"- depth={result.depth} source={reached.source_path} "
            f"from={index.nodes_by_id[result.reached_from_seed].source_path}"
        )
    unresolved = [
        link
        for link in graph.unresolved_links
        if link.source_node_id == node.node_id
    ]
    print(f"Unresolved links from selected document: {len(unresolved)}")
    for link in unresolved:
        suffix = (
            " candidates="
            + ", ".join(
                index.nodes_by_id[node_id].source_path
                for node_id in link.candidate_node_ids
            )
            if link.candidate_node_ids
            else ""
        )
        print(f"- {link.raw_target}: {link.reason}{suffix}")
    return 0


def _benchmark_embeddings(args: argparse.Namespace) -> int:
    try:
        overrides: dict[str, int] = {}
        for model_name, batch_size in args.model_batch_sizes:
            if model_name in overrides:
                raise ValueError(f"duplicate batch-size override for {model_name!r}")
            overrides[model_name] = batch_size
        config = EmbeddingBenchmarkConfig(
            chunks_path=args.chunks,
            benchmark_path=args.benchmark,
            graph_path=args.graph,
            index_root=args.index_root,
            output_path=args.output,
            models=tuple(args.models),
            device=args.device,
            reranker_device=args.reranker_device,
            batch_size_overrides=overrides,
            resume=args.resume,
            vault_root=args.vault_root,
        )
        result = EmbeddingBenchmarkRunner(config).run()
    except (FileNotFoundError, ValueError, ImportError, OSError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(render_comparison_tables(result))
    print(f"Results: {args.output.expanduser().resolve()}")
    return 0 if benchmark_succeeded(result, config.models) else 1


def _benchmark_llms(args: argparse.Namespace) -> int:
    if args.freeze_evidence:
        if args.resume:
            print("Error: --resume applies only to generation-only mode", file=sys.stderr)
            return 1
        return _freeze_generation_evidence(args)
    return _run_generation_benchmark(args)


def _freeze_generation_evidence(args: argparse.Namespace) -> int:
    try:
        cases = load_answer_cases(args.cases)
        chunks = load_chunks(args.chunks)
        validate_answer_case_evidence(cases, chunks)
        args.retrieval_mode = "graph-reranked"
        retriever = _build_ask_retriever(args)
        retrieval_parameters = _generation_retrieval_parameters(args)
        chunking = chunk_file_configuration(args.chunks)
        metadata = {
            "answer_cases_file": str(args.cases.expanduser().resolve()),
            "answer_cases_sha256": file_sha256(args.cases),
            "answer_cases_fingerprint": answer_cases_fingerprint(cases),
            "chunks_file": str(args.chunks.expanduser().resolve()),
            "chunks_sha256": file_sha256(args.chunks),
            "chunk_count": len(chunks),
            "vault_document_count": len(load_document_inventory(args.chunks)),
            "chunking": chunking,
            "max_chunk_chars": (
                chunking.get("max_chunk_chars") if chunking is not None else None
            ),
            "overlap_chars": (
                chunking.get("overlap_chars") if chunking is not None else None
            ),
            "embedding_model": args.embedding_model,
            "reranker_model": args.reranker_model,
            "graph_file": str(args.graph.expanduser().resolve()),
            "graph_sha256": file_sha256(args.graph),
            "context_budget_chars": args.context_budget,
            "evidence_policy": (
                "top-k graph-reranked results, deduplicated and rendered by "
                "ContextBuilder under one fixed character budget, followed by "
                "deterministically ordered human-audited fact-support supplements"
            ),
        }
        artifact = EvidenceFreezer(
            retriever,
            ContextBuilder(max_context_chars=args.context_budget),
            retrieval_mode="graph-reranked",
            retrieval_parameters=retrieval_parameters,
            top_k=args.top_k,
            audit_chunks=chunks,
        ).freeze(cases, metadata=metadata)
        save_frozen_evidence(artifact, args.frozen_evidence)
    except (
        FileNotFoundError,
        ChunkLoadError,
        GraphLoadError,
        ValueError,
        ImportError,
        OSError,
        RuntimeError,
    ) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(f"Frozen cases: {len(artifact.cases)}")
    print("Retrieval mode: graph-reranked")
    print(f"Evidence top-k: {args.top_k}")
    print(f"Context budget: {args.context_budget} characters")
    print(f"Artifact fingerprint: {artifact.artifact_fingerprint}")
    print(f"Output: {args.frozen_evidence.expanduser().resolve()}")
    return 0


def _run_generation_benchmark(args: argparse.Namespace) -> int:
    frozen_path = args.use_frozen_evidence or args.frozen_evidence
    think = {"disabled": False, "enabled": True, "omit": None}[args.thinking]
    try:
        settings = GenerationSettings(
            temperature=args.temperature,
            top_p=args.top_p,
            seed=args.seed,
            num_predict=args.num_predict,
            context_budget_chars=args.context_budget,
            keep_alive=args.keep_alive,
            think=think,
        )
        config = GenerationBenchmarkConfig(
            cases_path=args.cases,
            frozen_evidence_path=frozen_path,
            output_dir=args.output_dir,
            models=tuple(args.models),
            settings=settings,
            resume=args.resume,
            ollama_url=args.ollama_url,
            timeout_seconds=args.ollama_timeout,
        )
        summary = GenerationBenchmarkRunner(config).run()
    except (
        FileNotFoundError,
        ValueError,
        ImportError,
        OSError,
        RuntimeError,
    ) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(f"Benchmark status: {summary['status']}")
    models = summary.get("models", {})
    if isinstance(models, dict):
        for model_name, payload in models.items():
            if not isinstance(payload, dict):
                continue
            print(f"- {model_name}: {payload.get('status')}")
            message = payload.get("message")
            if isinstance(message, str) and message:
                print(message)
    print(f"Output directory: {args.output_dir.expanduser().resolve()}")
    return 0 if summary.get("status") == "completed" else 1


def _generation_retrieval_parameters(args: argparse.Namespace) -> dict[str, object]:
    return {
        "candidate_k": args.candidate_k,
        "rrf_k": args.rrf_k,
        "dense_weight": args.dense_weight,
        "bm25_weight": args.bm25_weight,
        "rerank_candidate_k": args.rerank_candidate_k,
        "top_k": args.top_k,
        "graph_seed_k": args.graph_seed_k,
        "graph_depth": args.graph_depth,
        "graph_direction": args.graph_direction,
        "max_graph_nodes": args.max_graph_nodes,
        "max_chunks_per_graph_node": args.max_chunks_per_graph_node,
        "graph_weight": args.graph_weight,
        "graph_distance_decay": args.graph_distance_decay,
        "graph_navigation_penalty": args.graph_navigation_penalty,
    }


def _build_reranker(args: argparse.Namespace) -> SentenceTransformerCrossEncoderReranker:
    return SentenceTransformerCrossEncoderReranker(
        args.reranker_model,
        device=args.reranker_device,
        batch_size=args.reranker_batch_size,
    )


def _load_vault(
    vault: Path,
    *,
    include_extensionless: bool,
    max_chunk_chars: int,
    overlap_chars: int,
) -> tuple[list[ParsedDocument], list[Chunk], int]:
    relative_paths = discover_markdown_files(vault, include_extensionless=include_extensionless)
    documents: list[ParsedDocument] = []
    chunks: list[Chunk] = []
    for relative_path in relative_paths:
        text = read_vault_file(vault, relative_path)
        document = parse_document(relative_path, text)
        documents.append(document)
        chunks.extend(
            chunk_document(document, max_chunk_chars=max_chunk_chars, overlap_chars=overlap_chars)
        )
    return documents, chunks, len(relative_paths)


def _document_metadata(document: ParsedDocument) -> dict[str, object]:
    metadata = to_jsonable(document)
    metadata.pop("text")
    metadata.pop("heading_spans")
    return metadata


def _print_summary(
    documents: list[ParsedDocument],
    chunks: list[Chunk],
    discovered_count: int,
    output_path: Path,
) -> None:
    print(f"Discovered files: {discovered_count}")
    print(f"Parsed documents: {len(documents)}")
    print(f"Empty documents: {sum(document.is_empty for document in documents)}")
    print(f"Generated chunks: {len(chunks)}")
    print(f"Templates: {sum(document.is_template for document in documents)}")
    print(f"Detected wikilinks: {sum(len(document.wikilinks) for document in documents)}")
    print(f"Output path: {output_path}")


def _print_update_report(
    report: UpdateReport,
    args: argparse.Namespace,
) -> None:
    print(f"Added documents: {len(report.added_documents)}")
    print(f"Modified documents: {len(report.modified_documents)}")
    print(f"Deleted documents: {len(report.deleted_documents)}")
    print(f"Unchanged documents: {len(report.unchanged_documents)}")
    print()
    print(f"Removed stale chunks: {report.removed_chunks}")
    print(f"Embedded chunks: {report.embedded_chunks}")
    print(f"Total documents: {report.total_documents}")
    print(f"Total chunks: {report.total_chunks}")
    print()
    print(f"Graph nodes: {report.graph_nodes}")
    print(f"Graph edges: {report.graph_edges}")
    print(f"Unresolved links: {report.unresolved_links}")
    print()
    print(f"Index mode: {report.mode}")
    print(f"State: {args.state.expanduser().resolve()}")
    print(f"Chunks: {args.chunks.expanduser().resolve()}")
    print(f"Graph: {args.graph.expanduser().resolve()}")
    print(f"Index: {args.persist_dir.expanduser().resolve()}")


def _print_search_result(
    rank: int,
    result: SearchResult,
    *,
    score_label: str = "score",
) -> None:
    chunk = result.chunk
    heading = " > ".join(chunk.heading_path)
    print(f"[{rank}] {score_label}={result.score:.4f}")
    print(f"source: {chunk.source_path}")
    print(f"heading: {heading}")
    print(f"lines: {chunk.start_line}-{chunk.end_line}")
    print()
    print(chunk.text)
    print()


def _print_evaluation_reports(reports: list[EvaluationReport]) -> None:
    print("Retriever  Hit@1  Hit@3  Hit@5  MRR  Coverage@5")
    for report in reports:
        coverage = (
            f"{report.document_coverage_at_5:.3f}"
            if report.coverage_case_count
            else "-"
        )
        print(
            f"{report.retriever_name:<9}  "
            f"{report.hit_at_1:.3f}  "
            f"{report.hit_at_3:.3f}  "
            f"{report.hit_at_5:.3f}  "
            f"{report.mean_reciprocal_rank:.3f}  "
            f"{coverage}"
        )

    if any(report.strict_chunk_case_count for report in reports):
        print()
        print("Strict chunk relevance")
        print("Retriever  Cases  Hit@1  Hit@3  Hit@5  MRR")
        for report in reports:
            print(
                f"{report.retriever_name:<9}  "
                f"{report.strict_chunk_case_count:>5}  "
                f"{report.strict_chunk_hit_at_1:.3f}  "
                f"{report.strict_chunk_hit_at_3:.3f}  "
                f"{report.strict_chunk_hit_at_5:.3f}  "
                f"{report.strict_chunk_mean_reciprocal_rank:.3f}"
            )

    for report in reports:
        if report.category_metrics:
            print()
            print(f"Per-category metrics ({report.retriever_name})")
            _print_grouped_metrics(report.category_metrics)
        if report.graph_requirement_metrics:
            print()
            print(f"Graph-required split ({report.retriever_name})")
            _print_grouped_metrics(
                report.graph_requirement_metrics,
                group_prefix="requires_graph=",
            )
        if report.difficulty_metrics:
            print()
            print(f"Difficulty split ({report.retriever_name})")
            _print_grouped_metrics(report.difficulty_metrics)

    for report in reports:
        print()
        print(f"Failed queries ({report.retriever_name}, top {report.retrieve_k}):")
        failed = [result for result in report.query_results if result.first_relevant_rank is None]
        if not failed:
            print("- none")
            continue
        for result in failed:
            sources = list(dict.fromkeys(result.returned_source_paths))
            print(f"- {result.case_id}: {result.query}")
            print(f"  first relevant rank: none")
            print(f"  returned sources: {', '.join(sources) if sources else '(none)'}")


def _print_grouped_metrics(
    metrics: tuple[GroupedEvaluationMetrics, ...],
    *,
    group_prefix: str = "",
) -> None:
    print("Group  Cases  Hit@1  Hit@3  Hit@5  MRR  Coverage@5")
    for metric in metrics:
        coverage = (
            f"{metric.document_coverage_at_5:.3f}"
            if metric.coverage_case_count
            else "-"
        )
        print(
            f"{group_prefix}{metric.group:<31}  "
            f"{metric.number_of_cases:>5}  "
            f"{metric.hit_at_1:.3f}  "
            f"{metric.hit_at_3:.3f}  "
            f"{metric.hit_at_5:.3f}  "
            f"{metric.mean_reciprocal_rank:.3f}  "
            f"{coverage}"
        )


def _print_answer(result: AnswerResult, *, show_evidence: bool) -> None:
    print("Answer:")
    print()
    print(result.answer)
    print()
    print(render_sources(result))
    print()
    print("Grounding:")
    if result.grounding_status is GroundingStatus.GROUNDED:
        print("Grounding status: grounded")
    elif result.grounding_status is GroundingStatus.INSUFFICIENT_EVIDENCE:
        print("Grounding status: insufficient evidence")
    else:
        print("Warning: no valid citation labels were produced.")
    print(f"Evidence chunks supplied: {len(result.all_sources)}")
    print(f"Valid citations used: {len(result.citations)}")
    print(f"Evidence truncated: {'yes' if result.evidence_truncated else 'no'}")
    if result.unknown_citation_labels:
        labels = ", ".join(f"[{label}]" for label in result.unknown_citation_labels)
        print(f"Warning: unknown citation labels were found: {labels}")
    if show_evidence:
        print()
        print("Evidence supplied to model:")
        print()
        print(result.evidence_context.rendered_text or "(none)")


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return parsed


def _positive_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed) or parsed <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return parsed


def _non_negative_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed) or parsed < 0:
        raise argparse.ArgumentTypeError("cannot be negative")
    return parsed


def _non_negative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("cannot be negative")
    return parsed


def _unit_interval_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed) or not 0.0 <= parsed <= 1.0:
        raise argparse.ArgumentTypeError("must be between zero and one")
    return parsed


def _model_batch_size(value: str) -> tuple[str, int]:
    model_name, separator, raw_size = value.rpartition("=")
    if not separator or model_name not in EMBEDDING_BENCHMARK_MODELS:
        raise argparse.ArgumentTypeError(
            "must use a supported MODEL=SIZE pair (for example BAAI/bge-m3=16)"
        )
    try:
        batch_size = _positive_int(raw_size)
    except (argparse.ArgumentTypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError("batch size must be a positive integer") from exc
    return model_name, batch_size


def _configure_console_streams() -> None:
    """Avoid Windows console encoding failures while preserving test streams."""

    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            reconfigure(errors="replace")


if __name__ == "__main__":
    raise SystemExit(main())
