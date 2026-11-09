import json
from pathlib import Path

import pytest

from pinakes.evaluation import (
    EvaluationCase,
    RetrievalEvaluator,
    load_evaluation_cases,
    normalize_source_path,
)
from pinakes.indexing import load_chunks
from pinakes.models import Chunk
from pinakes.graph_retrieval import GraphCandidateDiagnostic
from pinakes.vector_store import SearchResult


def make_result(chunk_id: str, source_path: str) -> SearchResult:
    chunk = Chunk(
        chunk_id=chunk_id,
        doc_id=f"doc_{chunk_id}",
        text=chunk_id,
        source_path=source_path,
        title=chunk_id,
        heading_path=[chunk_id],
        start_line=1,
        end_line=1,
        vault_section="notes",
        doc_type="general",
        is_template=False,
        content_hash=f"hash_{chunk_id}",
        wikilinks=[],
        has_table=False,
        has_code_block=False,
        has_list=False,
    )
    return SearchResult(chunk=chunk, score=1.0)


class FakeRetriever:
    def __init__(self, by_query: dict[str, list[SearchResult]]) -> None:
        self.by_query = by_query
        self.calls: list[tuple[str, int]] = []

    def search(self, query: str, *, top_k: int = 5) -> list[SearchResult]:
        self.calls.append((query, top_k))
        return self.by_query.get(query, [])[:top_k]


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value), encoding="utf-8")


def valid_case(**overrides: object) -> dict[str, object]:
    value: dict[str, object] = {
        "id": "case-1",
        "query": "find the experiment",
        "relevant_sources": ["projects/example.md"],
        "relevant_chunk_ids": [],
    }
    value.update(overrides)
    return value


def test_valid_evaluation_json_loads_and_preserves_order(tmp_path: Path) -> None:
    path = tmp_path / "cases.json"
    write_json(
        path,
        [
            valid_case(),
            valid_case(
                id="case-2",
                query="second",
                relevant_sources=[],
                relevant_chunk_ids=[" chunk_2 "],
            ),
        ],
    )

    cases = load_evaluation_cases(path)

    assert [case.case_id for case in cases] == ["case-1", "case-2"]
    assert cases[0].relevant_sources == frozenset({"projects/example.md"})
    assert cases[1].relevant_chunk_ids == frozenset({"chunk_2"})


def test_nonexistent_file_has_clear_error(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Evaluation JSON file does not exist"):
        load_evaluation_cases(tmp_path / "missing.json")


def test_malformed_json_has_clear_error(tmp_path: Path) -> None:
    path = tmp_path / "cases.json"
    path.write_text("{bad", encoding="utf-8")

    with pytest.raises(ValueError, match="Could not parse evaluation JSON"):
        load_evaluation_cases(path)


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        ({}, "top-level list"),
        (["not an object"], "must be an object"),
        ([{"query": "q", "relevant_sources": ["a.md"]}], "missing 'id'"),
        ([valid_case(id=" ")], "field 'id' cannot be empty"),
        ([{"id": "x", "relevant_sources": ["a.md"]}], "missing 'query'"),
        ([valid_case(query=" ")], "field 'query' cannot be empty"),
        ([valid_case(relevant_sources="a.md")], "relevant_sources.*list of strings"),
        ([valid_case(relevant_chunk_ids="chunk")], "relevant_chunk_ids.*list of strings"),
        (
            [valid_case(relevant_sources=[], relevant_chunk_ids=[])],
            "at least one relevance label",
        ),
        ([valid_case(relevant_sources=[" "])], "contains an empty value"),
        (
            [valid_case(relevant_chunk_ids=["chunk_1", " chunk_1 "])],
            "relevant_chunk_ids.*duplicate",
        ),
        ([valid_case(), valid_case()], "duplicate evaluation case ID"),
    ],
)
def test_invalid_evaluation_content_is_rejected(
    tmp_path: Path,
    payload: object,
    message: str,
) -> None:
    path = tmp_path / "cases.json"
    write_json(path, payload)

    with pytest.raises(ValueError, match=message):
        load_evaluation_cases(path)


def test_source_path_normalization() -> None:
    assert normalize_source_path(r".\projects\demo\..\example.md") == "projects/example.md"


def test_source_and_chunk_id_relevance_and_metrics() -> None:
    cases = [
        EvaluationCase("source", "source query", frozenset(), frozenset({"project/a.md"})),
        EvaluationCase("chunk", "chunk query", frozenset({"wanted"}), frozenset()),
    ]
    retriever = FakeRetriever(
        {
            "source query": [
                make_result("x", "other.md"),
                make_result("y", r"project\a.md"),
            ],
            "chunk query": [make_result("wanted", "unlabelled.md")],
        }
    )

    report = RetrievalEvaluator().evaluate(
        retriever,
        cases,
        retrieve_k=5,
        retriever_name="fake",
    )

    assert retriever.calls == [("source query", 5), ("chunk query", 5)]
    assert [result.case_id for result in report.query_results] == ["source", "chunk"]
    assert report.query_results[0].first_relevant_rank == 2
    assert report.query_results[0].hit_at_1 is False
    assert report.query_results[0].hit_at_3 is True
    assert report.query_results[0].hit_at_5 is True
    assert report.query_results[0].reciprocal_rank == 0.5
    assert report.query_results[1].first_relevant_rank == 1
    assert report.hit_at_1 == 0.5
    assert report.hit_at_3 == 1.0
    assert report.hit_at_5 == 1.0
    assert report.mean_reciprocal_rank == 0.75


def test_strict_chunk_metrics_ignore_source_only_cases_and_preserve_or_relevance() -> None:
    cases = [
        EvaluationCase(
            "source-only",
            "source query",
            frozenset(),
            frozenset({"source.md"}),
        ),
        EvaluationCase(
            "both",
            "both query",
            frozenset({"strict-hit"}),
            frozenset({"labelled.md"}),
        ),
    ]
    retriever = FakeRetriever(
        {
            "source query": [make_result("source-hit", "source.md")],
            "both query": [
                make_result("wrong-chunk", "labelled.md"),
                make_result("strict-hit", "labelled.md"),
            ],
        }
    )

    report = RetrievalEvaluator().evaluate(
        retriever,
        cases,
        retriever_name="fake",
    )

    assert report.hit_at_1 == 1.0
    assert report.query_results[1].first_relevant_rank == 1
    assert report.query_results[1].first_strict_chunk_rank == 2
    assert report.strict_chunk_case_count == 1
    assert report.strict_chunk_hit_at_1 == 0.0
    assert report.strict_chunk_hit_at_3 == 1.0
    assert report.strict_chunk_hit_at_5 == 1.0
    assert report.strict_chunk_mean_reciprocal_rank == 0.5


def test_no_chunk_labels_produce_zero_strict_metrics() -> None:
    case = EvaluationCase(
        "source-only",
        "query",
        frozenset(),
        frozenset({"source.md"}),
    )

    report = RetrievalEvaluator().evaluate(
        FakeRetriever({"query": [make_result("hit", "source.md")]}),
        [case],
        retriever_name="fake",
    )

    assert report.strict_chunk_case_count == 0
    assert report.strict_chunk_hit_at_1 == 0.0
    assert report.strict_chunk_mean_reciprocal_rank == 0.0




def test_hit_at_k_works_when_retrieve_k_is_smaller_than_five() -> None:
    case = EvaluationCase("case", "query", frozenset({"hit"}), frozenset())
    retriever = FakeRetriever(
        {"query": [make_result("miss", "miss.md"), make_result("hit", "hit.md")]}
    )

    result = RetrievalEvaluator().evaluate(
        retriever,
        [case],
        retrieve_k=2,
        retriever_name="fake",
    ).query_results[0]

    assert result.hit_at_1 is False
    assert result.hit_at_3 is True
    assert result.hit_at_5 is True


def test_no_hit_is_visible_in_diagnostics() -> None:
    case = EvaluationCase("failed", "query", frozenset({"missing"}), frozenset())

    result = RetrievalEvaluator().evaluate(
        FakeRetriever({"query": [make_result("other", "other.md")]}),
        [case],
        retriever_name="fake",
    ).query_results[0]

    assert result.first_relevant_rank is None
    assert result.reciprocal_rank == 0.0
    assert result.returned_chunk_ids == ("other",)
    assert result.returned_source_paths == ("other.md",)
    assert result.hit_at_5 is False


def test_reranked_retriever_name_uses_identical_metric_calculation() -> None:
    case = EvaluationCase("case", "query", frozenset({"hit"}), frozenset())
    retriever = FakeRetriever(
        {"query": [make_result("miss", "miss.md"), make_result("hit", "hit.md")]}
    )

    report = RetrievalEvaluator().evaluate(
        retriever,
        [case],
        retriever_name="reranked",
    )

    assert report.retriever_name == "reranked"
    assert report.hit_at_1 == 0.0
    assert report.hit_at_3 == 1.0
    assert report.hit_at_5 == 1.0
    assert report.mean_reciprocal_rank == 0.5


@pytest.mark.parametrize("retrieve_k", [0, -1])
def test_invalid_retrieve_k_is_rejected(retrieve_k: int) -> None:
    case = EvaluationCase("case", "query", frozenset({"hit"}), frozenset())
    with pytest.raises(ValueError, match="retrieve_k must be greater than zero"):
        RetrievalEvaluator().evaluate(
            FakeRetriever({}),
            [case],
            retrieve_k=retrieve_k,
            retriever_name="fake",
        )


def test_empty_cases_are_rejected() -> None:
    with pytest.raises(ValueError, match="evaluation cases cannot be empty"):
        RetrievalEvaluator().evaluate(FakeRetriever({}), [], retriever_name="fake")


def test_empty_retriever_name_is_rejected() -> None:
    case = EvaluationCase("case", "query", frozenset({"hit"}), frozenset())
    with pytest.raises(ValueError, match="retriever_name cannot be empty"):
        RetrievalEvaluator().evaluate(FakeRetriever({}), [case], retriever_name=" ")


def test_graph_diagnostics_record_seed_expansion_depth_and_origin() -> None:
    case = EvaluationCase(
        "graph",
        "linked",
        frozenset({"linked-chunk"}),
        frozenset({"linked.md"}),
    )

    class DiagnosticRetriever(FakeRetriever):
        last_diagnostics = (
            GraphCandidateDiagnostic(
                "seed-chunk",
                "seed.md",
                "seed-node",
                False,
                0,
                "seed-node",
                "seed.md",
            ),
            GraphCandidateDiagnostic(
                "linked-chunk",
                "linked.md",
                "linked-node",
                True,
                1,
                "seed-node",
                "seed.md",
            ),
        )

    report = RetrievalEvaluator().evaluate(
        DiagnosticRetriever(
            {"linked": [make_result("linked-chunk", "linked.md")]}
        ),
        [case],
        retriever_name="graph-reranked",
    )
    result = report.query_results[0]

    assert result.relevant_was_seed is False
    assert result.relevant_introduced_by_graph is True
    assert result.relevant_graph_depth == 1
    assert result.originating_seed_source_path == "seed.md"
