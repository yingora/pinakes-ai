import json
from collections import Counter
from pathlib import Path

import pytest

from pinakes.evaluation import (
    BENCHMARK_V2_CATEGORIES,
    EvaluationCase,
    RetrievalEvaluator,
    load_evaluation_cases,
    validate_benchmark_documents,
)
from pinakes.models import Chunk
from pinakes.vector_store import SearchResult


def make_result(chunk_id: str, source_path: str) -> SearchResult:
    return SearchResult(
        chunk=Chunk(
            chunk_id=chunk_id,
            doc_id=f"doc-{chunk_id}",
            text=chunk_id,
            source_path=source_path,
            title=chunk_id,
            heading_path=[chunk_id],
            start_line=1,
            end_line=1,
            vault_section="notes",
            doc_type="general",
            is_template=False,
            content_hash=f"hash-{chunk_id}",
            wikilinks=[],
            has_table=False,
            has_code_block=False,
            has_list=False,
        ),
        score=1.0,
    )


class FakeRetriever:
    def __init__(self, results: dict[str, list[SearchResult]]) -> None:
        self.results = results

    def search(self, query: str, *, top_k: int = 5) -> list[SearchResult]:
        return self.results.get(query, [])[:top_k]


def v2_case(
    case_id: str,
    question: str,
    source: str,
    *,
    category: str = "factual_lookup",
) -> dict[str, object]:
    return {
        "id": case_id,
        "question": question,
        "category": category,
        "difficulty": "easy",
        "requires_graph": False,
        "primary_documents": [source],
        "supporting_documents": [],
        "relevant_documents": [source],
        "notes": "Grounded unit-test case.",
    }


def write_v2(path: Path, cases: list[dict[str, object]]) -> None:
    categories = list(dict.fromkeys(str(case["category"]) for case in cases))
    path.write_text(
        json.dumps(
            {
                "schema_version": "2.0",
                "categories": categories,
                "cases": cases,
            }
        ),
        encoding="utf-8",
    )




def test_v2_missing_document_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "v2.json"
    write_v2(
        path,
        [
            v2_case("one", "Where is the first record?", "one.md"),
            v2_case("two", "How was the second run handled?", "missing.md"),
        ],
    )

    cases = load_evaluation_cases(path)

    with pytest.raises(ValueError, match="labels missing document 'missing.md'"):
        validate_benchmark_documents(cases, {"one.md": False})


def test_v2_template_relevance_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "v2.json"
    write_v2(
        path,
        [
            v2_case("one", "Where is the first record?", "one.md"),
            v2_case("two", "How was the protocol drafted?", "tpl-note.md"),
        ],
    )

    cases = load_evaluation_cases(path)

    with pytest.raises(ValueError, match="labels template document 'tpl-note.md'"):
        validate_benchmark_documents(
            cases,
            {"one.md": False, "tpl-note.md": True},
        )


def test_v2_duplicate_case_id_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "v2.json"
    write_v2(
        path,
        [
            v2_case("same", "Where is the first record?", "one.md"),
            v2_case("same", "How was the second run handled?", "two.md"),
        ],
    )

    with pytest.raises(ValueError, match="duplicate evaluation case ID: same"):
        load_evaluation_cases(path)


def test_document_level_relevance_matches_normalized_source_path() -> None:
    case = EvaluationCase(
        "case",
        "query",
        frozenset(),
        frozenset({"project/evidence.md"}),
    )

    result = RetrievalEvaluator().evaluate(
        FakeRetriever(
            {
                "query": [
                    make_result("miss", "other.md"),
                    make_result("hit", r"project\evidence.md"),
                ]
            }
        ),
        [case],
        retriever_name="fake",
    ).query_results[0]

    assert result.first_relevant_rank == 2
    assert result.hit_at_3 is True


def test_document_ranking_deduplicates_repeated_source_chunks() -> None:
    case = EvaluationCase(
        "case",
        "query",
        frozenset(),
        frozenset({"relevant.md"}),
    )

    result = RetrievalEvaluator().evaluate(
        FakeRetriever(
            {
                "query": [
                    make_result("a-1", "duplicate.md"),
                    make_result("a-2", "duplicate.md"),
                    make_result("b", "relevant.md"),
                ]
            }
        ),
        [case],
        retriever_name="fake",
    ).query_results[0]

    assert result.first_relevant_rank == 2
    assert result.returned_source_paths == ("duplicate.md", "relevant.md")


def test_per_category_aggregation() -> None:
    cases = [
        EvaluationCase(
            "a",
            "hit",
            frozenset(),
            frozenset({"hit.md"}),
            category="factual_lookup",
        ),
        EvaluationCase(
            "b",
            "miss",
            frozenset(),
            frozenset({"missing.md"}),
            category="project_state",
        ),
    ]

    report = RetrievalEvaluator().evaluate(
        FakeRetriever(
            {
                "hit": [make_result("hit", "hit.md")],
                "miss": [make_result("other", "other.md")],
            }
        ),
        cases,
        retriever_name="fake",
    )

    metrics = {metric.group: metric for metric in report.category_metrics}
    assert metrics["factual_lookup"].hit_at_1 == 1.0
    assert metrics["project_state"].hit_at_5 == 0.0


def test_graph_requirement_split() -> None:
    cases = [
        EvaluationCase(
            "direct",
            "direct",
            frozenset(),
            frozenset({"direct.md"}),
            requires_graph=False,
        ),
        EvaluationCase(
            "graph",
            "graph",
            frozenset(),
            frozenset({"graph.md"}),
            requires_graph=True,
        ),
    ]

    report = RetrievalEvaluator().evaluate(
        FakeRetriever(
            {
                "direct": [make_result("direct", "direct.md")],
                "graph": [make_result("miss", "other.md")],
            }
        ),
        cases,
        retriever_name="fake",
    )

    metrics = {metric.group: metric for metric in report.graph_requirement_metrics}
    assert metrics["false"].hit_at_1 == 1.0
    assert metrics["true"].hit_at_1 == 0.0


def test_difficulty_split() -> None:
    cases = [
        EvaluationCase(
            "easy",
            "easy",
            frozenset(),
            frozenset({"easy.md"}),
            difficulty="easy",
        ),
        EvaluationCase(
            "hard",
            "hard",
            frozenset(),
            frozenset({"hard.md"}),
            difficulty="hard",
        ),
    ]

    report = RetrievalEvaluator().evaluate(
        FakeRetriever(
            {
                "easy": [make_result("easy", "easy.md")],
                "hard": [make_result("hard", "hard.md")],
            }
        ),
        cases,
        retriever_name="fake",
    )

    assert [(metric.group, metric.number_of_cases) for metric in report.difficulty_metrics] == [
        ("easy", 1),
        ("hard", 1),
    ]


def test_multi_document_coverage_uses_top_five_unique_sources() -> None:
    primary = frozenset({"a.md", "b.md", "c.md"})
    case = EvaluationCase(
        "coverage",
        "coverage",
        frozenset(),
        primary,
        primary_sources=primary,
    )

    report = RetrievalEvaluator().evaluate(
        FakeRetriever(
            {
                "coverage": [
                    make_result("a-1", "a.md"),
                    make_result("a-2", "a.md"),
                    make_result("x", "x.md"),
                    make_result("b", "b.md"),
                ]
            }
        ),
        [case],
        retriever_name="fake",
    )

    assert report.query_results[0].document_coverage_at_5 == pytest.approx(2 / 3)
    assert report.coverage_case_count == 1
    assert report.document_coverage_at_5 == pytest.approx(2 / 3)


def test_legacy_list_remains_supported(tmp_path: Path) -> None:
    path = tmp_path / "legacy.json"
    path.write_text(
        json.dumps(
            [
                {
                    "id": "legacy",
                    "query": "old question",
                    "relevant_sources": ["old.md"],
                    "relevant_chunk_ids": ["old-chunk"],
                }
            ]
        ),
        encoding="utf-8",
    )

    cases = load_evaluation_cases(path)

    assert cases[0].benchmark_version == "1"
    assert cases[0].category is None
    assert cases[0].relevant_chunk_ids == frozenset({"old-chunk"})
