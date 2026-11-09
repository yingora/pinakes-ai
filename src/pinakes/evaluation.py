"""Retrieval benchmark loading, validation, and deterministic metrics."""

from __future__ import annotations

import json
import posixpath
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from difflib import SequenceMatcher
from json import JSONDecodeError
from pathlib import Path

from pinakes.retrieval import Retriever


BENCHMARK_V2_CATEGORIES = (
    "factual_lookup",
    "project_state",
    "person_responsibility",
    "equipment_operation",
    "protocol_requirements",
    "dataset_provenance",
    "result_provenance",
    "code_environment_provenance",
    "meeting_decision",
    "failure_history",
    "handover_memory",
    "cross_project_relationship",
    "multi_document_chain",
    "temporal_lifecycle",
    "graph_relational",
)
BENCHMARK_V2_SCHEMA_VERSIONS = frozenset({"2", "2.0"})
VALID_DIFFICULTIES = ("easy", "medium", "hard")
_PLACEHOLDER_PATH_RE = re.compile(r"(?:\.\.\.|<[^>]*>|\{\{[^}]*\}\}|\[[^]]*\])")


@dataclass(frozen=True)
class EvaluationCase:
    """One retrieval query and its document and/or chunk relevance labels."""

    case_id: str
    query: str
    relevant_chunk_ids: frozenset[str]
    relevant_sources: frozenset[str]
    category: str | None = None
    requires_graph: bool | None = None
    difficulty: str | None = None
    primary_sources: frozenset[str] = frozenset()
    supporting_sources: frozenset[str] = frozenset()
    notes: str = ""
    benchmark_version: str = "1"
    duplicate_relevance_justification: str | None = None


@dataclass(frozen=True)
class QueryEvaluationResult:
    """Metrics and compact diagnostics for one evaluation query."""

    case_id: str
    query: str
    first_relevant_rank: int | None
    returned_chunk_ids: tuple[str, ...]
    returned_source_paths: tuple[str, ...]
    hit_at_1: bool
    hit_at_3: bool
    hit_at_5: bool
    reciprocal_rank: float
    first_strict_chunk_rank: int | None = None
    relevant_was_seed: bool | None = None
    relevant_introduced_by_graph: bool | None = None
    relevant_graph_depth: int | None = None
    originating_seed_source_path: str | None = None
    category: str | None = None
    requires_graph: bool | None = None
    difficulty: str | None = None
    document_coverage_at_5: float | None = None


@dataclass(frozen=True)
class GroupedEvaluationMetrics:
    """Aggregate metrics for one benchmark category or split value."""

    group: str
    number_of_cases: int
    hit_at_1: float
    hit_at_3: float
    hit_at_5: float
    mean_reciprocal_rank: float
    coverage_case_count: int = 0
    document_coverage_at_5: float = 0.0


@dataclass(frozen=True)
class EvaluationReport:
    """Aggregate metrics and ordered per-query results for one retriever."""

    retriever_name: str
    number_of_cases: int
    retrieve_k: int
    hit_at_1: float
    hit_at_3: float
    hit_at_5: float
    mean_reciprocal_rank: float
    query_results: tuple[QueryEvaluationResult, ...]
    strict_chunk_case_count: int = 0
    strict_chunk_hit_at_1: float = 0.0
    strict_chunk_hit_at_3: float = 0.0
    strict_chunk_hit_at_5: float = 0.0
    strict_chunk_mean_reciprocal_rank: float = 0.0
    coverage_case_count: int = 0
    document_coverage_at_5: float = 0.0
    category_metrics: tuple[GroupedEvaluationMetrics, ...] = ()
    graph_requirement_metrics: tuple[GroupedEvaluationMetrics, ...] = ()
    difficulty_metrics: tuple[GroupedEvaluationMetrics, ...] = ()


def normalize_source_path(value: str) -> str:
    """Normalize separators and redundant path segments for label comparison."""

    normalized = value.strip().replace("\\", "/")
    return posixpath.normpath(normalized)


def load_evaluation_cases(path: Path) -> list[EvaluationCase]:
    """Load legacy list JSON or a strictly validated Benchmark v2 object."""

    input_path = Path(path).expanduser()
    try:
        payload = json.loads(input_path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Evaluation JSON file does not exist: {input_path}") from exc
    except JSONDecodeError as exc:
        raise ValueError(f"Could not parse evaluation JSON: {exc.msg}") from exc

    if isinstance(payload, list):
        return _load_legacy_cases(payload)
    if isinstance(payload, dict):
        if "schema_version" not in payload:
            raise ValueError(
                "Evaluation JSON must contain a top-level list (legacy) or a "
                "versioned object (v2)"
            )
        return _load_v2_cases(payload)
    raise ValueError(
        "Evaluation JSON must contain a top-level list (legacy) or object (v2)"
    )


def validate_benchmark_documents(
    cases: Sequence[EvaluationCase],
    document_templates: Mapping[str, bool],
) -> None:
    """Validate v2 document labels against a canonical source/template inventory."""

    normalized_inventory: dict[str, bool] = {}
    for source_path, is_template in document_templates.items():
        normalized = normalize_source_path(source_path)
        previous = normalized_inventory.get(normalized)
        if previous is not None and previous != bool(is_template):
            raise ValueError(
                f"inconsistent template metadata for benchmark document {normalized!r}"
            )
        normalized_inventory[normalized] = bool(is_template)

    for case in cases:
        if case.benchmark_version != "2":
            continue
        for source_path in sorted(case.relevant_sources):
            if source_path not in normalized_inventory:
                raise ValueError(
                    f"benchmark case {case.case_id!r} labels missing document "
                    f"{source_path!r}"
                )
            if normalized_inventory[source_path]:
                raise ValueError(
                    f"benchmark case {case.case_id!r} labels template document "
                    f"{source_path!r} as evidence"
                )


class RetrievalEvaluator:
    """Evaluate document retrieval with Hit@1/3/5, MRR, and coverage."""

    def evaluate(
        self,
        retriever: Retriever,
        cases: Sequence[EvaluationCase],
        *,
        retrieve_k: int = 10,
        retriever_name: str,
    ) -> EvaluationReport:
        """Evaluate every case once and return aggregate and grouped metrics."""

        if retrieve_k <= 0:
            raise ValueError("retrieve_k must be greater than zero")
        if not cases:
            raise ValueError("evaluation cases cannot be empty")
        if not retriever_name.strip():
            raise ValueError("retriever_name cannot be empty")

        query_results: list[QueryEvaluationResult] = []
        strict_chunk_ranks: list[int | None] = []
        for case in cases:
            results = retriever.search(case.query, top_k=retrieve_k)
            unique_document_results = _deduplicate_results_by_source(results)
            graph_diagnostics = _graph_diagnostics(retriever)
            if case.relevant_sources:
                first_rank = next(
                    (
                        rank
                        for rank, result in enumerate(unique_document_results, start=1)
                        if normalize_source_path(result.chunk.source_path)
                        in case.relevant_sources
                    ),
                    None,
                )
            else:
                first_rank = next(
                    (
                        rank
                        for rank, result in enumerate(results, start=1)
                        if result.chunk.chunk_id in case.relevant_chunk_ids
                    ),
                    None,
                )
            first_strict_chunk_rank = (
                next(
                    (
                        rank
                        for rank, result in enumerate(results, start=1)
                        if result.chunk.chunk_id in case.relevant_chunk_ids
                    ),
                    None,
                )
                if case.relevant_chunk_ids
                else None
            )
            if case.relevant_chunk_ids:
                strict_chunk_ranks.append(first_strict_chunk_rank)
            reciprocal_rank = 0.0 if first_rank is None else 1.0 / first_rank
            coverage = _document_coverage_at_5(unique_document_results, case)
            relevant_graph_diagnostics = [
                diagnostic
                for diagnostic in graph_diagnostics
                if (
                    getattr(diagnostic, "chunk_id", None) in case.relevant_chunk_ids
                    or normalize_source_path(
                        str(getattr(diagnostic, "source_path", ""))
                    )
                    in case.relevant_sources
                )
            ]
            relevant_seed = [
                diagnostic
                for diagnostic in relevant_graph_diagnostics
                if not bool(getattr(diagnostic, "introduced_by_graph", False))
            ]
            relevant_expanded = [
                diagnostic
                for diagnostic in relevant_graph_diagnostics
                if bool(getattr(diagnostic, "introduced_by_graph", False))
            ]
            first_expanded = min(
                relevant_expanded,
                key=lambda diagnostic: (
                    int(getattr(diagnostic, "graph_depth", 0)),
                    str(getattr(diagnostic, "chunk_id", "")),
                ),
                default=None,
            )
            query_results.append(
                QueryEvaluationResult(
                    case_id=case.case_id,
                    query=case.query,
                    first_relevant_rank=first_rank,
                    returned_chunk_ids=tuple(result.chunk.chunk_id for result in results),
                    returned_source_paths=tuple(
                        normalize_source_path(result.chunk.source_path)
                        for result in unique_document_results
                    ),
                    hit_at_1=first_rank is not None and first_rank <= 1,
                    hit_at_3=first_rank is not None and first_rank <= 3,
                    hit_at_5=first_rank is not None and first_rank <= 5,
                    reciprocal_rank=reciprocal_rank,
                    first_strict_chunk_rank=first_strict_chunk_rank,
                    relevant_was_seed=bool(relevant_seed)
                    if graph_diagnostics
                    else None,
                    relevant_introduced_by_graph=bool(relevant_expanded)
                    if graph_diagnostics
                    else None,
                    relevant_graph_depth=(
                        int(getattr(first_expanded, "graph_depth"))
                        if first_expanded is not None
                        else None
                    ),
                    originating_seed_source_path=(
                        str(
                            getattr(
                                first_expanded,
                                "originating_seed_source_path",
                            )
                        )
                        if first_expanded is not None
                        else None
                    ),
                    category=case.category,
                    requires_graph=case.requires_graph,
                    difficulty=case.difficulty,
                    document_coverage_at_5=coverage,
                )
            )

        count = len(query_results)
        (
            strict_hit_at_1,
            strict_hit_at_3,
            strict_hit_at_5,
            strict_mrr,
        ) = _metrics_from_ranks(strict_chunk_ranks)
        coverage_values = [
            result.document_coverage_at_5
            for result in query_results
            if result.document_coverage_at_5 is not None
        ]
        return EvaluationReport(
            retriever_name=retriever_name.strip(),
            number_of_cases=count,
            retrieve_k=retrieve_k,
            hit_at_1=sum(result.hit_at_1 for result in query_results) / count,
            hit_at_3=sum(result.hit_at_3 for result in query_results) / count,
            hit_at_5=sum(result.hit_at_5 for result in query_results) / count,
            mean_reciprocal_rank=sum(result.reciprocal_rank for result in query_results)
            / count,
            query_results=tuple(query_results),
            strict_chunk_case_count=len(strict_chunk_ranks),
            strict_chunk_hit_at_1=strict_hit_at_1,
            strict_chunk_hit_at_3=strict_hit_at_3,
            strict_chunk_hit_at_5=strict_hit_at_5,
            strict_chunk_mean_reciprocal_rank=strict_mrr,
            coverage_case_count=len(coverage_values),
            document_coverage_at_5=(
                sum(coverage_values) / len(coverage_values) if coverage_values else 0.0
            ),
            category_metrics=_group_metrics(
                query_results,
                attribute="category",
                ordered_values=BENCHMARK_V2_CATEGORIES,
            ),
            graph_requirement_metrics=_group_metrics(
                query_results,
                attribute="requires_graph",
                ordered_values=(False, True),
            ),
            difficulty_metrics=_group_metrics(
                query_results,
                attribute="difficulty",
                ordered_values=VALID_DIFFICULTIES,
            ),
        )


def _load_legacy_cases(payload: list[object]) -> list[EvaluationCase]:
    cases: list[EvaluationCase] = []
    seen_ids: set[str] = set()
    for index, item in enumerate(payload):
        if not isinstance(item, dict):
            raise ValueError(f"evaluation case at index {index} must be an object")

        case_id = _required_non_empty_string(item, "id", index)
        query = _required_non_empty_string(item, "query", index)
        _check_duplicate_id(case_id, seen_ids)

        source_values = _optional_string_list(item, "relevant_sources", index)
        chunk_ids = _optional_string_list(item, "relevant_chunk_ids", index)
        _reject_duplicate_values(chunk_ids, "relevant_chunk_ids", index)
        relevant_sources = frozenset(
            normalize_source_path(value) for value in source_values
        )
        relevant_chunk_ids = frozenset(chunk_ids)
        if not relevant_sources and not relevant_chunk_ids:
            raise ValueError(
                f"evaluation case {case_id!r} must contain at least one relevance label"
            )

        cases.append(
            EvaluationCase(
                case_id=case_id,
                query=query,
                relevant_chunk_ids=relevant_chunk_ids,
                relevant_sources=relevant_sources,
            )
        )
    return cases


def _load_v2_cases(payload: dict[object, object]) -> list[EvaluationCase]:
    schema_version = payload.get("schema_version")
    if not isinstance(schema_version, str) or schema_version not in (
        BENCHMARK_V2_SCHEMA_VERSIONS
    ):
        raise ValueError(
            f"Unsupported evaluation schema version: {schema_version!r}"
        )
    raw_categories = payload.get("categories")
    if not isinstance(raw_categories, list) or not raw_categories or not all(
        isinstance(value, str) and value.strip() for value in raw_categories
    ):
        raise ValueError("Benchmark v2 field 'categories' must be a nonempty list of strings")
    categories = tuple(value.strip() for value in raw_categories)
    if len(categories) != len(set(categories)):
        raise ValueError("Benchmark v2 field 'categories' contains duplicate values")
    unknown_categories = sorted(set(categories) - set(BENCHMARK_V2_CATEGORIES))
    if unknown_categories:
        raise ValueError(
            "Benchmark v2 contains invalid categories: " + ", ".join(unknown_categories)
        )

    raw_cases = payload.get("cases")
    if not isinstance(raw_cases, list) or not raw_cases:
        raise ValueError("Benchmark v2 field 'cases' must be a nonempty list")

    cases: list[EvaluationCase] = []
    seen_ids: set[str] = set()
    for index, item in enumerate(raw_cases):
        if not isinstance(item, dict):
            raise ValueError(f"evaluation case at index {index} must be an object")
        case_id = _required_non_empty_string(item, "id", index)
        question = _required_non_empty_string(item, "question", index)
        _check_duplicate_id(case_id, seen_ids)
        category = _required_non_empty_string(item, "category", index)
        if category not in categories or category not in BENCHMARK_V2_CATEGORIES:
            raise ValueError(
                f"evaluation case {case_id!r} has invalid category {category!r}"
            )
        difficulty = _required_non_empty_string(item, "difficulty", index)
        if difficulty not in VALID_DIFFICULTIES:
            raise ValueError(
                f"evaluation case {case_id!r} has invalid difficulty {difficulty!r}"
            )
        requires_graph = item.get("requires_graph")
        if not isinstance(requires_graph, bool):
            raise ValueError(
                f"evaluation case at index {index} field 'requires_graph' must be a boolean"
            )
        notes = _required_non_empty_string(item, "notes", index)

        relevant_values = _required_string_list(item, "relevant_documents", index)
        primary_values = _required_string_list(item, "primary_documents", index)
        supporting_values = _optional_string_list(item, "supporting_documents", index)
        chunk_ids = _optional_string_list(item, "relevant_chunks", index)
        for field, values in (
            ("relevant_documents", relevant_values),
            ("primary_documents", primary_values),
            ("supporting_documents", supporting_values),
            ("relevant_chunks", chunk_ids),
        ):
            _reject_duplicate_values(values, field, index, normalize_paths="documents" in field)

        relevant_sources = _normalized_sources(relevant_values, case_id)
        primary_sources = _normalized_sources(primary_values, case_id)
        supporting_sources = _normalized_sources(supporting_values, case_id)
        if not primary_sources:
            raise ValueError(
                f"benchmark case {case_id!r} must contain at least one primary document"
            )
        if relevant_sources != primary_sources | supporting_sources:
            raise ValueError(
                f"benchmark case {case_id!r} relevant_documents must equal the union "
                "of primary_documents and supporting_documents"
            )
        overlap = primary_sources & supporting_sources
        if overlap:
            raise ValueError(
                f"benchmark case {case_id!r} labels documents as both primary and "
                f"supporting: {', '.join(sorted(overlap))}"
            )
        for source_path in relevant_sources:
            if _PLACEHOLDER_PATH_RE.search(source_path):
                raise ValueError(
                    f"benchmark case {case_id!r} labels unresolved placeholder path "
                    f"{source_path!r}"
                )

        expected_hops = item.get("expected_hops")
        if expected_hops is not None and (
            isinstance(expected_hops, bool)
            or not isinstance(expected_hops, int)
            or expected_hops < 0
        ):
            raise ValueError(
                f"evaluation case at index {index} field 'expected_hops' must be a "
                "non-negative integer"
            )
        if "expected_fact" in item:
            _required_non_empty_string(item, "expected_fact", index)
        duplicate_justification = _optional_non_empty_string(
            item,
            "duplicate_relevance_justification",
            index,
        )

        cases.append(
            EvaluationCase(
                case_id=case_id,
                query=question,
                relevant_chunk_ids=frozenset(chunk_ids),
                relevant_sources=relevant_sources,
                category=category,
                requires_graph=requires_graph,
                difficulty=difficulty,
                primary_sources=primary_sources,
                supporting_sources=supporting_sources,
                notes=notes,
                benchmark_version="2",
                duplicate_relevance_justification=duplicate_justification,
            )
        )

    _validate_v2_collection(cases, categories)
    return cases


def _validate_v2_collection(
    cases: Sequence[EvaluationCase],
    declared_categories: Sequence[str],
) -> None:
    questions: dict[str, str] = {}
    for case in cases:
        normalized = _normalize_question(case.query)
        duplicate = questions.get(normalized)
        if duplicate is not None:
            raise ValueError(
                f"duplicate benchmark question in cases {duplicate!r} and {case.case_id!r}"
            )
        questions[normalized] = case.case_id

    category_counts = Counter(case.category for case in cases)
    unused_categories = [
        category for category in declared_categories if category_counts[category] == 0
    ]
    if unused_categories:
        raise ValueError(
            "Benchmark v2 declares unused categories: " + ", ".join(unused_categories)
        )
    single_case_categories = [
        category for category in declared_categories if category_counts[category] == 1
    ]
    if single_case_categories:
        raise ValueError(
            "Benchmark v2 categories must contain at least two cases: "
            + ", ".join(single_case_categories)
        )
    counts = [category_counts[category] for category in declared_categories]
    if max(counts) - min(counts) > 2:
        raise ValueError(
            "Benchmark v2 category distribution is unbalanced; category counts "
            "may differ by at most two"
        )

    for index, first in enumerate(cases):
        for second in cases[index + 1 :]:
            if first.relevant_sources != second.relevant_sources:
                continue
            similarity = SequenceMatcher(
                None,
                _normalize_question(first.query),
                _normalize_question(second.query),
            ).ratio()
            if similarity < 0.9:
                continue
            if (
                first.duplicate_relevance_justification
                or second.duplicate_relevance_justification
            ):
                continue
            raise ValueError(
                "near-duplicate benchmark questions share the same relevance set: "
                f"{first.case_id!r} and {second.case_id!r}"
            )


def _required_non_empty_string(
    value: Mapping[object, object],
    key: str,
    index: int,
) -> str:
    if key not in value:
        raise ValueError(f"evaluation case at index {index} is missing {key!r}")
    item = value[key]
    if not isinstance(item, str):
        raise ValueError(
            f"evaluation case at index {index} field {key!r} must be a string"
        )
    normalized = item.strip()
    if not normalized:
        raise ValueError(
            f"evaluation case at index {index} field {key!r} cannot be empty"
        )
    return normalized


def _optional_non_empty_string(
    value: Mapping[object, object],
    key: str,
    index: int,
) -> str | None:
    if key not in value:
        return None
    return _required_non_empty_string(value, key, index)


def _required_string_list(
    value: Mapping[object, object],
    key: str,
    index: int,
) -> list[str]:
    if key not in value:
        raise ValueError(f"evaluation case at index {index} is missing {key!r}")
    result = _optional_string_list(value, key, index)
    if not result:
        raise ValueError(
            f"evaluation case at index {index} field {key!r} cannot be empty"
        )
    return result


def _optional_string_list(
    value: Mapping[object, object],
    key: str,
    index: int,
) -> list[str]:
    item = value.get(key, [])
    if not isinstance(item, list) or not all(isinstance(entry, str) for entry in item):
        raise ValueError(
            f"evaluation case at index {index} field {key!r} must be a list of strings"
        )

    normalized: list[str] = []
    for entry_index, entry in enumerate(item):
        stripped = entry.strip()
        if not stripped:
            raise ValueError(
                f"evaluation case at index {index} field {key!r} "
                f"contains an empty value at index {entry_index}"
            )
        normalized.append(stripped)
    return normalized


def _check_duplicate_id(case_id: str, seen_ids: set[str]) -> None:
    if case_id in seen_ids:
        raise ValueError(f"duplicate evaluation case ID: {case_id}")
    seen_ids.add(case_id)


def _reject_duplicate_values(
    values: Sequence[str],
    field: str,
    index: int,
    *,
    normalize_paths: bool = False,
) -> None:
    comparable = (
        [normalize_source_path(value) for value in values]
        if normalize_paths
        else list(values)
    )
    if len(comparable) != len(set(comparable)):
        raise ValueError(
            f"evaluation case at index {index} field {field!r} contains duplicate values"
        )


def _normalized_sources(values: Sequence[str], case_id: str) -> frozenset[str]:
    normalized = frozenset(normalize_source_path(value) for value in values)
    if any(source in {"", "."} for source in normalized):
        raise ValueError(f"benchmark case {case_id!r} contains an empty document path")
    return normalized


def _normalize_question(value: str) -> str:
    return " ".join(value.casefold().split())


def _deduplicate_results_by_source(results: Sequence[object]) -> list[object]:
    unique: list[object] = []
    seen: set[str] = set()
    for result in results:
        source_path = normalize_source_path(str(result.chunk.source_path))
        if source_path in seen:
            continue
        seen.add(source_path)
        unique.append(result)
    return unique


def _document_coverage_at_5(
    unique_document_results: Sequence[object],
    case: EvaluationCase,
) -> float | None:
    if len(case.primary_sources) <= 1:
        return None
    returned = {
        normalize_source_path(str(result.chunk.source_path))
        for result in unique_document_results[:5]
    }
    return len(returned & case.primary_sources) / len(case.primary_sources)


def _metrics_from_ranks(
    ranks: Sequence[int | None],
) -> tuple[float, float, float, float]:
    if not ranks:
        return 0.0, 0.0, 0.0, 0.0

    count = len(ranks)
    return (
        sum(rank is not None and rank <= 1 for rank in ranks) / count,
        sum(rank is not None and rank <= 3 for rank in ranks) / count,
        sum(rank is not None and rank <= 5 for rank in ranks) / count,
        sum(0.0 if rank is None else 1.0 / rank for rank in ranks) / count,
    )


def _group_metrics(
    results: Sequence[QueryEvaluationResult],
    *,
    attribute: str,
    ordered_values: Sequence[object],
) -> tuple[GroupedEvaluationMetrics, ...]:
    grouped: list[GroupedEvaluationMetrics] = []
    for value in ordered_values:
        members = [result for result in results if getattr(result, attribute) == value]
        if not members:
            continue
        coverage_values = [
            result.document_coverage_at_5
            for result in members
            if result.document_coverage_at_5 is not None
        ]
        label = str(value).lower() if isinstance(value, bool) else str(value)
        grouped.append(
            GroupedEvaluationMetrics(
                group=label,
                number_of_cases=len(members),
                hit_at_1=sum(result.hit_at_1 for result in members) / len(members),
                hit_at_3=sum(result.hit_at_3 for result in members) / len(members),
                hit_at_5=sum(result.hit_at_5 for result in members) / len(members),
                mean_reciprocal_rank=sum(
                    result.reciprocal_rank for result in members
                )
                / len(members),
                coverage_case_count=len(coverage_values),
                document_coverage_at_5=(
                    sum(coverage_values) / len(coverage_values)
                    if coverage_values
                    else 0.0
                ),
            )
        )
    return tuple(grouped)


def _graph_diagnostics(retriever: Retriever) -> tuple[object, ...]:
    value = getattr(retriever, "graph_diagnostics", None)
    if value is None:
        value = getattr(retriever, "last_diagnostics", ())
    return tuple(value)
