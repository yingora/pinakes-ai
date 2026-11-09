"""Frozen-evidence local LLM generation benchmarking for Pinakes."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import platform
import re
import statistics
import subprocess
import tempfile
import threading
import time
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from json import JSONDecodeError
from pathlib import Path
from typing import Generic, Protocol, TypeVar

from pinakes.answering import extract_citation_labels, is_insufficient_evidence_answer
from pinakes.context import ContextBuilder, EvidenceContext, EvidenceSource
from pinakes.index_state import atomic_write_json
from pinakes.llm import (
    DEFAULT_OLLAMA_URL,
    ChatModel,
    ChatResponse,
    OllamaChatModel,
    OllamaClient,
    OllamaModelInfo,
)
from pinakes.models import Chunk
from pinakes.prompting import GroundedPromptBuilder
from pinakes.retrieval import Retriever
from pinakes.vector_store import SearchResult


ANSWER_CASE_SCHEMA_VERSION = "1"
FROZEN_EVIDENCE_SCHEMA_VERSION = "1"
GENERATION_BENCHMARK_SCHEMA_VERSION = "1"
GENERATION_PROMPT_VERSION = "2"

DEFAULT_GENERATION_MODELS = (
    "llama3.2:3b",
    "qwen3.5:4b",
    "gemma3:4b",
    "deepseek-r1:8b",
    "qwen3.5:9b",
    "mistral-nemo:12b",
)

ANSWER_CATEGORIES = (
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
VALID_DIFFICULTIES = ("easy", "medium", "hard")
HUMAN_SCORE_FIELDS = (
    "human_correctness",
    "human_completeness",
    "human_groundedness",
    "human_citation_correctness",
    "human_citation_completeness",
    "human_abstention",
    "human_notes",
)

_CITATION_CONTENT_RE = re.compile(r"\[([^\[\]\n]+)\]")
_SOURCE_PATH_CITATION_RE = re.compile(r"\[([^\[\]\n]+?\.md)\]", re.IGNORECASE)


class GenerationBenchmarkError(ValueError):
    """Raised when generation benchmark input or resume state is unsafe."""


@dataclass(frozen=True)
class ExpectedFactSupportAnnotation:
    """Human-reviewed dataset mapping from one scored fact to exact chunks."""

    expected_fact: str
    supporting_chunk_ids: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "expected_fact": self.expected_fact,
            "supporting_chunk_ids": list(self.supporting_chunk_ids),
        }


@dataclass(frozen=True)
class AnswerBenchmarkCase:
    """One semantically scored local-answer benchmark case."""

    case_id: str
    question: str
    category: str
    difficulty: str
    answerable: bool
    expected_facts: tuple[str, ...]
    expected_fact_support: tuple[ExpectedFactSupportAnnotation, ...]
    primary_evidence: tuple[str, ...]
    supporting_evidence: tuple[str, ...]
    expected_citations: tuple[str, ...]
    forbidden_or_unsupported_claims: tuple[str, ...]
    notes: str

    def to_dict(self) -> dict[str, object]:
        return {
            "id": self.case_id,
            "question": self.question,
            "category": self.category,
            "difficulty": self.difficulty,
            "answerable": self.answerable,
            "expected_facts": list(self.expected_facts),
            "expected_fact_support": [
                list(support.supporting_chunk_ids)
                for support in self.expected_fact_support
            ],
            "primary_evidence": list(self.primary_evidence),
            "supporting_evidence": list(self.supporting_evidence),
            "expected_citations": list(self.expected_citations),
            "forbidden_or_unsupported_claims": list(
                self.forbidden_or_unsupported_claims
            ),
            "notes": self.notes,
        }


@dataclass(frozen=True)
class FrozenEvidenceItem:
    """One exact ordered evidence block supplied to every generation model."""

    rank: int
    label: str
    chunk_id: str
    source_path: str
    title: str | None
    heading_path: tuple[str, ...]
    start_line: int
    end_line: int
    text: str
    retrieval_score: float | None
    text_truncated: bool
    selection_reason: str = "retrieval_top_k"
    provenance: dict[str, object] | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "rank": self.rank,
            "label": self.label,
            "chunk_id": self.chunk_id,
            "source_path": self.source_path,
            "title": self.title,
            "heading_path": list(self.heading_path),
            "start_line": self.start_line,
            "end_line": self.end_line,
            "text": self.text,
            "retrieval_score": self.retrieval_score,
            "text_truncated": self.text_truncated,
            "selection_reason": self.selection_reason,
            "provenance": self.provenance,
        }


@dataclass(frozen=True)
class FrozenExpectedFactSupport:
    """Auditable relation between one scored fact and frozen prompt blocks."""

    expected_fact: str
    evidence_labels: tuple[str, ...]
    chunk_ids: tuple[str, ...]
    source_paths: tuple[str, ...]
    audit_method: str = "human_reviewed_explicit_chunk_mapping"

    def to_dict(self) -> dict[str, object]:
        return {
            "expected_fact": self.expected_fact,
            "evidence_labels": list(self.evidence_labels),
            "chunk_ids": list(self.chunk_ids),
            "source_paths": list(self.source_paths),
            "audit_method": self.audit_method,
        }


@dataclass(frozen=True)
class FrozenEvidenceCase:
    """Question and exact prompt-ready evidence frozen after retrieval."""

    case_id: str
    question: str
    retrieval_mode: str
    retrieval_parameters: dict[str, object]
    evidence: tuple[FrozenEvidenceItem, ...]
    expected_fact_support: tuple[FrozenExpectedFactSupport, ...]
    rendered_context: str
    context_characters: int
    context_truncated: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "case_id": self.case_id,
            "question": self.question,
            "retrieval_mode": self.retrieval_mode,
            "retrieval_parameters": self.retrieval_parameters,
            "evidence": [item.to_dict() for item in self.evidence],
            "expected_fact_support": [
                support.to_dict() for support in self.expected_fact_support
            ],
            "rendered_context": self.rendered_context,
            "context_characters": self.context_characters,
            "context_truncated": self.context_truncated,
        }

    def evidence_context(self) -> EvidenceContext:
        sources = tuple(
            EvidenceSource(
                label=item.label,
                chunk_id=item.chunk_id,
                source_path=item.source_path,
                title=item.title,
                heading_path=item.heading_path,
                start_line=item.start_line,
                end_line=item.end_line,
                text=item.text,
                retrieval_score=(
                    item.retrieval_score
                    if item.retrieval_score is not None
                    else 0.0
                ),
                text_truncated=item.text_truncated,
            )
            for item in self.evidence
        )
        return EvidenceContext(
            sources=sources,
            rendered_text=self.rendered_context,
            total_characters=self.context_characters,
            truncated=self.context_truncated,
        )


@dataclass(frozen=True)
class FrozenEvidenceArtifact:
    """Versioned evidence snapshot that makes Stage B retrieval-free."""

    metadata: dict[str, object]
    cases: tuple[FrozenEvidenceCase, ...]
    artifact_fingerprint: str
    schema_version: str = FROZEN_EVIDENCE_SCHEMA_VERSION

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "metadata": self.metadata,
            "cases": [case.to_dict() for case in self.cases],
            "artifact_fingerprint": self.artifact_fingerprint,
        }


@dataclass(frozen=True)
class GenerationSettings:
    """One centralized generation and fixed-context fairness contract."""

    temperature: float = 0.0
    top_p: float = 0.9
    seed: int = 42
    num_predict: int = 512
    context_budget_chars: int = 12000
    keep_alive: str | None = None
    think: bool | None = False

    def __post_init__(self) -> None:
        if not math.isfinite(self.temperature) or self.temperature < 0:
            raise ValueError("temperature cannot be negative")
        if not math.isfinite(self.top_p) or not 0 < self.top_p <= 1:
            raise ValueError("top_p must be greater than zero and at most one")
        if not isinstance(self.seed, int) or isinstance(self.seed, bool):
            raise ValueError("seed must be an integer")
        if (
            not isinstance(self.num_predict, int)
            or isinstance(self.num_predict, bool)
            or self.num_predict <= 0
        ):
            raise ValueError("num_predict must be greater than zero")
        if self.context_budget_chars <= 0:
            raise ValueError("context_budget_chars must be greater than zero")
        if self.keep_alive is not None and not self.keep_alive.strip():
            raise ValueError("keep_alive cannot be empty")
        if self.think is not None and not isinstance(self.think, bool):
            raise ValueError("think must be a boolean or null")

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class GenerationBenchmarkConfig:
    """Paths and fixed settings for a resumable generation-only run."""

    cases_path: Path
    frozen_evidence_path: Path
    output_dir: Path
    models: tuple[str, ...] = DEFAULT_GENERATION_MODELS
    settings: GenerationSettings = GenerationSettings()
    resume: bool = False
    ollama_url: str = DEFAULT_OLLAMA_URL
    timeout_seconds: float = 300.0

    def __post_init__(self) -> None:
        if not self.models or any(not model.strip() for model in self.models):
            raise ValueError("models must contain non-empty Ollama names")
        if len(self.models) != len(set(self.models)):
            raise ValueError("models cannot contain duplicates")
        slugs = [model_filename_slug(model) for model in self.models]
        if len(slugs) != len(set(slugs)):
            raise ValueError(
                "model names must produce distinct filesystem-safe result names"
            )
        if not self.ollama_url.strip():
            raise ValueError("ollama_url cannot be empty")
        if not math.isfinite(self.timeout_seconds) or self.timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be greater than zero")


@dataclass(frozen=True)
class CitationMetrics:
    """Mechanical citation validity without claiming semantic support."""

    parsed_labels: tuple[str, ...]
    valid_labels: tuple[str, ...]
    invalid_labels: tuple[str, ...]
    valid_source_paths: tuple[str, ...]
    invalid_source_paths: tuple[str, ...]
    malformed_markers: tuple[str, ...]

    @property
    def fabricated_citation_count(self) -> int:
        return len(self.invalid_labels) + len(self.invalid_source_paths)

    @property
    def valid_citation_count(self) -> int:
        return len(self.valid_labels) + len(self.valid_source_paths)

    def to_dict(self) -> dict[str, object]:
        recognized = self.valid_citation_count + self.fabricated_citation_count
        return {
            **asdict(self),
            "valid_citation_count": self.valid_citation_count,
            "invalid_citation_count": self.fabricated_citation_count,
            "fabricated_citation_count": self.fabricated_citation_count,
            "fabricated_citation_rate": (
                self.fabricated_citation_count / recognized if recognized else None
            ),
            "semantic_support_requires_human_review": True,
        }


@dataclass(frozen=True)
class AbstentionIndicators:
    """Conservative mechanical signals; never a semantic human score."""

    applicable: bool
    insufficiency_language_detected: bool
    flagged_unsupported_claims: tuple[str, ...]
    classification: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class ResourceSnapshot:
    system_ram_used_bytes: int | None
    process_rss_bytes: int | None
    nvidia_vram_used_bytes: int | None


@dataclass(frozen=True)
class ResourceMeasurement:
    """Best-effort sampled host/process RAM and total NVIDIA VRAM."""

    baseline: ResourceSnapshot
    observed_max: ResourceSnapshot
    samples: int
    interval_seconds: float
    ram_method: str
    vram_method: str | None

    def to_dict(self) -> dict[str, object]:
        payload = asdict(self)
        payload["system_ram_delta_bytes"] = _optional_delta(
            self.observed_max.system_ram_used_bytes,
            self.baseline.system_ram_used_bytes,
        )
        payload["process_rss_delta_bytes"] = _optional_delta(
            self.observed_max.process_rss_bytes,
            self.baseline.process_rss_bytes,
        )
        payload["nvidia_vram_delta_bytes"] = _optional_delta(
            self.observed_max.nvidia_vram_used_bytes,
            self.baseline.nvidia_vram_used_bytes,
        )
        payload["measurement_note"] = (
            "VRAM is sampled total GPU memory usage during an isolated model run; "
            "it is not guaranteed to be an exact model-exclusive peak. RAM values "
            "are also sampled observed maxima."
        )
        return payload


T = TypeVar("T")


@dataclass(frozen=True)
class MeasuredCall(Generic[T]):
    value: T
    wall_seconds: float
    resources: ResourceMeasurement


class ResourceMeasurer(Protocol):
    def measure(self, operation: Callable[[], T]) -> MeasuredCall[T]: ...


class OllamaMetadataProvider(Protocol):
    def list_models(self) -> tuple[OllamaModelInfo, ...]: ...
    def show_model(self, model_name: str) -> dict[str, object]: ...
    def version(self) -> str | None: ...
    def unload_model(self, model_name: str) -> dict[str, object]: ...
    def list_running_models(self) -> tuple[str, ...]: ...


class EvidenceFreezer:
    """Stage A: retrieve once and persist exact generation contexts."""

    def __init__(
        self,
        retriever: Retriever,
        context_builder: ContextBuilder,
        *,
        retrieval_mode: str,
        retrieval_parameters: Mapping[str, object],
        top_k: int,
        audit_chunks: Sequence[Chunk] = (),
    ) -> None:
        if not retrieval_mode.strip():
            raise ValueError("retrieval_mode cannot be empty")
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero")
        self._retriever = retriever
        self._context_builder = context_builder
        self.retrieval_mode = retrieval_mode
        self.retrieval_parameters = dict(retrieval_parameters)
        self.top_k = top_k
        self._audit_chunks = {chunk.chunk_id: chunk for chunk in audit_chunks}

    def freeze(
        self,
        cases: Sequence[AnswerBenchmarkCase],
        *,
        metadata: Mapping[str, object],
    ) -> FrozenEvidenceArtifact:
        frozen_cases: list[FrozenEvidenceCase] = []
        for case in cases:
            results = list(self._retriever.search(case.question, top_k=self.top_k))
            retrieved_ids = {result.chunk.chunk_id for result in results}
            required_ids = tuple(
                dict.fromkeys(
                    chunk_id
                    for support in case.expected_fact_support
                    for chunk_id in support.supporting_chunk_ids
                )
            )
            supplement_ids = tuple(
                chunk_id for chunk_id in required_ids if chunk_id not in retrieved_ids
            )
            for chunk_id in supplement_ids:
                chunk = self._audit_chunks.get(chunk_id)
                if chunk is None:
                    raise GenerationBenchmarkError(
                        f"Case {case.case_id} requires audited supporting chunk "
                        f"{chunk_id}, but it was neither retrieved nor supplied to "
                        "the evidence freezer"
                    )
                results.append(SearchResult(chunk=chunk, score=0.0))
            context = self._context_builder.build(results)
            diagnostics = {
                str(getattr(item, "chunk_id")): asdict(item)
                for item in getattr(self._retriever, "graph_diagnostics", ())
                if getattr(item, "chunk_id", None) is not None
            }
            evidence = tuple(
                FrozenEvidenceItem(
                    rank=rank,
                    label=source.label,
                    chunk_id=source.chunk_id,
                    source_path=source.source_path,
                    title=source.title,
                    heading_path=source.heading_path,
                    start_line=source.start_line,
                    end_line=source.end_line,
                    text=source.text,
                    retrieval_score=(
                        None
                        if source.chunk_id in supplement_ids
                        else source.retrieval_score
                    ),
                    text_truncated=source.text_truncated,
                    selection_reason=(
                        "expected_fact_audit_supplement"
                        if source.chunk_id in supplement_ids
                        else "retrieval_top_k"
                    ),
                    provenance=diagnostics.get(source.chunk_id),
                )
                for rank, source in enumerate(context.sources, start=1)
            )
            evidence_by_chunk = {item.chunk_id: item for item in evidence}
            expected_fact_support = tuple(
                FrozenExpectedFactSupport(
                    expected_fact=support.expected_fact,
                    evidence_labels=tuple(
                        evidence_by_chunk[chunk_id].label
                        for chunk_id in support.supporting_chunk_ids
                        if chunk_id in evidence_by_chunk
                    ),
                    chunk_ids=tuple(
                        chunk_id
                        for chunk_id in support.supporting_chunk_ids
                        if chunk_id in evidence_by_chunk
                    ),
                    source_paths=tuple(
                        dict.fromkeys(
                            evidence_by_chunk[chunk_id].source_path
                            for chunk_id in support.supporting_chunk_ids
                            if chunk_id in evidence_by_chunk
                        )
                    ),
                )
                for support in case.expected_fact_support
            )
            frozen_cases.append(
                FrozenEvidenceCase(
                    case_id=case.case_id,
                    question=case.question,
                    retrieval_mode=self.retrieval_mode,
                    retrieval_parameters=dict(self.retrieval_parameters),
                    evidence=evidence,
                    expected_fact_support=expected_fact_support,
                    rendered_context=context.rendered_text,
                    context_characters=context.total_characters,
                    context_truncated=context.truncated,
                )
            )
        prepared_metadata = dict(metadata)
        prepared_metadata.setdefault("created_at", utc_timestamp())
        prepared_metadata["generation_prompt_version"] = GENERATION_PROMPT_VERSION
        prepared_metadata["retrieval_mode"] = self.retrieval_mode
        prepared_metadata["retrieval_parameters"] = dict(self.retrieval_parameters)
        prepared_metadata["top_k"] = self.top_k
        total_expected_facts = sum(len(case.expected_facts) for case in cases)
        supported_expected_facts = sum(
            1
            for frozen_case in frozen_cases
            for support in frozen_case.expected_fact_support
            if support.chunk_ids
        )
        prepared_metadata["evidence_sufficiency_audit"] = {
            "audit_version": "1",
            "method": "human-reviewed explicit expected-fact-to-chunk mapping",
            "lexical_inference_used": False,
            "answerable_cases": sum(case.answerable for case in cases),
            "total_expected_facts": total_expected_facts,
            "supported_expected_facts": supported_expected_facts,
            "support_coverage": (
                supported_expected_facts / total_expected_facts
                if total_expected_facts
                else 1.0
            ),
        }
        fingerprint = frozen_evidence_fingerprint(prepared_metadata, frozen_cases)
        artifact = FrozenEvidenceArtifact(
            metadata=prepared_metadata,
            cases=tuple(frozen_cases),
            artifact_fingerprint=fingerprint,
        )
        validate_frozen_evidence_sufficiency(cases, artifact)
        return artifact


def load_answer_cases(path: Path | str) -> tuple[AnswerBenchmarkCase, ...]:
    """Strictly validate the versioned answer benchmark dataset."""

    input_path = Path(path).expanduser()
    payload = _read_json_object(input_path, "Answer benchmark")
    if payload.get("schema_version") != ANSWER_CASE_SCHEMA_VERSION:
        raise GenerationBenchmarkError(
            "Unsupported answer benchmark schema version: "
            f"{payload.get('schema_version')!r}"
        )
    declared_categories = payload.get("categories")
    if not isinstance(declared_categories, list) or not all(
        isinstance(value, str) for value in declared_categories
    ):
        raise GenerationBenchmarkError(
            "Answer benchmark field 'categories' must be a list of strings"
        )
    unknown_categories = set(declared_categories) - set(ANSWER_CATEGORIES)
    if unknown_categories:
        raise GenerationBenchmarkError(
            "Unknown answer benchmark categories: "
            + ", ".join(sorted(unknown_categories))
        )
    raw_cases = payload.get("cases")
    if not isinstance(raw_cases, list) or not raw_cases:
        raise GenerationBenchmarkError(
            "Answer benchmark field 'cases' must be a non-empty list"
        )
    cases: list[AnswerBenchmarkCase] = []
    seen_ids: set[str] = set()
    for index, raw_case in enumerate(raw_cases):
        case = _answer_case(raw_case, index)
        if case.case_id in seen_ids:
            raise GenerationBenchmarkError(
                f"Duplicate answer benchmark case ID: {case.case_id}"
            )
        seen_ids.add(case.case_id)
        if case.category not in declared_categories:
            raise GenerationBenchmarkError(
                f"Case {case.case_id} uses undeclared category {case.category!r}"
            )
        cases.append(case)
    return tuple(cases)


def validate_answer_case_evidence(
    cases: Sequence[AnswerBenchmarkCase],
    chunks: Sequence[Chunk],
) -> None:
    """Reject dataset document references absent from the canonical snapshot."""

    known_paths = {chunk.source_path for chunk in chunks}
    chunks_by_id = {chunk.chunk_id: chunk for chunk in chunks}
    missing: list[str] = []
    for case in cases:
        for source_path in (
            *case.primary_evidence,
            *case.supporting_evidence,
            *case.expected_citations,
        ):
            if source_path not in known_paths:
                missing.append(f"{case.case_id}: {source_path}")
        declared_paths = set((*case.primary_evidence, *case.supporting_evidence))
        for support in case.expected_fact_support:
            for chunk_id in support.supporting_chunk_ids:
                chunk = chunks_by_id.get(chunk_id)
                if chunk is None:
                    missing.append(f"{case.case_id}: {chunk_id}")
                elif chunk.source_path not in declared_paths:
                    missing.append(
                        f"{case.case_id}: support chunk {chunk_id} comes from "
                        f"undeclared evidence {chunk.source_path}"
                    )
    if missing:
        raise GenerationBenchmarkError(
            "Answer benchmark references documents absent from chunks.json: "
            + "; ".join(missing)
        )


def validate_frozen_evidence_sufficiency(
    cases: Sequence[AnswerBenchmarkCase],
    artifact: FrozenEvidenceArtifact,
) -> dict[str, object]:
    """Validate explicit human audit mappings without inferring semantic support."""

    frozen_by_id = {case.case_id: case for case in artifact.cases}
    total_expected_facts = 0
    supported_expected_facts = 0
    deficiencies: list[str] = []
    for case in cases:
        frozen = frozen_by_id.get(case.case_id)
        if frozen is None:
            deficiencies.append(f"{case.case_id}: frozen case is missing")
            continue
        if not case.answerable:
            if frozen.expected_fact_support:
                deficiencies.append(
                    f"{case.case_id}: unanswerable case has fact-support annotations"
                )
            continue
        total_expected_facts += len(case.expected_facts)
        frozen_support = {
            support.expected_fact: support for support in frozen.expected_fact_support
        }
        if len(frozen_support) != len(frozen.expected_fact_support):
            deficiencies.append(
                f"{case.case_id}: duplicate frozen expected-fact annotations"
            )
        evidence_by_label = {item.label: item for item in frozen.evidence}
        dataset_support = {
            support.expected_fact: support for support in case.expected_fact_support
        }
        for expected_fact in case.expected_facts:
            declared = dataset_support.get(expected_fact)
            audited = frozen_support.get(expected_fact)
            if declared is None or audited is None:
                deficiencies.append(
                    f"{case.case_id}: expected fact lacks an explicit audit mapping: "
                    f"{expected_fact}"
                )
                continue
            if audited.chunk_ids != declared.supporting_chunk_ids:
                deficiencies.append(
                    f"{case.case_id}: frozen chunk mapping differs from the "
                    f"human-reviewed dataset mapping for fact: {expected_fact}"
                )
                continue
            referenced: list[FrozenEvidenceItem] = []
            for label, chunk_id in zip(
                audited.evidence_labels,
                audited.chunk_ids,
                strict=True,
            ):
                item = evidence_by_label.get(label)
                if item is None or item.chunk_id != chunk_id:
                    deficiencies.append(
                        f"{case.case_id}: audit reference {label}/{chunk_id} is not "
                        "an exact frozen evidence block"
                    )
                    break
                referenced.append(item)
            else:
                source_paths = tuple(
                    dict.fromkeys(item.source_path for item in referenced)
                )
                if source_paths != audited.source_paths:
                    deficiencies.append(
                        f"{case.case_id}: audited source paths do not match the "
                        f"referenced frozen blocks for fact: {expected_fact}"
                    )
                    continue
                supported_expected_facts += 1

    audit = artifact.metadata.get("evidence_sufficiency_audit")
    if not isinstance(audit, dict):
        deficiencies.append("artifact: evidence_sufficiency_audit metadata is missing")
    else:
        expected_metadata = {
            "audit_version": "1",
            "method": "human-reviewed explicit expected-fact-to-chunk mapping",
            "lexical_inference_used": False,
            "answerable_cases": sum(case.answerable for case in cases),
            "total_expected_facts": total_expected_facts,
            "supported_expected_facts": supported_expected_facts,
            "support_coverage": (
                supported_expected_facts / total_expected_facts
                if total_expected_facts
                else 1.0
            ),
        }
        if audit != expected_metadata:
            deficiencies.append(
                "artifact: evidence_sufficiency_audit metadata does not match "
                "the validated fact mappings"
            )
    if deficiencies:
        raise GenerationBenchmarkError(
            "Frozen evidence sufficiency audit failed: " + "; ".join(deficiencies)
        )
    return dict(audit)


def answer_cases_fingerprint(cases: Sequence[AnswerBenchmarkCase]) -> str:
    return canonical_fingerprint([case.to_dict() for case in cases])


def save_frozen_evidence(
    artifact: FrozenEvidenceArtifact,
    path: Path | str,
) -> None:
    atomic_write_json(path, artifact.to_dict())


def load_frozen_evidence(path: Path | str) -> FrozenEvidenceArtifact:
    input_path = Path(path).expanduser()
    payload = _read_json_object(input_path, "Frozen evidence")
    if payload.get("schema_version") != FROZEN_EVIDENCE_SCHEMA_VERSION:
        raise GenerationBenchmarkError(
            "Unsupported frozen evidence schema version: "
            f"{payload.get('schema_version')!r}"
        )
    metadata = payload.get("metadata")
    if not isinstance(metadata, dict):
        raise GenerationBenchmarkError("Frozen evidence metadata must be an object")
    raw_cases = payload.get("cases")
    if not isinstance(raw_cases, list):
        raise GenerationBenchmarkError("Frozen evidence cases must be a list")
    cases = tuple(_frozen_case(value, index) for index, value in enumerate(raw_cases))
    if len({case.case_id for case in cases}) != len(cases):
        raise GenerationBenchmarkError("Frozen evidence contains duplicate case IDs")
    stored_fingerprint = payload.get("artifact_fingerprint")
    if not isinstance(stored_fingerprint, str) or not stored_fingerprint:
        raise GenerationBenchmarkError(
            "Frozen evidence artifact fingerprint must be a non-empty string"
        )
    expected = frozen_evidence_fingerprint(metadata, cases)
    if stored_fingerprint != expected:
        raise GenerationBenchmarkError(
            "Frozen evidence artifact fingerprint is invalid; the file may be corrupt"
        )
    return FrozenEvidenceArtifact(
        metadata=dict(metadata),
        cases=cases,
        artifact_fingerprint=stored_fingerprint,
    )


def frozen_evidence_fingerprint(
    metadata: Mapping[str, object],
    cases: Sequence[FrozenEvidenceCase],
) -> str:
    stable_metadata = {
        key: value
        for key, value in metadata.items()
        if key
        not in {
            "created_at",
            "artifact_fingerprint",
            "answer_cases_file",
            "chunks_file",
            "graph_file",
        }
    }
    return canonical_fingerprint(
        {
            "schema_version": FROZEN_EVIDENCE_SCHEMA_VERSION,
            "metadata": stable_metadata,
            "cases": [case.to_dict() for case in cases],
        }
    )


def analyze_citations(
    answer: str,
    evidence: Sequence[FrozenEvidenceItem],
) -> CitationMetrics:
    """Check citation labels and source paths mechanically, not semantically."""

    parsed_labels = extract_citation_labels(answer)
    available_labels = {item.label for item in evidence}
    available_paths = {_normalize_source_path(item.source_path) for item in evidence}
    valid_labels = tuple(label for label in parsed_labels if label in available_labels)
    invalid_labels = tuple(label for label in parsed_labels if label not in available_labels)
    raw_paths = tuple(
        dict.fromkeys(match.strip() for match in _SOURCE_PATH_CITATION_RE.findall(answer))
    )
    valid_paths = tuple(
        value
        for value in raw_paths
        if _normalize_source_path(value) in available_paths
    )
    invalid_paths = tuple(value for value in raw_paths if value not in valid_paths)
    malformed: list[str] = []
    for content in _CITATION_CONTENT_RE.findall(answer):
        marker = f"[{content}]"
        if marker in {f"[{label}]" for label in parsed_labels}:
            continue
        if content in raw_paths:
            continue
        if content.strip().casefold().startswith("s"):
            malformed.append(marker)
    return CitationMetrics(
        parsed_labels=parsed_labels,
        valid_labels=valid_labels,
        invalid_labels=invalid_labels,
        valid_source_paths=valid_paths,
        invalid_source_paths=invalid_paths,
        malformed_markers=tuple(dict.fromkeys(malformed)),
    )


def analyze_abstention(
    answer: str,
    case: AnswerBenchmarkCase,
) -> AbstentionIndicators:
    """Return conservative insufficiency and explicitly flagged-claim signals."""

    if case.answerable:
        return AbstentionIndicators(False, False, (), "not_applicable")
    insufficiency = is_insufficient_evidence_answer(answer)
    normalized_answer = _normalized_text(answer)
    flagged = tuple(
        claim
        for claim in case.forbidden_or_unsupported_claims
        if _normalized_text(claim) in normalized_answer
    )
    if insufficiency and not flagged:
        classification = "clear_insufficiency_statement"
    elif insufficiency and flagged:
        classification = "hedged_with_flagged_unsupported_claim"
    elif flagged:
        classification = "flagged_unsupported_answer"
    else:
        classification = "manual_review_required"
    return AbstentionIndicators(True, insufficiency, flagged, classification)


def calculate_generation_tokens_per_second(response: ChatResponse) -> float | None:
    if (
        response.eval_count is None
        or response.eval_duration is None
        or response.eval_duration <= 0
    ):
        return None
    return response.eval_count / (response.eval_duration / 1_000_000_000.0)


def canonical_fingerprint(payload: object) -> str:
    serialized = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class CaseGenerationResult:
    """One model response with separated automatic and resource metrics."""

    case_id: str
    status: str
    answer: str
    response_model: str
    prompt_fingerprint: str
    automatic_metrics: dict[str, object]
    ollama_metrics: dict[str, object]
    resources: dict[str, object]
    thinking: dict[str, object]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


class ResourceMonitor:
    """Sample local memory during one blocking Ollama request."""

    def __init__(
        self,
        *,
        interval_seconds: float = 0.1,
        host_probe: Callable[[], tuple[int | None, int | None]] | None = None,
        vram_probe: Callable[[], int | None] | None = None,
        ram_method: str | None = None,
        vram_method: str | None = None,
    ) -> None:
        if interval_seconds <= 0:
            raise ValueError("interval_seconds must be greater than zero")
        self.interval_seconds = interval_seconds
        self._host_probe = host_probe or _host_memory_sample
        self._vram_probe = vram_probe or _nvidia_vram_sample
        self.ram_method = ram_method or _host_memory_method()
        self.vram_method = vram_method or "nvidia-smi sampled total device memory"

    def measure(self, operation: Callable[[], T]) -> MeasuredCall[T]:
        samples: list[ResourceSnapshot] = [self._sample()]
        stop = threading.Event()

        def sample_until_stopped() -> None:
            while not stop.wait(self.interval_seconds):
                samples.append(self._sample())

        sampler = threading.Thread(
            target=sample_until_stopped,
            name="pinakes-resource-sampler",
            daemon=True,
        )
        sampler.start()
        started = time.perf_counter()
        try:
            value = operation()
        finally:
            elapsed = time.perf_counter() - started
            stop.set()
            sampler.join(timeout=max(1.0, self.interval_seconds * 2))
            samples.append(self._sample())
        baseline = samples[0]
        measurement = ResourceMeasurement(
            baseline=baseline,
            observed_max=ResourceSnapshot(
                system_ram_used_bytes=_maximum_optional(
                    sample.system_ram_used_bytes for sample in samples
                ),
                process_rss_bytes=_maximum_optional(
                    sample.process_rss_bytes for sample in samples
                ),
                nvidia_vram_used_bytes=_maximum_optional(
                    sample.nvidia_vram_used_bytes for sample in samples
                ),
            ),
            samples=len(samples),
            interval_seconds=self.interval_seconds,
            ram_method=self.ram_method,
            vram_method=(
                self.vram_method
                if any(sample.nvidia_vram_used_bytes is not None for sample in samples)
                else None
            ),
        )
        return MeasuredCall(value, elapsed, measurement)

    def _sample(self) -> ResourceSnapshot:
        try:
            system_used, process_rss = self._host_probe()
        except Exception:
            system_used, process_rss = None, None
        try:
            vram_used = self._vram_probe()
        except Exception:
            vram_used = None
        return ResourceSnapshot(system_used, process_rss, vram_used)


ModelFactory = Callable[[str, GenerationSettings], ChatModel]


class GenerationBenchmarkRunner:
    """Stage B: compare local models using only a frozen evidence artifact."""

    def __init__(
        self,
        config: GenerationBenchmarkConfig,
        *,
        ollama_client: OllamaMetadataProvider | None = None,
        model_factory: ModelFactory | None = None,
        resource_monitor: ResourceMeasurer | None = None,
    ) -> None:
        self.config = config
        self._ollama_client = ollama_client or OllamaClient(
            base_url=config.ollama_url,
            timeout_seconds=min(config.timeout_seconds, 30.0),
        )
        self._model_factory = model_factory or self._default_model_factory
        self._resource_monitor = resource_monitor or ResourceMonitor()

    def run(self) -> dict[str, object]:
        """Run or resume every model/case, checkpointing each completed case."""

        cases = load_answer_cases(self.config.cases_path)
        artifact = load_frozen_evidence(self.config.frozen_evidence_path)
        _validate_frozen_cases(cases, artifact)
        declared_budget = artifact.metadata.get("context_budget_chars")
        if (
            declared_budget is not None
            and declared_budget != self.config.settings.context_budget_chars
        ):
            raise GenerationBenchmarkError(
                "Frozen evidence context budget does not match generation settings"
            )

        cases_fingerprint = answer_cases_fingerprint(cases)
        run_fingerprint = canonical_fingerprint(
            {
                "schema_version": GENERATION_BENCHMARK_SCHEMA_VERSION,
                "answer_cases_fingerprint": cases_fingerprint,
                "frozen_evidence_fingerprint": artifact.artifact_fingerprint,
                "generation_prompt_version": GENERATION_PROMPT_VERSION,
                "generation_settings": self.config.settings.to_dict(),
                "models": list(self.config.models),
            }
        )
        output_dir = self.config.output_dir.expanduser()
        models_dir = output_dir / "models"
        run_metadata_path = output_dir / "run_metadata.json"
        models_dir.mkdir(parents=True, exist_ok=True)
        run_metadata = self._load_or_initialize_run_metadata(
            run_metadata_path,
            run_fingerprint=run_fingerprint,
            cases_fingerprint=cases_fingerprint,
            artifact=artifact,
        )

        installed_models = self._ollama_client.list_models()
        try:
            ollama_version = self._ollama_client.version()
        except Exception as exc:
            ollama_version = None
            run_metadata["ollama_version_error"] = str(exc)
        run_metadata["ollama_version"] = ollama_version
        run_metadata["installed_models"] = [asdict(model) for model in installed_models]
        run_metadata["updated_at"] = utc_timestamp()
        atomic_write_json(run_metadata_path, run_metadata)

        model_payloads: dict[str, dict[str, object]] = {}
        for requested_model in self.config.models:
            model_path = models_dir / f"{model_filename_slug(requested_model)}.json"
            model_fingerprint = canonical_fingerprint(
                {"run_fingerprint": run_fingerprint, "model": requested_model}
            )
            payload = self._load_or_initialize_model(
                model_path,
                requested_model=requested_model,
                model_fingerprint=model_fingerprint,
            )
            if self.config.resume and payload.get("status") == "completed":
                model_payloads[requested_model] = payload
                continue
            info = _find_installed_model(requested_model, installed_models)
            if info is None:
                payload.update(
                    {
                        "status": "missing",
                        "missing_model": True,
                        "message": (
                            f"Model {requested_model} is not installed locally.\n\n"
                            f"Install it manually with:\n\nollama pull {requested_model}"
                        ),
                        "model_isolation": {
                            "unload_requested": False,
                            "unload_request_succeeded": False,
                            "unload_status": "not_applicable_model_missing",
                            "cleanup_error": None,
                        },
                        "cases": {
                            case.case_id: {
                                "case_id": case.case_id,
                                "status": "skipped",
                                "reason": "model_not_installed",
                            }
                            for case in cases
                        },
                    }
                )
                self._checkpoint_model(model_path, payload)
                model_payloads[requested_model] = payload
                continue

            payload["model_identity"] = _model_identity_payload(
                requested_model,
                info,
                self._safe_show_model(requested_model),
            )
            payload["reasoning_oriented_special_candidate"] = (
                requested_model.casefold().startswith("deepseek-r1")
            )
            payload["thinking_configuration"] = {
                "requested": self.config.settings.think,
                "support_is_observed_per_case": True,
                "reasoning_content_stored": False,
            }
            payload["model_isolation"] = {
                "unload_requested": False,
                "unload_status": "pending",
                "mechanism": "Ollama POST /api/generate with keep_alive=0",
                "confirmation": "Ollama GET /api/ps best effort",
            }
            payload["status"] = "running"
            self._checkpoint_model(model_path, payload)
            try:
                try:
                    model = self._model_factory(
                        requested_model,
                        self.config.settings,
                    )
                except Exception as exc:
                    payload["status"] = "failed"
                    payload["failure"] = _failure_payload(
                        "model_initialization",
                        exc,
                    )
                    _fill_unrun_cases(
                        payload,
                        cases,
                        "model_initialization_failed",
                    )
                else:
                    raw_case_payloads = payload.setdefault("cases", {})
                    if not isinstance(raw_case_payloads, dict):
                        raise GenerationBenchmarkError(
                            f"Model checkpoint for {requested_model} has invalid cases"
                        )
                    frozen_by_id = {case.case_id: case for case in artifact.cases}
                    request_sequence = 0
                    for case in cases:
                        previous = raw_case_payloads.get(case.case_id)
                        if (
                            self.config.resume
                            and isinstance(previous, dict)
                            and previous.get("status") == "completed"
                        ):
                            continue
                        try:
                            request_sequence += 1
                            result = self._run_case(
                                model,
                                case,
                                frozen_by_id[case.case_id],
                                request_sequence=request_sequence,
                            )
                            raw_case_payloads[case.case_id] = result.to_dict()
                        except Exception as exc:
                            raw_case_payloads[case.case_id] = {
                                "case_id": case.case_id,
                                "status": "failed",
                                "failure": _failure_payload("generation", exc),
                                "thinking": {
                                    "requested": self.config.settings.think,
                                    "request_status": "failed_or_support_unknown",
                                    "reasoning_content_stored": False,
                                },
                            }
                        self._checkpoint_model(model_path, payload)

                    payload["aggregate"] = aggregate_model_results(
                        raw_case_payloads
                    )
                    statuses = [
                        value.get("status")
                        for value in raw_case_payloads.values()
                        if isinstance(value, dict)
                    ]
                    payload["status"] = (
                        "completed"
                        if statuses
                        and all(status == "completed" for status in statuses)
                        else "completed_with_failures"
                    )
                    payload["completed_at"] = utc_timestamp()
            finally:
                payload["model_isolation"] = self._unload_model(requested_model)
                self._checkpoint_model(model_path, payload)
            model_payloads[requested_model] = payload

        worksheet_path = output_dir / "human_evaluation.csv"
        rows = write_human_evaluation_worksheet(
            worksheet_path,
            cases=cases,
            artifact=artifact,
            models=self.config.models,
            model_payloads=model_payloads,
        )
        summary = build_generation_summary(
            model_payloads,
            human_rows=rows,
            run_fingerprint=run_fingerprint,
        )
        atomic_write_json(output_dir / "summary.json", summary)
        run_metadata["status"] = summary["status"]
        run_metadata["updated_at"] = utc_timestamp()
        atomic_write_json(run_metadata_path, run_metadata)
        return summary

    def _run_case(
        self,
        model: ChatModel,
        case: AnswerBenchmarkCase,
        frozen: FrozenEvidenceCase,
        *,
        request_sequence: int,
    ) -> CaseGenerationResult:
        messages = GroundedPromptBuilder().build(
            case.question,
            frozen.evidence_context(),
        )
        prompt_payload = [asdict(message) for message in messages]
        measured = self._resource_monitor.measure(lambda: model.chat(messages))
        response = measured.value
        citations = analyze_citations(response.content, frozen.evidence)
        abstention = analyze_abstention(response.content, case)
        automatic_metrics = {
            "response_characters": len(response.content),
            "response_words": len(response.content.split()),
            "citation": citations.to_dict(),
            "abstention": abstention.to_dict(),
        }
        ollama_metrics = {
            "request_sequence_in_process": request_sequence,
            "cold_start_candidate": request_sequence == 1,
            "wall_latency_seconds": measured.wall_seconds,
            "total_duration_ns": response.total_duration,
            "total_latency_seconds": _nanoseconds_to_seconds(response.total_duration),
            "load_duration_ns": response.load_duration,
            "load_seconds": _nanoseconds_to_seconds(response.load_duration),
            "prompt_eval_count": response.prompt_eval_count,
            "prompt_eval_duration_ns": response.prompt_eval_duration,
            "prompt_eval_seconds": _nanoseconds_to_seconds(
                response.prompt_eval_duration
            ),
            "eval_count": response.eval_count,
            "eval_duration_ns": response.eval_duration,
            "generation_seconds": _nanoseconds_to_seconds(response.eval_duration),
            "generation_tokens_per_second": calculate_generation_tokens_per_second(
                response
            ),
            "done_reason": response.done_reason,
            "created_at": response.created_at,
        }
        return CaseGenerationResult(
            case_id=case.case_id,
            status="completed",
            answer=response.content.strip(),
            response_model=response.model_name,
            prompt_fingerprint=canonical_fingerprint(prompt_payload),
            automatic_metrics=automatic_metrics,
            ollama_metrics=ollama_metrics,
            resources=measured.resources.to_dict(),
            thinking={
                "requested": self.config.settings.think,
                "request_status": "accepted",
                "thinking_output_present": response.thinking_output_present,
                "reasoning_content_stored": False,
            },
        )

    def _default_model_factory(
        self,
        model_name: str,
        settings: GenerationSettings,
    ) -> ChatModel:
        return OllamaChatModel(
            model_name,
            base_url=self.config.ollama_url,
            timeout_seconds=self.config.timeout_seconds,
            temperature=settings.temperature,
            top_p=settings.top_p,
            seed=settings.seed,
            num_predict=settings.num_predict,
            think=settings.think,
            keep_alive=settings.keep_alive,
        )

    def _unload_model(self, model_name: str) -> dict[str, object]:
        cleanup: dict[str, object] = {
            "unload_requested": True,
            "unload_request_succeeded": False,
            "unload_status": "failed",
            "mechanism": "Ollama POST /api/generate with keep_alive=0",
            "confirmation": "Ollama GET /api/ps best effort",
            "cleanup_error": None,
        }
        try:
            response = self._ollama_client.unload_model(model_name)
        except Exception as exc:
            cleanup["cleanup_error"] = str(exc)
            return cleanup

        cleanup["unload_request_succeeded"] = True
        cleanup["api_response"] = {
            key: response.get(key)
            for key in ("model", "done", "done_reason")
            if key in response
        }
        try:
            running_models = self._ollama_client.list_running_models()
        except Exception as exc:
            cleanup["unload_status"] = "succeeded_unverified"
            cleanup["confirmation_error"] = str(exc)
            return cleanup

        cleanup["running_models_after_cleanup"] = list(running_models)
        normalized = model_name.casefold()
        still_running = any(
            candidate.casefold() == normalized for candidate in running_models
        )
        cleanup["unload_status"] = (
            "requested_but_still_reported" if still_running else "confirmed"
        )
        if still_running:
            cleanup["cleanup_error"] = (
                f"Ollama still reported {model_name} as resident after unload"
            )
        return cleanup

    def _load_or_initialize_run_metadata(
        self,
        path: Path,
        *,
        run_fingerprint: str,
        cases_fingerprint: str,
        artifact: FrozenEvidenceArtifact,
    ) -> dict[str, object]:
        if path.exists():
            if not self.config.resume:
                raise GenerationBenchmarkError(
                    f"Benchmark output already exists at {path}. Use --resume or "
                    "choose a new output directory."
                )
            payload = _read_json_object(path, "Generation run metadata")
            if payload.get("run_fingerprint") != run_fingerprint:
                raise GenerationBenchmarkError(
                    "Cannot resume: prompt, settings, models, answer cases, or "
                    "frozen evidence changed"
                )
            payload["status"] = "running"
            payload["resumed_at"] = utc_timestamp()
            return payload
        payload = {
            "schema_version": GENERATION_BENCHMARK_SCHEMA_VERSION,
            "status": "running",
            "created_at": utc_timestamp(),
            "run_fingerprint": run_fingerprint,
            "answer_cases_file": str(self.config.cases_path.expanduser().resolve()),
            "answer_cases_fingerprint": cases_fingerprint,
            "frozen_evidence_file": str(
                self.config.frozen_evidence_path.expanduser().resolve()
            ),
            "frozen_evidence_fingerprint": artifact.artifact_fingerprint,
            "generation_prompt_version": GENERATION_PROMPT_VERSION,
            "generation_settings": self.config.settings.to_dict(),
            "requested_models": list(self.config.models),
            "model_isolation": {
                "unload_after_each_model": True,
                "unload_mechanism": "Ollama POST /api/generate with keep_alive=0",
                "confirmation": "Ollama GET /api/ps best effort",
                "cleanup_failure_is_non_destructive": True,
            },
            "ollama_url": self.config.ollama_url,
            "platform": platform.platform(),
            "python_version": platform.python_version(),
        }
        atomic_write_json(path, payload)
        return payload

    def _load_or_initialize_model(
        self,
        path: Path,
        *,
        requested_model: str,
        model_fingerprint: str,
    ) -> dict[str, object]:
        if path.exists() and self.config.resume:
            payload = _read_json_object(path, f"Model checkpoint {requested_model}")
            if payload.get("model_fingerprint") != model_fingerprint:
                raise GenerationBenchmarkError(
                    f"Cannot resume incompatible checkpoint for {requested_model}"
                )
            return payload
        return {
            "schema_version": GENERATION_BENCHMARK_SCHEMA_VERSION,
            "requested_model": requested_model,
            "model_fingerprint": model_fingerprint,
            "status": "pending",
            "cases": {},
        }

    def _checkpoint_model(self, path: Path, payload: dict[str, object]) -> None:
        payload["updated_at"] = utc_timestamp()
        atomic_write_json(path, payload)

    def _safe_show_model(self, model_name: str) -> dict[str, object]:
        try:
            return self._ollama_client.show_model(model_name)
        except Exception as exc:
            return {"metadata_unavailable": True, "error": str(exc)}


def aggregate_model_results(
    case_payloads: Mapping[str, object],
) -> dict[str, object]:
    """Aggregate automatic metrics while retaining every raw case result."""

    completed = [
        value
        for value in case_payloads.values()
        if isinstance(value, dict) and value.get("status") == "completed"
    ]
    failed = sum(
        isinstance(value, dict) and value.get("status") == "failed"
        for value in case_payloads.values()
    )
    skipped = sum(
        isinstance(value, dict) and value.get("status") == "skipped"
        for value in case_payloads.values()
    )
    wall_latencies = [_nested_number(value, "ollama_metrics", "wall_latency_seconds") for value in completed]
    cold_wall_latencies = [
        _nested_number(value, "ollama_metrics", "wall_latency_seconds")
        for value in completed
        if _nested_value(value, "ollama_metrics", "cold_start_candidate") is True
    ]
    warm_wall_latencies = [
        _nested_number(value, "ollama_metrics", "wall_latency_seconds")
        for value in completed
        if _nested_value(value, "ollama_metrics", "cold_start_candidate") is False
    ]
    generation_latencies = [_nested_number(value, "ollama_metrics", "generation_seconds") for value in completed]
    token_rates = [
        _nested_number(value, "ollama_metrics", "generation_tokens_per_second")
        for value in completed
    ]
    prompt_tokens = [
        _nested_number(value, "ollama_metrics", "prompt_eval_count")
        for value in completed
    ]
    output_tokens = [
        _nested_number(value, "ollama_metrics", "eval_count")
        for value in completed
    ]
    load_times = [_nested_number(value, "ollama_metrics", "load_seconds") for value in completed]
    valid_citations = sum(
        int(_nested_number(value, "automatic_metrics", "citation", "valid_citation_count") or 0)
        for value in completed
    )
    invalid_citations = sum(
        int(_nested_number(value, "automatic_metrics", "citation", "invalid_citation_count") or 0)
        for value in completed
    )
    abstentions = Counter(
        str(_nested_value(value, "automatic_metrics", "abstention", "classification"))
        for value in completed
        if _nested_value(value, "automatic_metrics", "abstention", "applicable") is True
    )
    return {
        "completed_cases": len(completed),
        "failed_cases": failed,
        "skipped_cases": skipped,
        "latency_seconds": _summary(wall_latencies),
        "cold_start_candidate_latency_seconds": _summary(cold_wall_latencies),
        "warm_latency_seconds": _summary(warm_wall_latencies),
        "generation_latency_seconds": _summary(generation_latencies),
        "generation_tokens_per_second": _summary(token_rates),
        "prompt_tokens": _summary(prompt_tokens),
        "output_tokens": _summary(output_tokens),
        "load_seconds": _summary(load_times),
        "valid_citations": valid_citations,
        "invalid_or_fabricated_citations": invalid_citations,
        "valid_citation_rate": (
            valid_citations / (valid_citations + invalid_citations)
            if valid_citations + invalid_citations
            else None
        ),
        "automatic_abstention_indicators": dict(sorted(abstentions.items())),
        "semantic_quality_requires_human_scoring": True,
        "resource_measurement": {
            "peak_observed_system_ram_bytes": _maximum_optional(
                _nested_int(value, "resources", "observed_max", "system_ram_used_bytes")
                for value in completed
            ),
            "peak_observed_process_rss_bytes": _maximum_optional(
                _nested_int(value, "resources", "observed_max", "process_rss_bytes")
                for value in completed
            ),
            "peak_observed_nvidia_vram_bytes": _maximum_optional(
                _nested_int(value, "resources", "observed_max", "nvidia_vram_used_bytes")
                for value in completed
            ),
            "note": "Sampled observed maxima, not guaranteed exact peaks.",
            "vram_interpretation": (
                "Sampled total GPU memory usage during an isolated model run; "
                "not guaranteed to be an exact model-exclusive peak."
            ),
        },
    }


def build_generation_summary(
    model_payloads: Mapping[str, Mapping[str, object]],
    *,
    human_rows: Sequence[Mapping[str, str]],
    run_fingerprint: str,
) -> dict[str, object]:
    statuses = {model: str(payload.get("status")) for model, payload in model_payloads.items()}
    status = (
        "completed"
        if statuses and all(value == "completed" for value in statuses.values())
        else "completed_with_missing_or_failures"
    )
    return {
        "schema_version": GENERATION_BENCHMARK_SCHEMA_VERSION,
        "status": status,
        "updated_at": utc_timestamp(),
        "run_fingerprint": run_fingerprint,
        "models": {
            model: {
                "status": payload.get("status"),
                "model_identity": payload.get("model_identity"),
                "aggregate": payload.get("aggregate"),
                "missing_model": payload.get("missing_model", False),
                "message": payload.get("message"),
                "model_isolation": payload.get("model_isolation"),
                "reasoning_oriented_special_candidate": payload.get(
                    "reasoning_oriented_special_candidate", False
                ),
            }
            for model, payload in model_payloads.items()
        },
        "human_semantic_scores": _aggregate_human_scores(human_rows),
        "comparison_note": (
            "No artificial winner score is computed. Compare quality, groundedness, "
            "latency, throughput, memory, and deployment constraints as a Pareto trade-off."
        ),
    }


def write_human_evaluation_worksheet(
    path: Path | str,
    *,
    cases: Sequence[AnswerBenchmarkCase],
    artifact: FrozenEvidenceArtifact,
    models: Sequence[str],
    model_payloads: Mapping[str, Mapping[str, object]],
) -> list[dict[str, str]]:
    """Write deterministic CSV while preserving any existing human scores."""

    output = Path(path).expanduser()
    preserved = _read_preserved_human_fields(output)
    frozen_by_id = {case.case_id: case for case in artifact.cases}
    rows: list[dict[str, str]] = []
    for model_name in models:
        model_payload = model_payloads.get(model_name, {})
        raw_results = model_payload.get("cases", {})
        results = raw_results if isinstance(raw_results, dict) else {}
        for case in cases:
            result = results.get(case.case_id, {})
            result_payload = result if isinstance(result, dict) else {}
            frozen = frozen_by_id[case.case_id]
            citation_payload = _nested_value(
                result_payload, "automatic_metrics", "citation"
            )
            row = {
                "model": model_name,
                "case_id": case.case_id,
                "question": case.question,
                "category": case.category,
                "difficulty": case.difficulty,
                "answerable": str(case.answerable).lower(),
                "expected_facts": json.dumps(
                    case.expected_facts, ensure_ascii=False
                ),
                "forbidden_or_unsupported_claims": json.dumps(
                    case.forbidden_or_unsupported_claims, ensure_ascii=False
                ),
                "frozen_evidence": json.dumps(
                    [item.to_dict() for item in frozen.evidence],
                    ensure_ascii=False,
                    sort_keys=True,
                ),
                "generation_status": str(result_payload.get("status", "not_run")),
                "model_answer": str(result_payload.get("answer", "")),
                "parsed_citations": json.dumps(
                    citation_payload if isinstance(citation_payload, dict) else {},
                    ensure_ascii=False,
                    sort_keys=True,
                ),
            }
            prior = preserved.get((model_name, case.case_id), {})
            for field in HUMAN_SCORE_FIELDS:
                row[field] = prior.get(field, "")
            rows.append(row)
    fieldnames = [
        "model",
        "case_id",
        "question",
        "category",
        "difficulty",
        "answerable",
        "expected_facts",
        "forbidden_or_unsupported_claims",
        "frozen_evidence",
        "generation_status",
        "model_answer",
        "parsed_citations",
        *HUMAN_SCORE_FIELDS,
    ]
    _atomic_write_csv(output, fieldnames, rows)
    return rows


def model_filename_slug(model_name: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", model_name.strip()).strip("._-")
    return slug or "model"


def utc_timestamp() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _answer_case(value: object, index: int) -> AnswerBenchmarkCase:
    item = _required_object(value, f"answer case at index {index}")
    case_id = _required_string(item, "id")
    category = _required_string(item, "category")
    difficulty = _required_string(item, "difficulty")
    if category not in ANSWER_CATEGORIES:
        raise GenerationBenchmarkError(
            f"Case {case_id} has invalid category {category!r}"
        )
    if difficulty not in VALID_DIFFICULTIES:
        raise GenerationBenchmarkError(
            f"Case {case_id} has invalid difficulty {difficulty!r}"
        )
    answerable = item.get("answerable")
    if not isinstance(answerable, bool):
        raise GenerationBenchmarkError(
            f"Case {case_id} field 'answerable' must be a boolean"
        )
    expected_facts = _required_string_tuple(item, "expected_facts")
    raw_fact_support = item.get("expected_fact_support")
    if not isinstance(raw_fact_support, list):
        raise GenerationBenchmarkError(
            f"Case {case_id} field 'expected_fact_support' must be a list"
        )
    fact_support = tuple(
        _expected_fact_support(
            value,
            case_id,
            support_index,
            expected_fact=(
                expected_facts[support_index]
                if support_index < len(expected_facts)
                else None
            ),
        )
        for support_index, value in enumerate(raw_fact_support)
    )
    primary = _required_string_tuple(item, "primary_evidence")
    supporting = _required_string_tuple(item, "supporting_evidence")
    citations = _required_string_tuple(item, "expected_citations")
    forbidden = _required_string_tuple(item, "forbidden_or_unsupported_claims")
    if not primary:
        raise GenerationBenchmarkError(
            f"Case {case_id} must declare primary_evidence"
        )
    if answerable and not expected_facts:
        raise GenerationBenchmarkError(
            f"Answerable case {case_id} must declare expected_facts"
        )
    if not answerable and expected_facts:
        raise GenerationBenchmarkError(
            f"Unanswerable case {case_id} cannot declare expected_facts"
        )
    support_facts = tuple(support.expected_fact for support in fact_support)
    if answerable and support_facts != expected_facts:
        raise GenerationBenchmarkError(
            f"Answerable case {case_id} must map every expected_fact exactly once "
            "and in dataset order"
        )
    if not answerable and fact_support:
        raise GenerationBenchmarkError(
            f"Unanswerable case {case_id} cannot declare expected_fact_support"
        )
    if not answerable and citations:
        raise GenerationBenchmarkError(
            f"Unanswerable case {case_id} cannot declare expected_citations"
        )
    if not answerable and not forbidden:
        raise GenerationBenchmarkError(
            f"Unanswerable case {case_id} must declare flagged unsupported claims"
        )
    known_evidence = set((*primary, *supporting))
    if not set(citations) <= known_evidence:
        raise GenerationBenchmarkError(
            f"Case {case_id} expected_citations must reference declared evidence"
        )
    for field_name, values in (
        ("expected_facts", expected_facts),
        ("primary_evidence", primary),
        ("supporting_evidence", supporting),
        ("expected_citations", citations),
        ("forbidden_or_unsupported_claims", forbidden),
    ):
        if len(values) != len(set(values)):
            raise GenerationBenchmarkError(
                f"Case {case_id} field {field_name!r} contains duplicates"
            )
    return AnswerBenchmarkCase(
        case_id=case_id,
        question=_required_string(item, "question"),
        category=category,
        difficulty=difficulty,
        answerable=answerable,
        expected_facts=expected_facts,
        expected_fact_support=fact_support,
        primary_evidence=primary,
        supporting_evidence=supporting,
        expected_citations=citations,
        forbidden_or_unsupported_claims=forbidden,
        notes=_required_string(item, "notes"),
    )


def _expected_fact_support(
    value: object,
    case_id: str,
    index: int,
    *,
    expected_fact: str | None,
) -> ExpectedFactSupportAnnotation:
    if not isinstance(value, list) or not all(
        isinstance(chunk_id, str) and chunk_id.strip() for chunk_id in value
    ):
        raise GenerationBenchmarkError(
            f"Case {case_id} expected_fact_support at index {index} must be a "
            "list of non-empty supporting chunk IDs"
        )
    chunk_ids = tuple(chunk_id.strip() for chunk_id in value)
    if not chunk_ids:
        raise GenerationBenchmarkError(
            f"Case {case_id} expected_fact_support at index {index} must name "
            "at least one supporting chunk"
        )
    if len(chunk_ids) != len(set(chunk_ids)):
        raise GenerationBenchmarkError(
            f"Case {case_id} expected_fact_support at index {index} contains "
            "duplicate chunk IDs"
        )
    return ExpectedFactSupportAnnotation(
        expected_fact=expected_fact or f"unexpected support entry {index}",
        supporting_chunk_ids=chunk_ids,
    )


def _frozen_case(value: object, index: int) -> FrozenEvidenceCase:
    item = _required_object(value, f"frozen evidence case at index {index}")
    raw_evidence = item.get("evidence")
    if not isinstance(raw_evidence, list):
        raise GenerationBenchmarkError(
            f"Frozen evidence case at index {index} must contain an evidence list"
        )
    evidence = tuple(
        _frozen_evidence_item(raw_item, evidence_index)
        for evidence_index, raw_item in enumerate(raw_evidence)
    )
    expected_ranks = tuple(range(1, len(evidence) + 1))
    if tuple(item.rank for item in evidence) != expected_ranks:
        raise GenerationBenchmarkError("Frozen evidence ranks must be contiguous from one")
    expected_labels = tuple(f"S{rank}" for rank in expected_ranks)
    if tuple(item.label for item in evidence) != expected_labels:
        raise GenerationBenchmarkError(
            "Frozen evidence labels must match deterministic rank labels"
        )
    raw_fact_support = item.get("expected_fact_support")
    if not isinstance(raw_fact_support, list):
        raise GenerationBenchmarkError(
            "Frozen evidence expected_fact_support must be a list"
        )
    fact_support = tuple(
        _frozen_expected_fact_support(value, support_index)
        for support_index, value in enumerate(raw_fact_support)
    )
    parameters = item.get("retrieval_parameters")
    if not isinstance(parameters, dict):
        raise GenerationBenchmarkError(
            "Frozen evidence retrieval_parameters must be an object"
        )
    rendered = item.get("rendered_context")
    if not isinstance(rendered, str):
        raise GenerationBenchmarkError("Frozen rendered_context must be a string")
    characters = _required_int(item, "context_characters")
    if characters != len(rendered):
        raise GenerationBenchmarkError(
            "Frozen context_characters does not match rendered context"
        )
    truncated = item.get("context_truncated")
    if not isinstance(truncated, bool):
        raise GenerationBenchmarkError("Frozen context_truncated must be a boolean")
    return FrozenEvidenceCase(
        case_id=_required_string(item, "case_id"),
        question=_required_string(item, "question"),
        retrieval_mode=_required_string(item, "retrieval_mode"),
        retrieval_parameters=dict(parameters),
        evidence=evidence,
        expected_fact_support=fact_support,
        rendered_context=rendered,
        context_characters=characters,
        context_truncated=truncated,
    )


def _frozen_evidence_item(value: object, index: int) -> FrozenEvidenceItem:
    item = _required_object(value, f"frozen evidence item at index {index}")
    title = item.get("title")
    if title is not None and not isinstance(title, str):
        raise GenerationBenchmarkError("Frozen evidence title must be a string or null")
    provenance = item.get("provenance")
    if provenance is not None and not isinstance(provenance, dict):
        raise GenerationBenchmarkError(
            "Frozen evidence provenance must be an object or null"
        )
    heading = _required_string_tuple(item, "heading_path")
    score = item.get("retrieval_score")
    if score is not None and (
        not isinstance(score, (int, float))
        or isinstance(score, bool)
        or not math.isfinite(score)
    ):
        raise GenerationBenchmarkError("Frozen retrieval_score must be finite or null")
    text_truncated = item.get("text_truncated")
    if not isinstance(text_truncated, bool):
        raise GenerationBenchmarkError("Frozen text_truncated must be a boolean")
    selection_reason = _required_string(item, "selection_reason")
    if selection_reason not in {
        "retrieval_top_k",
        "expected_fact_audit_supplement",
    }:
        raise GenerationBenchmarkError(
            f"Unknown frozen evidence selection_reason: {selection_reason!r}"
        )
    if selection_reason == "expected_fact_audit_supplement" and score is not None:
        raise GenerationBenchmarkError(
            "Audit-supplement evidence must not fabricate a retrieval score"
        )
    return FrozenEvidenceItem(
        rank=_required_int(item, "rank"),
        label=_required_string(item, "label"),
        chunk_id=_required_string(item, "chunk_id"),
        source_path=_required_string(item, "source_path"),
        title=title,
        heading_path=heading,
        start_line=_required_int(item, "start_line"),
        end_line=_required_int(item, "end_line"),
        text=_required_string(item, "text"),
        retrieval_score=float(score) if score is not None else None,
        text_truncated=text_truncated,
        selection_reason=selection_reason,
        provenance=dict(provenance) if provenance is not None else None,
    )


def _frozen_expected_fact_support(
    value: object,
    index: int,
) -> FrozenExpectedFactSupport:
    item = _required_object(value, f"frozen expected_fact_support at index {index}")
    labels = _required_string_tuple(item, "evidence_labels")
    chunk_ids = _required_string_tuple(item, "chunk_ids")
    source_paths = _required_string_tuple(item, "source_paths")
    audit_method = _required_string(item, "audit_method")
    if audit_method != "human_reviewed_explicit_chunk_mapping":
        raise GenerationBenchmarkError(
            f"Unsupported frozen evidence audit method: {audit_method!r}"
        )
    if not labels or not chunk_ids or not source_paths:
        raise GenerationBenchmarkError(
            "Frozen expected_fact_support must reference evidence labels, chunks, "
            "and source paths"
        )
    if len(labels) != len(chunk_ids):
        raise GenerationBenchmarkError(
            "Frozen expected_fact_support labels and chunk IDs must align"
        )
    return FrozenExpectedFactSupport(
        expected_fact=_required_string(item, "expected_fact"),
        evidence_labels=labels,
        chunk_ids=chunk_ids,
        source_paths=source_paths,
        audit_method=audit_method,
    )


def _validate_frozen_cases(
    cases: Sequence[AnswerBenchmarkCase],
    artifact: FrozenEvidenceArtifact,
) -> None:
    frozen_by_id = {case.case_id: case for case in artifact.cases}
    if set(frozen_by_id) != {case.case_id for case in cases}:
        raise GenerationBenchmarkError(
            "Frozen evidence cases do not match the answer benchmark dataset"
        )
    for case in cases:
        if frozen_by_id[case.case_id].question != case.question:
            raise GenerationBenchmarkError(
                f"Frozen question differs for case {case.case_id}"
            )
    declared = artifact.metadata.get("answer_cases_fingerprint")
    expected = answer_cases_fingerprint(cases)
    if declared is not None and declared != expected:
        raise GenerationBenchmarkError(
            "Frozen evidence was created from a different answer-case dataset"
        )
    validate_frozen_evidence_sufficiency(cases, artifact)


def _find_installed_model(
    requested_model: str,
    models: Sequence[OllamaModelInfo],
) -> OllamaModelInfo | None:
    requested = requested_model.casefold()
    return next(
        (
            model
            for model in models
            if model.name.casefold() == requested or model.model.casefold() == requested
        ),
        None,
    )


def _model_identity_payload(
    requested_model: str,
    info: OllamaModelInfo,
    show_payload: Mapping[str, object],
) -> dict[str, object]:
    retained_show_fields = {
        key: show_payload.get(key)
        for key in (
            "details",
            "model_info",
            "capabilities",
            "parameters",
            "modified_at",
        )
        if key in show_payload
    }
    if show_payload.get("metadata_unavailable") is True:
        retained_show_fields = dict(show_payload)
    return {
        "requested_model": requested_model,
        "resolved_name": info.name,
        "resolved_model": info.model,
        "digest": info.digest,
        "model_disk_size_bytes": info.size,
        "modified_at": info.modified_at,
        "parent_model": info.parent_model,
        "format": info.format,
        "family": info.family,
        "families": list(info.families),
        "parameter_size": info.parameter_size,
        "quantization_level": info.quantization_level,
        "show": retained_show_fields,
    }


def _fill_unrun_cases(
    payload: dict[str, object],
    cases: Sequence[AnswerBenchmarkCase],
    reason: str,
) -> None:
    raw_cases = payload.setdefault("cases", {})
    if not isinstance(raw_cases, dict):
        raw_cases = {}
        payload["cases"] = raw_cases
    for case in cases:
        raw_cases.setdefault(
            case.case_id,
            {"case_id": case.case_id, "status": "skipped", "reason": reason},
        )


def _failure_payload(stage: str, exc: BaseException) -> dict[str, object]:
    return {
        "stage": stage,
        "error_type": type(exc).__name__,
        "message": str(exc),
        "timestamp": utc_timestamp(),
    }


def _read_preserved_human_fields(
    path: Path,
) -> dict[tuple[str, str], dict[str, str]]:
    if not path.exists():
        return {}
    preserved: dict[tuple[str, str], dict[str, str]] = {}
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                model = row.get("model", "")
                case_id = row.get("case_id", "")
                if not model or not case_id:
                    continue
                values: dict[str, str] = {}
                for field in HUMAN_SCORE_FIELDS:
                    value = row.get(field, "")
                    if field != "human_notes" and value not in {"", "0", "1", "2"}:
                        raise GenerationBenchmarkError(
                            f"Human score field {field} must be blank, 0, 1, or 2"
                        )
                    values[field] = value
                preserved[(model, case_id)] = values
    except csv.Error as exc:
        raise GenerationBenchmarkError(
            f"Could not parse existing human evaluation worksheet: {exc}"
        ) from exc
    return preserved


def _aggregate_human_scores(
    rows: Sequence[Mapping[str, str]],
) -> dict[str, object]:
    result: dict[str, object] = {
        "note": "Blank human scores are excluded, never treated as zero."
    }
    for field in HUMAN_SCORE_FIELDS:
        if field == "human_notes":
            continue
        values = [
            int(row[field])
            for row in rows
            if row.get(field) in {"0", "1", "2"}
        ]
        result[field] = {
            "scored_count": len(values),
            "mean": statistics.mean(values) if values else None,
        }
    return result


def _atomic_write_csv(
    path: Path,
    fieldnames: Sequence[str],
    rows: Sequence[Mapping[str, str]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(
            descriptor,
            "w",
            encoding="utf-8-sig",
            newline="",
        ) as stream:
            writer = csv.DictWriter(stream, fieldnames=list(fieldnames))
            writer.writeheader()
            writer.writerows(rows)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def _host_memory_method() -> str:
    try:
        import psutil  # type: ignore[import-not-found]  # noqa: F401

        return "psutil sampled system used RAM and Python process RSS"
    except ImportError:
        if os.name == "nt":
            return "Windows GlobalMemoryStatusEx sampled system RAM; process RSS unavailable"
        if Path("/proc/meminfo").exists():
            return "Linux /proc/meminfo sampled system RAM; process RSS unavailable"
        return "RAM measurement unavailable"


def _host_memory_sample() -> tuple[int | None, int | None]:
    try:
        import psutil  # type: ignore[import-not-found]

        virtual = psutil.virtual_memory()
        process = psutil.Process(os.getpid())
        return int(virtual.used), int(process.memory_info().rss)
    except ImportError:
        pass
    if os.name == "nt":
        return _windows_system_ram_used(), None
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        values: dict[str, int] = {}
        for line in meminfo.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                values[parts[0].rstrip(":")] = int(parts[1]) * 1024
        total = values.get("MemTotal")
        available = values.get("MemAvailable")
        return (
            total - available
            if total is not None and available is not None
            else None,
            None,
        )
    return None, None


def _windows_system_ram_used() -> int | None:
    try:
        import ctypes

        class MemoryStatusEx(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        status = MemoryStatusEx()
        status.dwLength = ctypes.sizeof(MemoryStatusEx)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return None
        return int(status.ullTotalPhys - status.ullAvailPhys)
    except (AttributeError, OSError):
        return None


def _nvidia_vram_sample() -> int | None:
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.used",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
    except (FileNotFoundError, OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    values: list[int] = []
    for line in result.stdout.splitlines():
        stripped = line.strip()
        if stripped.isdigit():
            values.append(int(stripped) * 1024 * 1024)
    return sum(values) if values else None


def _read_json_object(path: Path, label: str) -> dict[str, object]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"{label} JSON file does not exist: {path}") from exc
    except JSONDecodeError as exc:
        raise GenerationBenchmarkError(
            f"Could not parse {label.lower()} JSON: {exc.msg}"
        ) from exc
    if not isinstance(payload, dict):
        raise GenerationBenchmarkError(f"{label} JSON must contain an object")
    return payload


def _required_object(value: object, label: str) -> dict[object, object]:
    if not isinstance(value, dict):
        raise GenerationBenchmarkError(f"{label.capitalize()} must be an object")
    return value


def _required_string(value: Mapping[object, object], key: str) -> str:
    item = value.get(key)
    if not isinstance(item, str) or not item.strip():
        raise GenerationBenchmarkError(f"Field {key!r} must be a non-empty string")
    return item


def _required_int(value: Mapping[object, object], key: str) -> int:
    item = value.get(key)
    if not isinstance(item, int) or isinstance(item, bool):
        raise GenerationBenchmarkError(f"Field {key!r} must be an integer")
    return item


def _required_string_tuple(
    value: Mapping[object, object],
    key: str,
) -> tuple[str, ...]:
    item = value.get(key)
    if not isinstance(item, list) or not all(
        isinstance(entry, str) and entry.strip() for entry in item
    ):
        raise GenerationBenchmarkError(
            f"Field {key!r} must be a list of non-empty strings"
        )
    return tuple(item)


def _normalize_source_path(value: str) -> str:
    return value.strip().replace("\\", "/").casefold()


def _normalized_text(value: str) -> str:
    return " ".join(value.casefold().split())


def _nanoseconds_to_seconds(value: int | None) -> float | None:
    return value / 1_000_000_000.0 if value is not None else None


def _optional_delta(current: int | None, baseline: int | None) -> int | None:
    if current is None or baseline is None:
        return None
    return max(0, current - baseline)


def _maximum_optional(values: Iterable[int | None]) -> int | None:
    prepared = [value for value in values if isinstance(value, int)]
    return max(prepared) if prepared else None


def _summary(values: Sequence[float | int | None]) -> dict[str, object]:
    prepared = [float(value) for value in values if value is not None]
    return {
        "count": len(prepared),
        "mean": statistics.mean(prepared) if prepared else None,
        "median": statistics.median(prepared) if prepared else None,
        "minimum": min(prepared) if prepared else None,
        "maximum": max(prepared) if prepared else None,
    }


def _nested_value(value: Mapping[str, object], *keys: str) -> object:
    current: object = value
    for key in keys:
        if not isinstance(current, Mapping):
            return None
        current = current.get(key)
    return current


def _nested_number(value: Mapping[str, object], *keys: str) -> float | int | None:
    item = _nested_value(value, *keys)
    if isinstance(item, (int, float)) and not isinstance(item, bool):
        return item
    return None


def _nested_int(value: Mapping[str, object], *keys: str) -> int | None:
    item = _nested_value(value, *keys)
    return item if isinstance(item, int) and not isinstance(item, bool) else None
