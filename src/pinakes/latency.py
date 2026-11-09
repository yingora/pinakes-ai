"""Per-stage Ask diagnostics without coupling them to the normal user UI."""

from __future__ import annotations

import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from typing import Iterator, Mapping


ASK_STAGES = (
    "query_analysis_routing",
    "query_embedding",
    "dense_retrieval",
    "bm25_retrieval",
    "hybrid_rrf_merge",
    "graph_expansion",
    "role_scope_adjustment",
    "reranking",
    "evidence_selection",
    "complementary_retrieval",
    "evidence_assembly",
    "prompt_construction",
    "ollama_request",
    "ollama_prompt_evaluation",
    "ollama_generation",
    "readiness",
    "resource_initialization",
    "total_request",
)


@dataclass(frozen=True)
class AskDiagnostics:
    """JSON-friendly development/evaluation diagnostics for one Ask."""

    initial_route: str
    route: str
    intent: str
    stage_seconds: Mapping[str, float]
    candidate_count_before_reranking: int
    candidate_count_after_reranking: int
    final_evidence_count: int
    source_document_count: int
    final_context_characters: int
    estimated_context_tokens: int
    answer_characters: int
    generated_token_count: int | None
    embedding_model_reused: bool
    reranker_reused: bool
    index_reused: bool
    graph_reused: bool
    ollama_already_resident: bool | None
    complementary_retrieval_passes: int
    generation_passes: int
    information_need_status: Mapping[str, str]
    information_need_coverage: float
    route_escalations: tuple[str, ...]
    answer_quality_flags: tuple[str, ...]
    ollama: Mapping[str, int | str | bool | None]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass
class LatencyTrace:
    """Mutable request-local collector finalized into :class:`AskDiagnostics`."""

    initial_route: str = "unknown"
    route: str = "unknown"
    intent: str = "unknown"
    stage_seconds: dict[str, float] = field(default_factory=dict)
    candidate_count_before_reranking: int = 0
    candidate_count_after_reranking: int = 0
    final_evidence_count: int = 0
    source_document_count: int = 0
    final_context_characters: int = 0
    estimated_context_tokens: int = 0
    answer_characters: int = 0
    generated_token_count: int | None = None
    embedding_model_reused: bool = False
    reranker_reused: bool = False
    index_reused: bool = False
    graph_reused: bool = False
    ollama_already_resident: bool | None = None
    complementary_retrieval_passes: int = 0
    generation_passes: int = 0
    information_need_status: dict[str, str] = field(default_factory=dict)
    information_need_coverage: float = 0.0
    route_escalations: list[str] = field(default_factory=list)
    answer_quality_flags: list[str] = field(default_factory=list)
    ollama: dict[str, int | str | bool | None] = field(default_factory=dict)

    @contextmanager
    def measure(self, stage: str) -> Iterator[None]:
        started = time.perf_counter()
        try:
            yield
        finally:
            elapsed = time.perf_counter() - started
            self.stage_seconds[stage] = self.stage_seconds.get(stage, 0.0) + elapsed

    def add_stage_seconds(self, stage: str, elapsed: float) -> None:
        if elapsed < 0:
            raise ValueError("elapsed stage time cannot be negative")
        self.stage_seconds[stage] = self.stage_seconds.get(stage, 0.0) + elapsed

    def record_ollama(self, response: object) -> None:
        mapping = {
            "done_reason": getattr(response, "done_reason", None),
            "prompt_eval_count": getattr(response, "prompt_eval_count", None),
            "eval_count": getattr(response, "eval_count", None),
            "total_duration": getattr(response, "total_duration", None),
            "load_duration": getattr(response, "load_duration", None),
            "prompt_eval_duration": getattr(response, "prompt_eval_duration", None),
            "eval_duration": getattr(response, "eval_duration", None),
            "thinking_output_present": getattr(
                response, "thinking_output_present", False
            ),
        }
        self.ollama = mapping
        self.generated_token_count = _nonnegative_int(mapping["eval_count"])
        prompt_duration = _nanoseconds_to_seconds(mapping["prompt_eval_duration"])
        generation_duration = _nanoseconds_to_seconds(mapping["eval_duration"])
        if prompt_duration is not None:
            self.add_stage_seconds("ollama_prompt_evaluation", prompt_duration)
        if generation_duration is not None:
            self.add_stage_seconds("ollama_generation", generation_duration)
        load_duration = _nonnegative_int(mapping["load_duration"])
        if load_duration is not None:
            # Ollama reports a tiny bookkeeping duration for an already-loaded
            # model. A resident runner can still report a few seconds of
            # bookkeeping on CPU; a true cold load was tens of seconds here.
            self.ollama_already_resident = load_duration < 5_000_000_000

    def finalize(self) -> AskDiagnostics:
        stages = {
            stage: round(float(self.stage_seconds.get(stage, 0.0)), 6)
            for stage in ASK_STAGES
        }
        for stage, value in self.stage_seconds.items():
            stages.setdefault(stage, round(float(value), 6))
        return AskDiagnostics(
            initial_route=self.initial_route,
            route=self.route,
            intent=self.intent,
            stage_seconds=stages,
            candidate_count_before_reranking=self.candidate_count_before_reranking,
            candidate_count_after_reranking=self.candidate_count_after_reranking,
            final_evidence_count=self.final_evidence_count,
            source_document_count=self.source_document_count,
            final_context_characters=self.final_context_characters,
            estimated_context_tokens=self.estimated_context_tokens,
            answer_characters=self.answer_characters,
            generated_token_count=self.generated_token_count,
            embedding_model_reused=self.embedding_model_reused,
            reranker_reused=self.reranker_reused,
            index_reused=self.index_reused,
            graph_reused=self.graph_reused,
            ollama_already_resident=self.ollama_already_resident,
            complementary_retrieval_passes=self.complementary_retrieval_passes,
            generation_passes=self.generation_passes,
            information_need_status=dict(self.information_need_status),
            information_need_coverage=round(self.information_need_coverage, 6),
            route_escalations=tuple(self.route_escalations),
            answer_quality_flags=tuple(dict.fromkeys(self.answer_quality_flags)),
            ollama=dict(self.ollama),
        )


def _nonnegative_int(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


def _nanoseconds_to_seconds(value: object) -> float | None:
    integer = _nonnegative_int(value)
    return integer / 1_000_000_000 if integer is not None else None


__all__ = ["ASK_STAGES", "AskDiagnostics", "LatencyTrace"]
