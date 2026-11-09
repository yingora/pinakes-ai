"""Cross-encoder reranking abstractions and local implementation."""

from __future__ import annotations

import math
import os
from collections.abc import Sequence
from typing import Any, Protocol, runtime_checkable

from pinakes.search_text import RetrievalTextMode, build_search_text
from pinakes.vector_store import SearchResult


DEFAULT_RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
MODEL_CACHE_ENVIRONMENT_VARIABLE = "PINAKES_MODEL_CACHE"
OFFLINE_ENVIRONMENT_VARIABLE = "PINAKES_OFFLINE"


@runtime_checkable
class Reranker(Protocol):
    """Rerank first-stage candidates with higher scores meaning better.

    Reranker scores are model relevance scores, not probabilities unless a
    particular model explicitly guarantees probability calibration.
    """

    @property
    def model_name(self) -> str:
        """Return the configured reranker model name."""
        ...

    def rerank(
        self,
        query: str,
        candidates: Sequence[SearchResult],
        *,
        top_k: int,
    ) -> list[SearchResult]:
        """Return the strongest candidates ordered by model relevance."""
        ...


class SentenceTransformerCrossEncoderReranker:
    """Lazy local reranker backed by Sentence Transformers CrossEncoder."""

    def __init__(
        self,
        model_name: str = DEFAULT_RERANKER_MODEL,
        *,
        device: str | None = None,
        batch_size: int = 16,
        retrieval_text_mode: RetrievalTextMode | str = RetrievalTextMode.BASELINE,
    ) -> None:
        if not model_name.strip():
            raise ValueError("model_name cannot be empty")
        if batch_size <= 0:
            raise ValueError("batch_size must be greater than zero")

        self._model_name = model_name
        self._device = device
        self._batch_size = batch_size
        self._retrieval_text_mode = RetrievalTextMode(retrieval_text_mode)
        self._model: Any | None = None

    @property
    def model_name(self) -> str:
        """Return the selected CrossEncoder model name."""

        return self._model_name

    @property
    def is_loaded(self) -> bool:
        """Whether this session reranker has initialized its CrossEncoder."""

        return self._model is not None

    def load(self) -> None:
        """Load the configured reranker without scoring candidates."""

        self._model_instance()

    @property
    def resolved_device(self) -> str:
        """Return the device selected by Sentence Transformers."""

        resolved = getattr(self._model_instance(), "device", None)
        return str(resolved or self._device or "unknown")

    def rerank(
        self,
        query: str,
        candidates: Sequence[SearchResult],
        *,
        top_k: int,
    ) -> list[SearchResult]:
        """Score query/candidate pairs once and return a deterministic ranking."""

        if not query.strip():
            raise ValueError("query cannot be empty")
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero")
        if not candidates:
            return []

        prepared_candidates = list(candidates)
        pairs = [
            [
                query,
                build_search_text(
                    candidate.chunk,
                    mode=self._retrieval_text_mode,
                ),
            ]
            for candidate in prepared_candidates
        ]
        raw_scores = self._model_instance().predict(
            pairs,
            batch_size=self._batch_size,
            show_progress_bar=False,
        )
        scores = _to_float_scores(raw_scores)
        if len(scores) != len(prepared_candidates):
            raise ValueError(
                "reranker score count must match candidate count "
                f"({len(scores)} != {len(prepared_candidates)})"
            )
        if not all(math.isfinite(score) for score in scores):
            raise ValueError("reranker scores must be finite")

        reranked = [
            SearchResult(chunk=candidate.chunk, score=score)
            for candidate, score in zip(prepared_candidates, scores, strict=True)
        ]
        reranked.sort(key=lambda result: (-result.score, result.chunk.chunk_id))
        return reranked[:top_k]

    def _model_instance(self) -> Any:
        if self._model is None:
            cross_encoder = _cross_encoder_class()
            options: dict[str, object] = {}
            configured_cache = os.environ.get(MODEL_CACHE_ENVIRONMENT_VARIABLE)
            if configured_cache:
                options["cache_folder"] = configured_cache
            if _environment_flag(OFFLINE_ENVIRONMENT_VARIABLE):
                options["local_files_only"] = True
            if self._device is not None:
                options["device"] = self._device
            self._model = cross_encoder(self._model_name, **options)
        return self._model


def _cross_encoder_class() -> type:
    from sentence_transformers import CrossEncoder

    return CrossEncoder


def _environment_flag(name: str) -> bool:
    return os.environ.get(name, "").strip().casefold() in {"1", "true", "yes", "on"}


def _to_float_scores(values: object) -> list[float]:
    if hasattr(values, "tolist"):
        values = values.tolist()
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes)):
        raise ValueError("reranker scores must be a sequence")

    scores: list[float] = []
    for index, value in enumerate(values):
        if hasattr(value, "tolist"):
            value = value.tolist()
        if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
            raise ValueError(f"reranker score at index {index} must be a scalar")
        try:
            scores.append(float(value))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"reranker score at index {index} must be numeric") from exc
    return scores
