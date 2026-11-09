"""Local text embedding providers for Pinakes."""

from __future__ import annotations

import os
import re
from collections.abc import Sequence
from typing import Any, Protocol, runtime_checkable


DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_CACHE_ENVIRONMENT_VARIABLE = "PINAKES_MODEL_CACHE"
OFFLINE_ENVIRONMENT_VARIABLE = "PINAKES_OFFLINE"


@runtime_checkable
class EmbeddingProvider(Protocol):
    """Simple interface for turning text into dense embedding vectors."""

    @property
    def model_name(self) -> str:
        """Return the configured embedding model name."""
        ...

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed a batch of document texts in the original input order."""
        ...

    def embed_query(self, text: str) -> list[float]:
        """Embed one query string."""
        ...


class SentenceTransformerEmbeddingProvider:
    """Embedding provider backed by a local Sentence Transformers model.

    The underlying model is loaded lazily on first use so importing this module
    does not download weights or initialize ML runtime state.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        *,
        device: str | None = None,
        batch_size: int = 32,
        prompt: str | None = None,
    ) -> None:
        if not model_name.strip():
            raise ValueError("model_name cannot be empty")
        if batch_size <= 0:
            raise ValueError("batch_size must be greater than zero")

        self._model_name = model_name
        self._device = device
        self._batch_size = batch_size
        self._prompt = prompt
        self._model: Any | None = None

    @property
    def model_name(self) -> str:
        """Return the selected Sentence Transformers model name."""

        return self._model_name

    @property
    def batch_size(self) -> int:
        """Return the effective encode batch size."""

        return self._batch_size

    @property
    def requested_device(self) -> str | None:
        """Return the explicitly requested device, if any."""

        return self._device

    @property
    def is_loaded(self) -> bool:
        """Whether this session provider has initialized its local model."""

        return self._model is not None

    def set_batch_size(self, batch_size: int) -> None:
        """Change only the encode batch size, for example after a CUDA OOM."""

        if batch_size <= 0:
            raise ValueError("batch_size must be greater than zero")
        self._batch_size = batch_size

    def load(self) -> None:
        """Load the configured model without encoding input text."""

        self._model_instance()

    @property
    def embedding_dimension(self) -> int:
        """Return the model's native sentence-embedding dimension."""

        dimension = self._model_instance().get_sentence_embedding_dimension()
        if not isinstance(dimension, int) or dimension <= 0:
            raise ValueError("model did not report a valid embedding dimension")
        return dimension

    @property
    def max_sequence_length(self) -> int | None:
        """Return the configured maximum sequence length when exposed."""

        value = getattr(self._model_instance(), "max_seq_length", None)
        return value if isinstance(value, int) and value > 0 else None

    @property
    def resolved_device(self) -> str:
        """Return the device selected by Sentence Transformers."""

        resolved = getattr(self._model_instance(), "device", None)
        return str(resolved or self._device or "unknown")

    @property
    def model_revision(self) -> str | None:
        """Return a locally available model revision without network access."""

        return _local_model_revision(self._model_instance())

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed non-empty document texts as normalized Python float lists."""

        if isinstance(texts, str):
            raise TypeError("texts must be a sequence of document strings, not a single string")
        if not texts:
            return []

        prepared_texts = list(texts)
        for index, text in enumerate(prepared_texts):
            if not text.strip():
                raise ValueError(f"document text at index {index} cannot be empty")

        encode_options: dict[str, object] = {
            "batch_size": self._batch_size,
            "normalize_embeddings": True,
            "convert_to_numpy": True,
        }
        if self._prompt is not None:
            encode_options["prompt"] = self._prompt
        embeddings = self._model_instance().encode(prepared_texts, **encode_options)
        return [_to_float_list(vector) for vector in embeddings]

    def embed_query(self, text: str) -> list[float]:
        """Embed one non-empty query as a normalized Python float list."""

        if not text.strip():
            raise ValueError("query text cannot be empty")
        return self.embed_documents([text])[0]

    def _model_instance(self) -> Any:
        if self._model is None:
            sentence_transformer = _sentence_transformer_class()
            options: dict[str, object] = {}
            configured_cache = os.environ.get(MODEL_CACHE_ENVIRONMENT_VARIABLE)
            if configured_cache:
                options["cache_folder"] = configured_cache
            if _environment_flag(OFFLINE_ENVIRONMENT_VARIABLE):
                options["local_files_only"] = True
            if self._device is not None:
                options["device"] = self._device
            self._model = sentence_transformer(self._model_name, **options)
        return self._model


def _sentence_transformer_class() -> type:
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer


def _environment_flag(name: str) -> bool:
    return os.environ.get(name, "").strip().casefold() in {"1", "true", "yes", "on"}


def _to_float_list(vector: object) -> list[float]:
    if hasattr(vector, "tolist"):
        vector = vector.tolist()
    return [float(value) for value in vector]


def _local_model_revision(model: object) -> str | None:
    """Best-effort cached revision lookup that never contacts a model hub."""

    try:
        first_module = model[0]  # type: ignore[index]
    except (IndexError, KeyError, TypeError):
        first_module = None

    candidates = (
        getattr(
            getattr(getattr(first_module, "auto_model", None), "config", None),
            "_commit_hash",
            None,
        ),
        getattr(getattr(first_module, "config", None), "_commit_hash", None),
        getattr(first_module, "model_name_or_path", None),
    )
    for candidate in candidates:
        if not isinstance(candidate, str) or not candidate.strip():
            continue
        snapshot = re.search(r"[\\/]snapshots[\\/]([^\\/]+)", candidate)
        return snapshot.group(1) if snapshot else candidate
    return None
