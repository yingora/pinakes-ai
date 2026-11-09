"""Persistent deployment configuration for the Pinakes end-user application."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping
from urllib.parse import urlparse

from pinakes.chunker import DEFAULT_MAX_CHUNK_CHARS, DEFAULT_OVERLAP_CHARS
from pinakes.embeddings import DEFAULT_EMBEDDING_MODEL
from pinakes.index_state import atomic_write_json
from pinakes.llm import DEFAULT_OLLAMA_MODEL, DEFAULT_OLLAMA_URL
from pinakes.reranking import DEFAULT_RERANKER_MODEL
from pinakes.vector_store import DEFAULT_COLLECTION_NAME


APP_CONFIG_SCHEMA_VERSION = "4"
LEGACY_APP_CONFIG_SCHEMA_VERSIONS = frozenset({"1", "2", "3"})
DEFAULT_CONFIG_PATH = Path(".pinakes/app-config.json")
CONFIG_PATH_ENVIRONMENT_VARIABLE = "PINAKES_CONFIG"
VALID_RETRIEVAL_MODES = frozenset({"reranked", "graph-reranked"})
VALID_VAULT_KINDS = frozenset({"laboratory", "demo"})


@dataclass(frozen=True)
class ApplicationConfig:
    """Settings shared by setup, indexing, retrieval, and local generation."""

    vault_path: Path | None = None
    vault_kind: str = "laboratory"
    runtime_root: Path = Path(".")
    collection_name: str = DEFAULT_COLLECTION_NAME
    embedding_model: str = DEFAULT_EMBEDDING_MODEL
    reranker_model: str = DEFAULT_RERANKER_MODEL
    ollama_model: str = DEFAULT_OLLAMA_MODEL
    ollama_url: str = DEFAULT_OLLAMA_URL
    retrieval_mode: str = "graph-reranked"
    include_extensionless: bool = False
    max_chunk_chars: int = DEFAULT_MAX_CHUNK_CHARS
    overlap_chars: int = DEFAULT_OVERLAP_CHARS
    top_k: int = 5
    candidate_k: int = 20
    rerank_candidate_k: int = 20
    graph_depth: int = 1
    max_context_chars: int = 12000
    fast_candidate_k: int = 40
    fast_evidence_k: int = 5
    fast_context_chars: int = 3000
    fast_num_predict: int = 160
    standard_candidate_k: int = 40
    standard_rerank_candidate_k: int = 20
    standard_evidence_k: int = 6
    standard_context_chars: int = 4800
    standard_num_predict: int = 320
    synthesis_candidate_k: int = 40
    synthesis_rerank_candidate_k: int = 20
    synthesis_evidence_k: int = 8
    synthesis_context_chars: int = 6000
    synthesis_num_predict: int = 384
    max_complementary_passes: int = 2
    integrated_candidate_retrieval_enabled: bool = False
    hierarchical_document_k: int = 3
    hierarchical_chunks_per_document: int = 3
    hierarchical_candidate_k: int = 9
    crossencoder_complement_k: int = 3
    ollama_keep_alive: str | None = "10m"
    ollama_timeout: float = 300.0
    temperature: float = 0.1
    coverage_enforcement_enabled: bool = False

    def __post_init__(self) -> None:
        root = _absolute_path(self.runtime_root)
        object.__setattr__(self, "runtime_root", root)
        if self.vault_path is not None:
            object.__setattr__(self, "vault_path", _absolute_path(self.vault_path))
        if self.vault_kind not in VALID_VAULT_KINDS:
            choices = ", ".join(sorted(VALID_VAULT_KINDS))
            raise ValueError(f"vault_kind must be one of: {choices}")

        for field_name in (
            "collection_name",
            "embedding_model",
            "reranker_model",
            "ollama_model",
            "ollama_url",
        ):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{field_name} cannot be empty")
            object.__setattr__(self, field_name, value.strip())

        normalized_url = self.ollama_url.rstrip("/")
        parsed_url = urlparse(normalized_url)
        if parsed_url.scheme not in {"http", "https"} or not parsed_url.netloc:
            raise ValueError("ollama_url must be a valid HTTP or HTTPS URL")
        object.__setattr__(self, "ollama_url", normalized_url)

        if self.retrieval_mode not in VALID_RETRIEVAL_MODES:
            choices = ", ".join(sorted(VALID_RETRIEVAL_MODES))
            raise ValueError(f"retrieval_mode must be one of: {choices}")
        for field_name in (
            "max_chunk_chars",
            "top_k",
            "candidate_k",
            "rerank_candidate_k",
            "max_context_chars",
            "fast_candidate_k",
            "fast_evidence_k",
            "fast_context_chars",
            "fast_num_predict",
            "standard_candidate_k",
            "standard_rerank_candidate_k",
            "standard_evidence_k",
            "standard_context_chars",
            "standard_num_predict",
            "synthesis_candidate_k",
            "synthesis_rerank_candidate_k",
            "synthesis_evidence_k",
            "synthesis_context_chars",
            "synthesis_num_predict",
            "hierarchical_document_k",
            "hierarchical_chunks_per_document",
            "hierarchical_candidate_k",
        ):
            if getattr(self, field_name) <= 0:
                raise ValueError(f"{field_name} must be greater than zero")
        if self.overlap_chars < 0:
            raise ValueError("overlap_chars cannot be negative")
        if self.graph_depth < 0:
            raise ValueError("graph_depth cannot be negative")
        if not 0 <= self.max_complementary_passes <= 2:
            raise ValueError("max_complementary_passes must be between zero and two")
        if not isinstance(self.integrated_candidate_retrieval_enabled, bool):
            raise ValueError(
                "integrated_candidate_retrieval_enabled must be a boolean"
            )
        if self.crossencoder_complement_k < 0:
            raise ValueError("crossencoder_complement_k cannot be negative")
        if self.crossencoder_complement_k > self.hierarchical_candidate_k:
            raise ValueError(
                "crossencoder_complement_k cannot exceed hierarchical_candidate_k"
            )
        if self.ollama_keep_alive is not None and not self.ollama_keep_alive.strip():
            raise ValueError("ollama_keep_alive cannot be empty")
        if not math.isfinite(self.ollama_timeout) or self.ollama_timeout <= 0:
            raise ValueError("ollama_timeout must be greater than zero")
        if not math.isfinite(self.temperature) or not 0 <= self.temperature <= 2:
            raise ValueError("temperature must be between 0 and 2")
        if not isinstance(self.coverage_enforcement_enabled, bool):
            raise ValueError("coverage_enforcement_enabled must be a boolean")

    @property
    def chunks_path(self) -> Path:
        return self.runtime_root / "output" / "chunks.json"

    @property
    def persist_dir(self) -> Path:
        return self.runtime_root / ".pinakes" / "index"

    @property
    def graph_path(self) -> Path:
        return self.runtime_root / ".pinakes" / "graph.json"

    @property
    def state_path(self) -> Path:
        return self.runtime_root / ".pinakes" / "index-state.json"

    @property
    def journal_path(self) -> Path:
        return self.runtime_root / ".pinakes" / "update-journal.json"

    @property
    def model_cache_dir(self) -> Path:
        """Return the deployment-owned Hugging Face cache directory."""

        return self.runtime_root / ".pinakes" / "models" / "huggingface"

    @property
    def startup_log_path(self) -> Path:
        return self.runtime_root / ".pinakes" / "logs" / "pinakes-startup.log"

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": APP_CONFIG_SCHEMA_VERSION,
            "vault_path": str(self.vault_path) if self.vault_path is not None else None,
            "vault_kind": self.vault_kind,
            "runtime_root": str(self.runtime_root),
            "collection_name": self.collection_name,
            "embedding_model": self.embedding_model,
            "reranker_model": self.reranker_model,
            "ollama_model": self.ollama_model,
            "ollama_url": self.ollama_url,
            "retrieval_mode": self.retrieval_mode,
            "include_extensionless": self.include_extensionless,
            "max_chunk_chars": self.max_chunk_chars,
            "overlap_chars": self.overlap_chars,
            "top_k": self.top_k,
            "candidate_k": self.candidate_k,
            "rerank_candidate_k": self.rerank_candidate_k,
            "graph_depth": self.graph_depth,
            "max_context_chars": self.max_context_chars,
            "fast_candidate_k": self.fast_candidate_k,
            "fast_evidence_k": self.fast_evidence_k,
            "fast_context_chars": self.fast_context_chars,
            "fast_num_predict": self.fast_num_predict,
            "standard_candidate_k": self.standard_candidate_k,
            "standard_rerank_candidate_k": self.standard_rerank_candidate_k,
            "standard_evidence_k": self.standard_evidence_k,
            "standard_context_chars": self.standard_context_chars,
            "standard_num_predict": self.standard_num_predict,
            "synthesis_candidate_k": self.synthesis_candidate_k,
            "synthesis_rerank_candidate_k": self.synthesis_rerank_candidate_k,
            "synthesis_evidence_k": self.synthesis_evidence_k,
            "synthesis_context_chars": self.synthesis_context_chars,
            "synthesis_num_predict": self.synthesis_num_predict,
            "max_complementary_passes": self.max_complementary_passes,
            "integrated_candidate_retrieval_enabled": self.integrated_candidate_retrieval_enabled,
            "hierarchical_document_k": self.hierarchical_document_k,
            "hierarchical_chunks_per_document": self.hierarchical_chunks_per_document,
            "hierarchical_candidate_k": self.hierarchical_candidate_k,
            "crossencoder_complement_k": self.crossencoder_complement_k,
            "ollama_keep_alive": self.ollama_keep_alive,
            "ollama_timeout": self.ollama_timeout,
            "temperature": self.temperature,
            "coverage_enforcement_enabled": self.coverage_enforcement_enabled,
        }

    @classmethod
    def from_dict(cls, value: object) -> "ApplicationConfig":
        if not isinstance(value, dict):
            raise ValueError("Application configuration must be a JSON object")
        schema_version = value.get("schema_version")
        if schema_version not in {
            APP_CONFIG_SCHEMA_VERSION,
            *LEGACY_APP_CONFIG_SCHEMA_VERSIONS,
        }:
            raise ValueError(
                "Unsupported application configuration schema version "
                f"{schema_version!r}"
            )
        vault_value = value.get("vault_path")
        if vault_value is not None and not isinstance(vault_value, str):
            raise ValueError("vault_path must be a string or null")
        defaults = cls()
        return cls(
            vault_path=Path(vault_value) if vault_value else None,
            vault_kind=(
                _string(value, "vault_kind")
                if schema_version != "1"
                else "laboratory"
            ),
            runtime_root=Path(_string(value, "runtime_root")),
            collection_name=_string(value, "collection_name"),
            embedding_model=_string(value, "embedding_model"),
            reranker_model=_string(value, "reranker_model"),
            ollama_model=_string(value, "ollama_model"),
            ollama_url=_string(value, "ollama_url"),
            retrieval_mode=_string(value, "retrieval_mode"),
            include_extensionless=_boolean(value, "include_extensionless"),
            max_chunk_chars=_integer(value, "max_chunk_chars"),
            overlap_chars=_integer(value, "overlap_chars"),
            top_k=_integer(value, "top_k"),
            candidate_k=_integer(value, "candidate_k"),
            rerank_candidate_k=_integer(value, "rerank_candidate_k"),
            graph_depth=_integer(value, "graph_depth"),
            max_context_chars=_integer(value, "max_context_chars"),
            fast_candidate_k=_optional_integer(value, "fast_candidate_k", defaults.fast_candidate_k),
            fast_evidence_k=_optional_integer(value, "fast_evidence_k", defaults.fast_evidence_k),
            fast_context_chars=_optional_integer(value, "fast_context_chars", defaults.fast_context_chars),
            fast_num_predict=_optional_integer(value, "fast_num_predict", defaults.fast_num_predict),
            standard_candidate_k=_optional_integer(value, "standard_candidate_k", defaults.standard_candidate_k),
            standard_rerank_candidate_k=_optional_integer(value, "standard_rerank_candidate_k", defaults.standard_rerank_candidate_k),
            standard_evidence_k=_optional_integer(value, "standard_evidence_k", defaults.standard_evidence_k),
            standard_context_chars=_optional_integer(value, "standard_context_chars", defaults.standard_context_chars),
            standard_num_predict=_optional_integer(value, "standard_num_predict", defaults.standard_num_predict),
            synthesis_candidate_k=_optional_integer(value, "synthesis_candidate_k", defaults.synthesis_candidate_k),
            synthesis_rerank_candidate_k=_optional_integer(value, "synthesis_rerank_candidate_k", defaults.synthesis_rerank_candidate_k),
            synthesis_evidence_k=_optional_integer(value, "synthesis_evidence_k", defaults.synthesis_evidence_k),
            synthesis_context_chars=_optional_integer(value, "synthesis_context_chars", defaults.synthesis_context_chars),
            synthesis_num_predict=_optional_integer(value, "synthesis_num_predict", defaults.synthesis_num_predict),
            max_complementary_passes=_optional_integer(value, "max_complementary_passes", defaults.max_complementary_passes),
            integrated_candidate_retrieval_enabled=_optional_boolean(
                value,
                "integrated_candidate_retrieval_enabled",
                defaults.integrated_candidate_retrieval_enabled,
            ),
            hierarchical_document_k=_optional_integer(
                value,
                "hierarchical_document_k",
                defaults.hierarchical_document_k,
            ),
            hierarchical_chunks_per_document=_optional_integer(
                value,
                "hierarchical_chunks_per_document",
                defaults.hierarchical_chunks_per_document,
            ),
            hierarchical_candidate_k=_optional_integer(
                value,
                "hierarchical_candidate_k",
                defaults.hierarchical_candidate_k,
            ),
            crossencoder_complement_k=_optional_integer(
                value,
                "crossencoder_complement_k",
                defaults.crossencoder_complement_k,
            ),
            ollama_keep_alive=_optional_nullable_string(value, "ollama_keep_alive", defaults.ollama_keep_alive),
            ollama_timeout=_number(value, "ollama_timeout"),
            temperature=_number(value, "temperature"),
            coverage_enforcement_enabled=_optional_boolean(
                value,
                "coverage_enforcement_enabled",
                defaults.coverage_enforcement_enabled,
            ),
        )


def default_config_path() -> Path:
    """Return the deployment-selected config location without creating it."""

    configured = os.environ.get(CONFIG_PATH_ENVIRONMENT_VARIABLE)
    return Path(configured).expanduser() if configured else DEFAULT_CONFIG_PATH


def load_application_config(path: Path | str | None = None) -> ApplicationConfig:
    """Load persistent settings, or an unconfigured deployment when absent."""

    input_path = Path(path or default_config_path()).expanduser()
    if not input_path.exists():
        return ApplicationConfig(runtime_root=Path.cwd())
    try:
        import json

        payload = json.loads(input_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError) as exc:
        raise ValueError(f"Could not read application configuration: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Could not parse application configuration: {exc.msg}"
        ) from exc
    return ApplicationConfig.from_dict(payload)


def save_application_config(
    config: ApplicationConfig,
    path: Path | str | None = None,
) -> Path:
    """Persist validated settings atomically and return the resolved path."""

    output = Path(path or default_config_path()).expanduser()
    atomic_write_json(output, config.to_dict())
    return output.resolve()


def _absolute_path(value: Path | str) -> Path:
    if not isinstance(value, (Path, str)):
        raise TypeError("path values must be strings or Path objects")
    return Path(value).expanduser().resolve()


def _string(value: Mapping[object, object], key: str) -> str:
    item = value.get(key)
    if not isinstance(item, str) or not item.strip():
        raise ValueError(f"Configuration field {key!r} must be a non-empty string")
    return item


def _integer(value: Mapping[object, object], key: str) -> int:
    item = value.get(key)
    if not isinstance(item, int) or isinstance(item, bool):
        raise ValueError(f"Configuration field {key!r} must be an integer")
    return item


def _number(value: Mapping[object, object], key: str) -> float:
    item = value.get(key)
    if not isinstance(item, (int, float)) or isinstance(item, bool):
        raise ValueError(f"Configuration field {key!r} must be a number")
    return float(item)


def _boolean(value: Mapping[object, object], key: str) -> bool:
    item = value.get(key)
    if not isinstance(item, bool):
        raise ValueError(f"Configuration field {key!r} must be a boolean")
    return item


def _optional_integer(
    value: Mapping[object, object], key: str, default: int
) -> int:
    return _integer(value, key) if key in value else default


def _optional_boolean(
    value: Mapping[object, object], key: str, default: bool
) -> bool:
    return _boolean(value, key) if key in value else default


def _optional_nullable_string(
    value: Mapping[object, object], key: str, default: str | None
) -> str | None:
    if key not in value:
        return default
    item = value.get(key)
    if item is None:
        return None
    if not isinstance(item, str) or not item.strip():
        raise ValueError(f"Configuration field {key!r} must be text or null")
    return item.strip()


__all__ = [
    "APP_CONFIG_SCHEMA_VERSION",
    "ApplicationConfig",
    "CONFIG_PATH_ENVIRONMENT_VARIABLE",
    "VALID_VAULT_KINDS",
    "default_config_path",
    "load_application_config",
    "save_application_config",
]
