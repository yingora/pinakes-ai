"""Deterministic relation intent, document scope, and bounded reranking."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from pathlib import PurePosixPath

from pinakes.models import Chunk
from pinakes.retrieval import Retriever
from pinakes.vector_store import SearchResult


MAX_ROLE_SCOPE_BONUS = 0.80
MAX_ROLE_SCOPE_PENALTY = -0.15
DEFAULT_ROLE_SCOPE_CANDIDATE_K = 20
DEFAULT_MAX_CHUNKS_PER_SOURCE = 2
MAX_DIRECT_RELATION_SUPPLEMENTS = 8
ROLE_SCOPE_PREFILTER_MIN_CANDIDATE_K = 40
ROLE_SCOPE_PREFILTER_SCORE_SCALE = 0.02


class RelationIntent(str, Enum):
    """Small extensible set of human-role relations expressed by questions."""

    OWNERSHIP = "ownership"
    OPERATION = "operation"
    EXPERTISE = "expertise"
    MAINTENANCE = "maintenance"
    SUPERVISION = "supervision"
    CALIBRATION = "calibration"
    RESPONSIBILITY = "responsibility"
    UNKNOWN = "unknown"


class EntityScope(str, Enum):
    """Entity/document scopes that are stable across ordinary lab Vaults."""

    PROJECT = "project"
    EQUIPMENT = "equipment"
    PROTOCOL = "protocol"
    CODE = "code"
    DATASET = "dataset"
    PERSON = "person"
    MEETING = "meeting"
    ADMIN = "admin"
    GENERAL = "general"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class QueryIntent:
    """Normalized requested relations and the entity scopes they apply to."""

    relations: tuple[RelationIntent, ...]
    target_scopes: tuple[EntityScope, ...]
    target_entities: tuple[str, ...] = ()

    @property
    def known(self) -> bool:
        return bool(self.relations) and self.relations != (RelationIntent.UNKNOWN,)

    @property
    def retrieval_actionable(self) -> bool:
        """Whether one conservative score adjustment can represent this query."""

        return self.known and len(self.relations) == 1 and len(self.target_scopes) == 1


@dataclass(frozen=True)
class RelationEvidence:
    """One transparent relation cue attached to its declaring scope."""

    relation: RelationIntent
    scope: EntityScope
    direct: bool
    text: str


@dataclass(frozen=True)
class DocumentSemantics:
    """Lightweight semantic metadata inferred without changing a chunk."""

    scope: EntityScope
    entity_name: str | None
    scope_basis: str
    relation_evidence: tuple[RelationEvidence, ...]
    declared_relation_lines: tuple[str, ...]
    entity_aliases: tuple[str, ...] = ()


@dataclass(frozen=True)
class RoleScopeDiagnostic:
    """Auditable score/rank transition for one candidate."""

    chunk_id: str
    source_path: str
    query_relations: tuple[str, ...]
    query_target_scopes: tuple[str, ...]
    document_scope: str
    entity_name: str | None
    entity_match: str
    relation_match: str
    scope_match: str
    existing_score: float
    existing_rank: int
    adjustment: float
    base_score_component: float
    final_score: float
    final_rank: int


_RELATION_CLAUSE_RE = re.compile(
    r"(?:who\s+owns|owner\s+of|hands[- ]on\s+expert\s+for|"
    r"who\s+(?:is\s+)?responsible\s+for|who\s+maintains?|"
    r"who\s+operates?|who\s+supervises?)\s+"
    r"(.+?)(?=(?:,?\s+(?:and\s+)?(?:who|which)\b)|[?.;]|$)",
    re.IGNORECASE,
)
_FIELD_RE = re.compile(
    r"^\s*(?:[-*]\s*)?(?:\*\*)?"
    r"([A-Za-z][A-Za-z0-9 /_()\-]{0,48}?)(?:\*\*)?\s*:\s*(\S.*)$"
)
_NUMBERED_SECTION_RE = re.compile(r"^\d+[-_ ]*")

_SCOPE_ALIASES: dict[EntityScope, tuple[str, ...]] = {
    EntityScope.PROJECT: ("project", "projects"),
    EntityScope.EQUIPMENT: (
        "equipment",
        "instrument",
        "camera",
        "stage",
        "setup",
        "bench",
        "microscope",
        "sensor",
        "device",
        "laser",
        "panel",
        "meter",
    ),
    EntityScope.PROTOCOL: ("protocol", "protocols", "procedure", "workflow"),
    EntityScope.CODE: (
        "code",
        "repository",
        "repo",
        "software",
        "package",
        "library",
    ),
    EntityScope.DATASET: (
        "dataset",
        "datasets",
        "data set",
        "corpus",
        "data catalog",
    ),
    EntityScope.PERSON: ("person", "people", "profile"),
    EntityScope.MEETING: ("meeting", "weekly note", "meeting note"),
    EntityScope.ADMIN: ("admin", "administration", "policy"),
}

_TYPE_MARKERS: tuple[tuple[re.Pattern[str], EntityScope], ...] = (
    (re.compile(r"(?im)^\s*(?:\*\*)?project id(?:\*\*)?\s*:"), EntityScope.PROJECT),
    (re.compile(r"(?im)^\s*(?:\*\*)?equipment id(?:\*\*)?\s*:"), EntityScope.EQUIPMENT),
    (re.compile(r"(?im)^\s*(?:\*\*)?protocol id(?:\*\*)?\s*:"), EntityScope.PROTOCOL),
    (re.compile(r"(?im)^\s*(?:\*\*)?code id(?:\*\*)?\s*:"), EntityScope.CODE),
    (re.compile(r"(?im)^\s*(?:\*\*)?dataset id(?:\*\*)?\s*:"), EntityScope.DATASET),
)

_COMPATIBLE_RELATIONS = frozenset(
    {
        (RelationIntent.OPERATION, RelationIntent.EXPERTISE),
        (RelationIntent.EXPERTISE, RelationIntent.OPERATION),
        (RelationIntent.RESPONSIBILITY, RelationIntent.OPERATION),
        (RelationIntent.RESPONSIBILITY, RelationIntent.EXPERTISE),
        (RelationIntent.RESPONSIBILITY, RelationIntent.CALIBRATION),
    }
)


def normalize_query_intent(question: str) -> QueryIntent:
    """Normalize a question with deterministic, uncertainty-preserving rules."""

    normalized = " ".join(question.casefold().split())
    if not normalized:
        return QueryIntent((RelationIntent.UNKNOWN,), (), ())

    relations: list[RelationIntent] = []
    human_relation_question = re.search(
        r"\bwho\b|\bwhich\s+(?:person|people|expert|operator|owner|maintainer)\b",
        normalized,
    ) is not None
    _append_if(relations, RelationIntent.OWNERSHIP, _contains_any(normalized, (
        r"\bwho\s+owns?\b",
        r"\bowner\s+of\b",
        r"\bownership\b",
        r"\badministrative\s+owner\b",
    )))
    _append_if(relations, RelationIntent.EXPERTISE, _contains_any(normalized, (
        r"\bhands[- ]on\s+expert\b",
        r"\bpractical\s+(?:expert|contact)\b",
        r"\bcurrent\s+expert\b",
        r"\bwho\s+should\s+i\s+ask\s+to\s+run\b",
    )))
    _append_if(relations, RelationIntent.MAINTENANCE, _contains_any(normalized, (
        r"\bmaintain(?:s|er|ers|ed|ing)?\b",
        r"\bmaintenance\s+(?:owner|contact|responsibility)\b",
    )))
    _append_if(relations, RelationIntent.SUPERVISION, _contains_any(normalized, (
        r"\bsupervis(?:e|es|ed|ing|or)\b",
    )))
    calibration_requested = _contains_any(normalized, (
        r"\bcalibrat(?:e|es|ed|ing|ion|ions)\b",
        r"\boptical\s+geometry\b",
        r"\bflat[- ]field\s+validation\b",
    ))
    _append_if(
        relations,
        RelationIntent.CALIBRATION,
        calibration_requested and human_relation_question,
    )
    operation_requested = _contains_any(normalized, (
        r"\boperat(?:e|es|ed|ing|or)\b",
        r"\brun(?:s|ning)?\s+(?:the\s+)?(?:setup|bench|instrument|acquisition)\b",
        r"\bacquisition\s+sequence\b",
        r"\bfile\s+checks?\b",
        r"\brun[- ]level\s+checks?\b",
    ))
    _append_if(
        relations,
        RelationIntent.OPERATION,
        operation_requested and human_relation_question,
    )
    responsibility_requested = _contains_any(normalized, (
        r"\bresponsible\s+(?:person\s+)?for\b",
        r"\bwho\s+is\s+responsible\b",
        r"\bresponsibility\b",
    ))
    if responsibility_requested and not (calibration_requested or operation_requested):
        _append_if(relations, RelationIntent.RESPONSIBILITY, True)

    if not relations:
        return QueryIntent((RelationIntent.UNKNOWN,), (), ())

    target_texts = [match.group(1) for match in _RELATION_CLAUSE_RE.finditer(question)]
    scopes = _scopes_in_text(" ".join(target_texts) if target_texts else normalized)
    if not scopes and RelationIntent.MAINTENANCE in relations:
        scopes = [EntityScope.CODE]
    entities = tuple(
        dict.fromkeys(
            entity
            for value in target_texts
            if (entity := _normalize_entity_phrase(value))
        )
    )
    return QueryIntent(tuple(relations), tuple(scopes), entities)


def focused_relation_query(question: str) -> str:
    """Return only explicit requested-relation clauses, or the original query."""

    clauses = [match.group(0).strip() for match in _RELATION_CLAUSE_RE.finditer(question)]
    return " and ".join(clauses) if clauses else question


def infer_document_semantics(chunk: Chunk) -> DocumentSemantics:
    """Infer scope and relation declarations from stable chunk metadata/content."""

    scope, basis = _document_scope(chunk)
    entity_name = chunk.title.strip() or PurePosixPath(chunk.source_path).stem or None
    entity_aliases = _entity_aliases(chunk, entity_name)
    evidence: list[RelationEvidence] = []
    declared_lines: list[str] = []

    for raw_line in chunk.text.splitlines():
        match = _FIELD_RE.match(raw_line)
        if match is None:
            continue
        relation = _field_relation(match.group(1))
        if relation is None:
            continue
        line = raw_line.strip()
        field_scope = _scope_from_label(match.group(1)) or scope
        item = RelationEvidence(relation, field_scope, True, line)
        if item not in evidence:
            evidence.append(item)
        if line not in declared_lines:
            declared_lines.append(line)

    normalized = " ".join(chunk.text.casefold().split())
    _add_text_evidence(
        evidence,
        normalized,
        RelationIntent.OWNERSHIP,
        EntityScope.PROJECT,
        r"\bproject\s+owner\b",
        "project owner",
    )
    _add_text_evidence(
        evidence,
        normalized,
        RelationIntent.OWNERSHIP,
        EntityScope.PROTOCOL,
        r"\bprotocol\s+owner\b",
        "protocol owner",
    )
    _add_text_evidence(
        evidence,
        normalized,
        RelationIntent.MAINTENANCE,
        EntityScope.CODE,
        r"\b(?:software|code|repository)\s+maintainer\b|\bmaintains?\s+(?:the\s+)?(?:code|repository|software)\b",
        "code maintenance",
    )
    _add_text_evidence(
        evidence,
        normalized,
        RelationIntent.EXPERTISE,
        scope,
        r"\bhands[- ]on\s+expert\b|\bpractical\s+(?:expert|contact)\b",
        "practical expertise",
    )
    _add_text_evidence(
        evidence,
        normalized,
        RelationIntent.OPERATION,
        scope,
        r"\boperat(?:e|es|ed|ing|or)\b|\bacquisition\s+sequence\b|\bfile\s+checks?\b|\brun[- ]level\s+checks?\b",
        "operation responsibility",
    )
    _add_text_evidence(
        evidence,
        normalized,
        RelationIntent.CALIBRATION,
        scope,
        r"\bcalibrat(?:e|es|ed|ing|ion|ions)\b|\boptical\s+geometry\b|\bflat[- ]field\s+validation\b",
        "calibration responsibility",
    )
    _add_text_evidence(
        evidence,
        normalized,
        RelationIntent.OWNERSHIP,
        scope,
        r"\bowns?\b",
        "ownership statement",
    )
    _add_text_evidence(
        evidence,
        normalized,
        RelationIntent.RESPONSIBILITY,
        scope,
        r"\bresponsible\s+for\b|\bmain\s+responsibilities\b",
        "responsibility statement",
    )

    return DocumentSemantics(
        scope=scope,
        entity_name=entity_name,
        scope_basis=basis,
        relation_evidence=tuple(evidence),
        declared_relation_lines=tuple(declared_lines),
        entity_aliases=entity_aliases,
    )


def role_scope_adjustment(
    intent: QueryIntent,
    semantics: DocumentSemantics,
) -> tuple[float, str, str, str]:
    """Return one bounded additive signal plus human-readable match labels."""

    if not intent.known:
        return 0.0, "unknown", "unknown", "unknown"

    scope_match = _scope_match(intent, semantics)
    entity_match = _entity_match(intent, semantics)
    eligible = tuple(
        item
        for item in semantics.relation_evidence
        if _evidence_scope_is_eligible(intent, semantics, item)
    )
    exact_matches = {
        requested
        for requested in intent.relations
        if any(item.relation == requested for item in eligible)
    }
    compatible_matches = {
        requested
        for requested in intent.relations
        if requested not in exact_matches
        and any((requested, item.relation) in _COMPATIBLE_RELATIONS for item in eligible)
    }

    direct_matches = {
        requested
        for requested in exact_matches
        if any(item.relation == requested and item.direct for item in eligible)
    }
    if direct_matches == set(intent.relations):
        relation_match = "direct"
        relation_bonus = 0.35
    elif exact_matches == set(intent.relations):
        relation_match = "textual"
        relation_bonus = 0.18
    elif exact_matches:
        relation_match = "partial"
        relation_bonus = 0.22
    elif compatible_matches:
        relation_match = "compatible"
        relation_bonus = 0.15
    else:
        relation_match = "none"
        relation_bonus = 0.0

    if intent.target_scopes:
        if scope_match == "match":
            scope_bonus = 0.10
        elif scope_match == "mismatch":
            scope_bonus = MAX_ROLE_SCOPE_PENALTY
            relation_bonus = 0.0
        else:
            scope_bonus = 0.0
            relation_bonus = 0.0
    else:
        scope_bonus = 0.0

    if intent.target_entities:
        if entity_match == "exact":
            entity_bonus = 0.35
        elif entity_match == "partial":
            entity_bonus = MAX_ROLE_SCOPE_PENALTY
        elif entity_match == "mismatch":
            entity_bonus = MAX_ROLE_SCOPE_PENALTY
            relation_bonus = 0.0
            scope_bonus = 0.0
        else:
            entity_bonus = 0.0
            relation_bonus = 0.0
    else:
        entity_bonus = 0.0

    adjustment = min(
        MAX_ROLE_SCOPE_BONUS,
        max(
            MAX_ROLE_SCOPE_PENALTY,
            relation_bonus + scope_bonus + entity_bonus,
        ),
    )
    return adjustment, relation_match, scope_match, entity_match


class RoleScopeAwareRetriever:
    """Conservatively adjust an existing ranking using relation/scope evidence."""

    def __init__(
        self,
        base_retriever: Retriever,
        *,
        candidate_k: int = DEFAULT_ROLE_SCOPE_CANDIDATE_K,
        adjustment_scale: float = 1.0,
        focus_relation_clause: bool = False,
        normalize_base_scores: bool = False,
        max_chunks_per_source: int = DEFAULT_MAX_CHUNKS_PER_SOURCE,
        supplemental_chunks: Sequence[Chunk] = (),
    ) -> None:
        if candidate_k <= 0:
            raise ValueError("candidate_k must be greater than zero")
        if not math.isfinite(adjustment_scale) or not 0 < adjustment_scale <= 1:
            raise ValueError("adjustment_scale must be finite and in (0, 1]")
        if max_chunks_per_source <= 0:
            raise ValueError("max_chunks_per_source must be greater than zero")
        self._base_retriever = base_retriever
        self._candidate_k = candidate_k
        self._adjustment_scale = adjustment_scale
        self._focus_relation_clause = focus_relation_clause
        self._normalize_base_scores = normalize_base_scores
        self._max_chunks_per_source = max_chunks_per_source
        self._supplemental_chunks = tuple(supplemental_chunks)
        self._last_intent = QueryIntent((RelationIntent.UNKNOWN,), (), ())
        self._last_diagnostics: tuple[RoleScopeDiagnostic, ...] = ()

    def search(self, query: str, *, top_k: int = 5) -> list[SearchResult]:
        if not query.strip():
            raise ValueError("query cannot be empty")
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero")

        intent = normalize_query_intent(query)
        self._last_intent = intent
        if not intent.retrieval_actionable:
            results = self._base_retriever.search(query, top_k=top_k)
            self._last_diagnostics = _zero_adjustment_diagnostics(intent, results)
            return results

        base_query = focused_relation_query(query) if self._focus_relation_clause else query
        candidates = self._base_retriever.search(
            base_query,
            top_k=max(self._candidate_k, top_k),
        )
        candidates = _supplement_direct_relation_candidates(
            intent,
            candidates,
            self._supplemental_chunks,
        )
        base_score_components = _base_score_components(
            candidates,
            normalize=self._normalize_base_scores,
        )
        prepared: list[tuple[SearchResult, int, float, str, str, DocumentSemantics]] = []
        entity_matches: dict[str, str] = {}
        components: dict[str, float] = {}
        for existing_rank, (result, base_component) in enumerate(
            zip(candidates, base_score_components, strict=True),
            start=1,
        ):
            semantics = infer_document_semantics(result.chunk)
            adjustment, relation_match, scope_match, entity_match = role_scope_adjustment(
                intent,
                semantics,
            )
            adjustment *= self._adjustment_scale
            if not math.isfinite(result.score):
                raise ValueError("base retrieval scores must be finite")
            prepared.append(
                (
                    SearchResult(result.chunk, base_component + adjustment),
                    existing_rank,
                    adjustment,
                    relation_match,
                    scope_match,
                    semantics,
                )
            )
            entity_matches[result.chunk.chunk_id] = entity_match
            components[result.chunk.chunk_id] = base_component
        prepared.sort(key=lambda item: (-item[0].score, item[1], item[0].chunk.chunk_id))
        prepared = _diversified_order(prepared, self._max_chunks_per_source)
        final_rank_by_id = {
            item[0].chunk.chunk_id: rank for rank, item in enumerate(prepared, start=1)
        }
        self._last_diagnostics = tuple(
            RoleScopeDiagnostic(
                chunk_id=item[0].chunk.chunk_id,
                source_path=item[0].chunk.source_path,
                query_relations=tuple(value.value for value in intent.relations),
                query_target_scopes=tuple(value.value for value in intent.target_scopes),
                document_scope=item[5].scope.value,
                entity_name=item[5].entity_name,
                entity_match=entity_matches[item[0].chunk.chunk_id],
                relation_match=item[3],
                scope_match=item[4],
                existing_score=candidates[item[1] - 1].score,
                existing_rank=item[1],
                adjustment=item[2],
                base_score_component=components[item[0].chunk.chunk_id],
                final_score=item[0].score,
                final_rank=final_rank_by_id[item[0].chunk.chunk_id],
            )
            for item in sorted(prepared, key=lambda value: value[1])
        )
        return [item[0] for item in prepared[:top_k]]

    @property
    def last_intent(self) -> QueryIntent:
        return self._last_intent

    @property
    def last_diagnostics(self) -> tuple[RoleScopeDiagnostic, ...]:
        return self._last_diagnostics

    @property
    def graph_diagnostics(self) -> tuple[object, ...]:
        return tuple(getattr(self._base_retriever, "graph_diagnostics", ()))

    @property
    def graph_summary(self) -> object | None:
        return getattr(self._base_retriever, "graph_summary", None)


def _append_if(
    values: list[RelationIntent],
    relation: RelationIntent,
    condition: bool,
) -> None:
    if condition and relation not in values:
        values.append(relation)


def _contains_any(text: str, patterns: Sequence[str]) -> bool:
    return any(re.search(pattern, text) is not None for pattern in patterns)


def _scopes_in_text(text: str) -> list[EntityScope]:
    normalized = " ".join(text.casefold().split())
    found: list[EntityScope] = []
    for scope, aliases in _SCOPE_ALIASES.items():
        if any(re.search(rf"\b{re.escape(alias)}\b", normalized) for alias in aliases):
            found.append(scope)
    return found


def _document_scope(chunk: Chunk) -> tuple[EntityScope, str]:
    source_parts = PurePosixPath(chunk.source_path.replace("\\", "/")).parts
    if (
        source_parts
        and _scope_from_metadata_value(source_parts[0]) is EntityScope.PROJECT
        and any(part.casefold() in {"result", "results"} for part in source_parts[1:-1])
    ):
        return EntityScope.GENERAL, "source_subtype"
    for value, basis in (
        (chunk.doc_type, "doc_type"),
        (chunk.vault_section, "vault_section"),
        (PurePosixPath(chunk.source_path.replace("\\", "/")).parts[0], "source_path"),
    ):
        scope = _scope_from_metadata_value(value)
        if scope is not None:
            return scope, basis
    for pattern, scope in _TYPE_MARKERS:
        if pattern.search(chunk.text):
            return scope, "content_type_marker"
    return EntityScope.UNKNOWN, "unavailable"


def _scope_from_metadata_value(value: str) -> EntityScope | None:
    normalized = _NUMBERED_SECTION_RE.sub("", value.strip().casefold())
    normalized = normalized.replace("_", " ").replace("-", " ")
    for scope, aliases in _SCOPE_ALIASES.items():
        if normalized in aliases or any(alias in normalized for alias in aliases):
            return scope
    if normalized == "general":
        return None
    return None


def _field_relation(label: str) -> RelationIntent | None:
    normalized = re.sub(r"[^a-z0-9]+", " ", label.casefold()).strip()
    if "hands on expert" in normalized or normalized.endswith("expert"):
        return RelationIntent.EXPERTISE
    if "maintainer" in normalized or "maintenance contact" in normalized:
        return RelationIntent.MAINTENANCE
    if "supervisor" in normalized:
        return RelationIntent.SUPERVISION
    if "operator" in normalized:
        return RelationIntent.OPERATION
    if "calibration" in normalized and (
        "owner" in normalized or "responsib" in normalized
    ):
        return RelationIntent.CALIBRATION
    if "owner" in normalized or "ownership" in normalized:
        return RelationIntent.OWNERSHIP
    if "responsible" in normalized:
        return RelationIntent.RESPONSIBILITY
    return None


def _scope_from_label(label: str) -> EntityScope | None:
    scopes = _scopes_in_text(label)
    return scopes[0] if len(scopes) == 1 else None


def _add_text_evidence(
    evidence: list[RelationEvidence],
    text: str,
    relation: RelationIntent,
    scope: EntityScope,
    pattern: str,
    label: str,
) -> None:
    if re.search(pattern, text) is None:
        return
    item = RelationEvidence(relation, scope, False, label)
    if item not in evidence:
        evidence.append(item)


def _scope_match(intent: QueryIntent, semantics: DocumentSemantics) -> str:
    if not intent.target_scopes:
        return "unknown"
    targets = set(intent.target_scopes)
    if semantics.scope in targets:
        return "match"
    if any(item.scope in targets for item in semantics.relation_evidence):
        return "match"
    if semantics.scope in {EntityScope.UNKNOWN, EntityScope.GENERAL}:
        return "unknown"
    return "mismatch"


def _entity_match(intent: QueryIntent, semantics: DocumentSemantics) -> str:
    if not intent.target_entities:
        return "unknown"
    if (
        semantics.scope is EntityScope.UNKNOWN
        and semantics.scope_basis == "unavailable"
        and not semantics.relation_evidence
    ):
        return "unknown"
    aliases = set(semantics.entity_aliases)
    if not aliases:
        return "unknown"
    if any(target in aliases for target in intent.target_entities):
        return "exact"
    for target in intent.target_entities:
        target_tokens = set(target.split())
        if target_tokens and any(target_tokens <= set(alias.split()) for alias in aliases):
            return "partial"
    return "mismatch"


def _evidence_scope_is_eligible(
    intent: QueryIntent,
    semantics: DocumentSemantics,
    evidence: RelationEvidence,
) -> bool:
    if not intent.target_scopes:
        return True
    targets = set(intent.target_scopes)
    return evidence.scope in targets or (
        semantics.scope in targets
        and evidence.scope in {semantics.scope, EntityScope.UNKNOWN, EntityScope.GENERAL}
    )


def _zero_adjustment_diagnostics(
    intent: QueryIntent,
    results: Sequence[SearchResult],
) -> tuple[RoleScopeDiagnostic, ...]:
    diagnostics: list[RoleScopeDiagnostic] = []
    for rank, result in enumerate(results, start=1):
        semantics = infer_document_semantics(result.chunk)
        diagnostics.append(
            RoleScopeDiagnostic(
                chunk_id=result.chunk.chunk_id,
                source_path=result.chunk.source_path,
                query_relations=tuple(value.value for value in intent.relations),
                query_target_scopes=tuple(value.value for value in intent.target_scopes),
                document_scope=semantics.scope.value,
                entity_name=semantics.entity_name,
                entity_match="unknown",
                relation_match="unknown",
                scope_match="unknown",
                existing_score=float(result.score),
                existing_rank=rank,
                adjustment=0.0,
                base_score_component=float(result.score),
                final_score=float(result.score),
                final_rank=rank,
            )
        )
    return tuple(diagnostics)


def _normalize_entity_phrase(value: str) -> str:
    normalized = re.sub(r"[^a-z0-9]+", " ", value.casefold())
    stop_words = {
        "a",
        "an",
        "and",
        "or",
        "versus",
        "the",
        "this",
        "that",
        "its",
        "our",
        "my",
        "project",
        "projects",
        "equipment",
        "instrument",
        "camera",
        "stage",
        "setup",
        "bench",
        "protocol",
        "procedure",
        "code",
        "repository",
        "repo",
        "software",
        "dataset",
        "person",
        "meeting",
        "scope",
        "decision",
        "decisions",
        "responsibility",
        "responsibilities",
        "laser",
        "acquisition",
        "reconstruction",
        "geometry",
        "optical",
        "validation",
        "checks",
        "check",
        "rules",
        "rule",
        "source",
        "what",
        "when",
        "which",
        "who",
        "is",
        "are",
        "applies",
        "apply",
        "needs",
        "need",
        "same",
        "main",
        "for",
        "from",
        "to",
        "of",
    }
    return " ".join(token for token in normalized.split() if token not in stop_words)


def _entity_aliases(chunk: Chunk, entity_name: str | None) -> tuple[str, ...]:
    source_parts = PurePosixPath(chunk.source_path.replace("\\", "/")).parts
    values = [entity_name or "", PurePosixPath(chunk.source_path).stem]
    values.extend(source_parts[1:-1])
    aliases: list[str] = []
    for value in values:
        normalized = re.sub(r"[^a-z0-9]+", " ", value.casefold()).strip()
        if normalized and normalized not in {"overview", "index", "result", "results"}:
            aliases.append(normalized)
    return tuple(dict.fromkeys(aliases))


def _base_score_components(
    candidates: Sequence[SearchResult],
    *,
    normalize: bool,
) -> list[float]:
    scores = [float(result.score) for result in candidates]
    if not normalize or not scores:
        return scores
    high = max(scores)
    low = min(scores)
    if high == low:
        return [1.0 for _ in scores]
    return [(score - low) / (high - low) for score in scores]


def _diversified_order(
    prepared: Sequence[tuple[SearchResult, int, float, str, str, DocumentSemantics]],
    max_chunks_per_source: int,
) -> list[tuple[SearchResult, int, float, str, str, DocumentSemantics]]:
    selected: list[tuple[SearchResult, int, float, str, str, DocumentSemantics]] = []
    deferred: list[tuple[SearchResult, int, float, str, str, DocumentSemantics]] = []
    counts: dict[str, int] = {}
    for item in prepared:
        source = item[0].chunk.source_path.replace("\\", "/").casefold()
        if counts.get(source, 0) >= max_chunks_per_source:
            deferred.append(item)
            continue
        counts[source] = counts.get(source, 0) + 1
        selected.append(item)
    return [*selected, *deferred]


def _supplement_direct_relation_candidates(
    intent: QueryIntent,
    candidates: Sequence[SearchResult],
    chunks: Sequence[Chunk],
) -> list[SearchResult]:
    prepared = list(candidates)
    if not chunks or not intent.retrieval_actionable or not intent.target_entities:
        return prepared
    existing_ids = {result.chunk.chunk_id for result in prepared}
    floor_score = min((float(result.score) for result in prepared), default=0.0)
    additions: list[Chunk] = []
    for chunk in chunks:
        if chunk.chunk_id in existing_ids:
            continue
        semantics = infer_document_semantics(chunk)
        _, relation_match, scope_match, entity_match = role_scope_adjustment(
            intent,
            semantics,
        )
        if (
            relation_match == "direct"
            and scope_match == "match"
            and entity_match == "exact"
        ):
            additions.append(chunk)
    additions.sort(
        key=lambda chunk: (
            chunk.source_path.replace("\\", "/").casefold(),
            chunk.start_line,
            chunk.chunk_id,
        )
    )
    prepared.extend(
        SearchResult(chunk, floor_score)
        for chunk in additions[:MAX_DIRECT_RELATION_SUPPLEMENTS]
    )
    return prepared
