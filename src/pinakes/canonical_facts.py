"""Deterministic annotations for explicit structured facts in evidence text."""

from __future__ import annotations

import hashlib
import re
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Sequence

from pinakes.context import EvidenceContext, EvidenceSource
from pinakes.query_planning import NeedKind

if TYPE_CHECKING:
    from pinakes.query_planning import QueryPlan


_BOLD_FIELD_RE = re.compile(
    r"\*\*([^*:\n]+):\*\*\s*(.*?)(?=\s+\*\*[^*:\n]+:\*\*|$)"
)
_PLAIN_FIELD_RE = re.compile(
    r"^\s*[-*]\s+(?:\[[ xX]\]\s+)?([A-Za-z][^:\n]{0,79}):\s+(\S.*)$"
)
_STRIKE_RE = re.compile(r"~~(.*?)~~")
_WIKILINK_RE = re.compile(r"\[\[([^\]|]+)(?:\|([^\]]+))?\]\]")
_SPLIT_OBSOLETE_RE = re.compile(r"\s*(?:/|,|;)\s*")


@dataclass(frozen=True)
class CanonicalFact:
    """One explicit source fact with immutable provenance."""

    annotation_id: str
    semantic_type: str
    field: str
    interpreted_value: str | None
    obsolete_values: tuple[str, ...]
    temporal_scope: str
    source_label: str
    chunk_id: str
    source_path: str
    source_line: int
    exact_fragment: str
    deterministic_reason: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


class CanonicalFactInterpreter:
    """Interpret only explicit field/value syntax; never infer from prose."""

    def interpret(self, context: EvidenceContext) -> tuple[CanonicalFact, ...]:
        facts: list[CanonicalFact] = []
        for source in context.sources:
            facts.extend(self._source_facts(source))
        return tuple(facts)

    def _source_facts(self, source: EvidenceSource) -> list[CanonicalFact]:
        facts: list[CanonicalFact] = []
        for offset, line in enumerate(source.text.splitlines()):
            for field, raw_value, exact_fragment in _explicit_fields(line):
                obsolete = tuple(
                    value
                    for struck in _STRIKE_RE.findall(raw_value)
                    for value in _obsolete_values(struck)
                )
                current_raw = _STRIKE_RE.sub("", raw_value).strip(" /;,")
                value = _clean_inline(current_raw) if current_raw else None
                semantic_type, temporal_scope = _field_semantics(field)
                source_line = source.start_line + offset
                identity = "|".join(
                    (
                        source.chunk_id,
                        str(source_line),
                        field.casefold(),
                        raw_value,
                    )
                )
                facts.append(
                    CanonicalFact(
                        annotation_id="cf_"
                        + hashlib.sha256(identity.encode("utf-8")).hexdigest()[:12],
                        semantic_type=semantic_type,
                        field=field.strip(),
                        interpreted_value=value,
                        obsolete_values=obsolete,
                        temporal_scope=temporal_scope,
                        source_label=source.label,
                        chunk_id=source.chunk_id,
                        source_path=source.source_path,
                        source_line=source_line,
                        exact_fragment=exact_fragment,
                        deterministic_reason=(
                            "explicit field/value syntax"
                            + (
                                "; inline Markdown strikethrough marks obsolete alternatives"
                                if obsolete
                                else ""
                            )
                            + _temporal_reason(temporal_scope)
                        ),
                    )
                )
        return facts


def relevant_annotations(
    annotations: Sequence[CanonicalFact],
    plan: "QueryPlan",
) -> tuple[CanonicalFact, ...]:
    """Select interpretation aids by generic need type, never by case identity."""

    semantic_types: set[str] = set()
    for need in plan.needs:
        if need.kind in {NeedKind.EXACT_FIELD, NeedKind.PROCUREMENT}:
            semantic_types.add("identifier")
        elif need.kind in {NeedKind.ACCESS, NeedKind.TRAINING, NeedKind.SAFETY}:
            semantic_types.update({"explicit_field", "responsibility"})
        elif need.kind in {NeedKind.CURRENT_STATE, NeedKind.COMPARISON}:
            semantic_types.update(
                {"lifecycle", "ownership", "membership", "funding"}
            )
        elif need.kind in {NeedKind.CURRENT_ROLE, NeedKind.HISTORICAL_ROLE}:
            semantic_types.update({"current_role", "historical_role"})
        elif need.kind in {NeedKind.OWNER, NeedKind.OPERATOR, NeedKind.CONTACT}:
            semantic_types.update(
                {
                    "ownership",
                    "responsibility",
                    "current_role",
                    "historical_role",
                    "membership",
                }
            )
        elif need.kind is NeedKind.CURRENT_PRACTICE:
            semantic_types.add("lifecycle")
        elif need.kind is NeedKind.SOFTWARE:
            semantic_types.add("explicit_field")
    return tuple(
        annotation
        for annotation in annotations
        if annotation.semantic_type in semantic_types
    )


def render_canonical_annotations(
    annotations: Sequence[CanonicalFact],
) -> str:
    """Render compact prompt aids that retain original evidence labels."""

    lines: list[str] = []
    for fact in annotations:
        parts = [
            f"[{fact.source_label}]",
            fact.semantic_type,
            f"field={fact.field}",
        ]
        if fact.interpreted_value is not None:
            prefix = "CURRENT" if fact.temporal_scope == "current" else "VALUE"
            if fact.temporal_scope == "historical":
                prefix = "HISTORICAL"
            parts.append(f"{prefix}={fact.interpreted_value}")
        if fact.obsolete_values:
            parts.append("OBSOLETE=" + "; ".join(fact.obsolete_values))
        lines.append(" | ".join(parts))
    return "\n".join(lines)


def _explicit_fields(line: str) -> tuple[tuple[str, str, str], ...]:
    bold = tuple(
        (
            match.group(1).strip(),
            match.group(2).strip(),
            match.group(0).strip(),
        )
        for match in _BOLD_FIELD_RE.finditer(line)
        if match.group(2).strip()
    )
    if bold:
        return bold
    plain = _PLAIN_FIELD_RE.match(line)
    if plain:
        return ((plain.group(1).strip(), plain.group(2).strip(), line.strip()),)
    return ()


def _field_semantics(field: str) -> tuple[str, str]:
    lowered = field.casefold()
    if "historical" in lowered or "former" in lowered or "previous" in lowered:
        if _role_field(lowered):
            return "historical_role", "historical"
        return "explicit_field", "historical"
    if "current" in lowered and _role_field(lowered):
        return "current_role", "current"
    if lowered in {"status", "state", "lifecycle"} or "current status" in lowered:
        return "lifecycle", "current"
    if "owner" in lowered:
        return "ownership", "current"
    if any(term in lowered for term in ("operator", "responsible", "responsibility")):
        return "responsibility", "current"
    if lowered in {"people", "personnel", "members", "team"}:
        return "membership", "current"
    if "funding" in lowered:
        return "funding", "current"
    if lowered.endswith(" id") or lowered in {"id", "identifier", "serial number"}:
        return "identifier", "unspecified"
    return "explicit_field", "unspecified"


def _role_field(lowered: str) -> bool:
    return any(
        term in lowered
        for term in ("expert", "role", "operator", "owner", "responsible")
    )


def _obsolete_values(value: str) -> tuple[str, ...]:
    return tuple(
        cleaned
        for part in _SPLIT_OBSOLETE_RE.split(value.strip(" /;,"))
        if (cleaned := _clean_inline(part.strip()))
    )


def _clean_inline(value: str) -> str:
    def wikilink(match: re.Match[str]) -> str:
        target, alias = match.groups()
        return (alias or target.rsplit("/", 1)[-1]).strip()

    cleaned = _WIKILINK_RE.sub(wikilink, value)
    return cleaned.replace("`", "").strip()


def _temporal_reason(scope: str) -> str:
    if scope == "current":
        return "; field label explicitly denotes current semantics"
    if scope == "historical":
        return "; field label explicitly denotes historical semantics"
    return ""


__all__ = [
    "CanonicalFact",
    "CanonicalFactInterpreter",
    "relevant_annotations",
    "render_canonical_annotations",
]
