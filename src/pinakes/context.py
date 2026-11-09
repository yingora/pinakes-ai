"""Deterministic evidence selection and rendering for grounded answers."""

from __future__ import annotations

import posixpath
import re
from collections.abc import Sequence
from dataclasses import dataclass

from pinakes.answer_rendering import EntityNormalizer
from pinakes.role_scope import infer_document_semantics
from pinakes.vector_store import SearchResult


TRUNCATION_MARKER = "[content truncated]"


@dataclass(frozen=True)
class EvidenceSource:
    """One immutable retrieved source supplied to an answer model."""

    label: str
    chunk_id: str
    source_path: str
    title: str | None
    heading_path: tuple[str, ...]
    start_line: int
    end_line: int
    text: str
    retrieval_score: float
    text_truncated: bool = False
    document_scope: str = "unknown"
    entity_name: str | None = None
    relation_context: tuple[str, ...] = ()
    prompt_text: str | None = None


@dataclass(frozen=True)
class EvidenceContext:
    """Selected evidence and its exact prompt-ready representation."""

    sources: tuple[EvidenceSource, ...]
    rendered_text: str
    total_characters: int
    truncated: bool


class ContextBuilder:
    """Select complete, deduplicated evidence under a character budget.

    Character counting is a practical model-independent baseline. A future
    version may replace it with model-specific token counting.
    """

    def __init__(
        self,
        *,
        max_context_chars: int = 12000,
        max_chunk_chars: int | None = None,
        entity_normalizer: EntityNormalizer | None = None,
    ) -> None:
        if max_context_chars <= 0:
            raise ValueError("max_context_chars must be greater than zero")
        if max_chunk_chars is not None and max_chunk_chars <= 0:
            raise ValueError("max_chunk_chars must be greater than zero")
        self.max_context_chars = max_context_chars
        self.max_chunk_chars = max_chunk_chars
        self.entity_normalizer = entity_normalizer or EntityNormalizer()

    def build(self, results: Sequence[SearchResult]) -> EvidenceContext:
        """Build stable labelled evidence without changing results or chunks."""

        return self.build_with_budget(results, max_context_chars=self.max_context_chars)

    def build_with_budget(
        self,
        results: Sequence[SearchResult],
        *,
        max_context_chars: int,
        focus_terms: Sequence[str] = (),
        max_source_chars: int | None = None,
    ) -> EvidenceContext:
        """Build evidence with a request-local route budget."""

        if max_context_chars <= 0:
            raise ValueError("max_context_chars must be greater than zero")

        candidates = self._valid_unique_results(results)
        if not candidates:
            return EvidenceContext((), "", 0, False)

        sources: list[EvidenceSource] = []
        blocks: list[str] = []
        truncated = False

        for result in candidates:
            label = f"S{len(sources) + 1}"
            source = self._make_source(label, result)
            separator_length = 2 if blocks else 0
            current_length = len("\n\n".join(blocks))
            available = max_context_chars - current_length - separator_length

            body, chunk_truncated = self._bounded_body(
                source.text,
                focus_terms=focus_terms,
                max_source_chars=max_source_chars,
            )
            body = self.entity_normalizer.clean_evidence_text(body)
            if not _meaningful_evidence(body):
                continue
            block = _render_source(
                source,
                body,
                truncated=chunk_truncated,
                normalizer=self.entity_normalizer,
            )
            if len(block) <= available:
                source = _with_prompt_text(source, body, chunk_truncated)
                sources.append(source)
                blocks.append(block)
                truncated = truncated or chunk_truncated
                continue

            if sources:
                truncated = True
                break

            fitted = _fit_first_source(
                source,
                available,
                body,
                normalizer=self.entity_normalizer,
            )
            if fitted is None:
                # A complete metadata header plus a truncation marker cannot fit.
                # Returning no malformed block is safer than cutting metadata.
                truncated = True
                break
            fitted_body, block = fitted
            sources.append(
                _with_prompt_text(
                    source,
                    fitted_body,
                    chunk_truncated or fitted_body != body,
                )
            )
            blocks.append(block)
            truncated = chunk_truncated or fitted_body != body
            if len(candidates) > 1:
                truncated = True
            break

        if len(sources) < len(candidates):
            truncated = True
        rendered = "\n\n".join(blocks)
        return EvidenceContext(
            sources=tuple(sources),
            rendered_text=rendered,
            total_characters=len(rendered),
            truncated=truncated,
        )

    def _valid_unique_results(
        self,
        results: Sequence[SearchResult],
    ) -> list[SearchResult]:
        unique: list[SearchResult] = []
        seen_ids: set[str] = set()
        seen_content: set[str] = set()
        for result in results:
            chunk_id = result.chunk.chunk_id
            if chunk_id in seen_ids:
                continue
            seen_ids.add(chunk_id)
            cleaned = self.entity_normalizer.clean_evidence_text(result.chunk.text)
            if not _meaningful_evidence(cleaned):
                continue
            signature = " ".join(cleaned.casefold().split())
            if signature in seen_content:
                continue
            seen_content.add(signature)
            unique.append(result)
        return unique

    def _make_source(self, label: str, result: SearchResult) -> EvidenceSource:
        chunk = result.chunk
        title = chunk.title if chunk.title.strip() else None
        semantics = infer_document_semantics(chunk)
        canonical_entity = self.entity_normalizer.display_name(chunk.source_path)
        return EvidenceSource(
            label=label,
            chunk_id=chunk.chunk_id,
            source_path=chunk.source_path,
            title=title,
            heading_path=tuple(chunk.heading_path),
            start_line=chunk.start_line,
            end_line=chunk.end_line,
            text=chunk.text,
            retrieval_score=float(result.score),
            document_scope=semantics.scope.value,
            entity_name=canonical_entity or semantics.entity_name,
            relation_context=semantics.declared_relation_lines,
        )

    def _bounded_body(
        self,
        text: str,
        *,
        focus_terms: Sequence[str] = (),
        max_source_chars: int | None = None,
    ) -> tuple[str, bool]:
        limits = [
            value
            for value in (self.max_chunk_chars, max_source_chars)
            if value is not None
        ]
        limit = min(limits) if limits else None
        if limit is None or len(text) <= limit:
            return text, False
        if focus_terms:
            return _focus_text(text, focus_terms, limit), True
        return text[:limit], True


def _with_prompt_text(
    source: EvidenceSource,
    prompt_text: str,
    truncated: bool,
) -> EvidenceSource:
    if source.text_truncated == truncated and source.prompt_text == prompt_text:
        return source
    return EvidenceSource(
        label=source.label,
        chunk_id=source.chunk_id,
        source_path=source.source_path,
        title=source.title,
        heading_path=source.heading_path,
        start_line=source.start_line,
        end_line=source.end_line,
        text=source.text,
        retrieval_score=source.retrieval_score,
        text_truncated=truncated,
        document_scope=source.document_scope,
        entity_name=source.entity_name,
        relation_context=source.relation_context,
        prompt_text=prompt_text,
    )


def _render_source(
    source: EvidenceSource,
    body: str,
    *,
    truncated: bool,
    normalizer: EntityNormalizer | None = None,
) -> str:
    normalizer = normalizer or EntityNormalizer()
    cleaned_body = normalizer.clean_evidence_text(body)
    lines = [
        f"[{source.label}]",
    ]
    if source.title is not None and not (
        source.entity_name == source.title
        and source.document_scope.strip().casefold() not in {"", "unknown"}
    ) and not (
        source.heading_path
        and source.heading_path[0].strip().casefold()
        == source.title.strip().casefold()
    ):
        lines.append(f"Title: {source.title}")
    if source.document_scope.strip().casefold() not in {"", "unknown"}:
        lines.append(f"Document scope: {source.document_scope}")
    if source.entity_name is not None and (
        source.entity_name != source.title
        or source.document_scope.strip().casefold() not in {"", "unknown"}
    ):
        lines.append(f"Entity: {source.entity_name}")
    heading = " > ".join(part for part in source.heading_path if part.strip())
    if heading:
        lines.append(f"Section: {heading}")
    line_range = (
        str(source.start_line)
        if source.start_line == source.end_line
        else f"{source.start_line}-{source.end_line}"
    )
    lines.extend((f"Lines: {line_range}", "Content:", cleaned_body))
    if truncated:
        lines.append(TRUNCATION_MARKER)
    return "\n".join(lines)


def _fit_first_source(
    source: EvidenceSource,
    available: int,
    preferred_body: str,
    *,
    normalizer: EntityNormalizer | None = None,
) -> tuple[str, str] | None:
    empty_block = _render_source(
        source,
        "",
        truncated=True,
        normalizer=normalizer,
    )
    if len(empty_block) > available:
        return None

    body_capacity = available - len(empty_block)
    fitted_body = preferred_body[:body_capacity]
    block = _render_source(
        source,
        fitted_body,
        truncated=True,
        normalizer=normalizer,
    )
    while len(block) > available and fitted_body:
        fitted_body = fitted_body[:-1]
        block = _render_source(
            source,
            fitted_body,
            truncated=True,
            normalizer=normalizer,
        )
    return fitted_body, block


def _normalize_source_path(value: str) -> str:
    normalized = value.strip().replace("\\", "/")
    if not normalized:
        return ""
    normalized = posixpath.normpath(normalized)
    return "" if normalized == "." else normalized


def _meaningful_evidence(text: str) -> bool:
    """Reject empty Markdown fragments while preserving factual punctuation."""

    return any(character.isalnum() for character in text)


def _focus_text(text: str, focus_terms: Sequence[str], limit: int) -> str:
    """Extract high-signal lines plus immediate context under a hard limit."""

    lines = text.splitlines()
    terms = tuple(
        dict.fromkeys(
            term.casefold().strip()
            for term in focus_terms
            if len(term.strip()) > 1
        )
    )
    scored: list[tuple[int, int]] = []
    for index, line in enumerate(lines):
        lowered = line.casefold()
        score = sum(term in lowered for term in terms)
        if re.match(r"^\s*(?:[-*]|\d+[.)])\s+", line):
            score += 1
        if re.match(r"^\s*(?:\*\*)?[A-Za-z][^:]{0,40}(?:\*\*)?\s*:", line):
            score += 2
        if score:
            scored.append((score, index))
    if not scored:
        return text[:limit]

    ranked_indices = [
        index for _score, index in sorted(scored, key=lambda item: (-item[0], item[1]))
    ]
    chosen: set[int] = set()
    for index in ranked_indices:
        proposed = chosen | {index}
        rendered = "\n".join(lines[value] for value in sorted(proposed)).strip()
        if len(rendered) <= limit:
            chosen = proposed
    # Add immediate context only after every high-signal line has had a chance
    # to fit. Long irrelevant neighbours must not crowd out another need.
    for index in ranked_indices:
        for candidate in (index - 1, index + 1):
            if not 0 <= candidate < len(lines) or candidate in chosen:
                continue
            proposed = chosen | {candidate}
            rendered = "\n".join(lines[value] for value in sorted(proposed)).strip()
            if len(rendered) <= limit:
                chosen = proposed
    ordered = [lines[index] for index in sorted(chosen)]
    rendered = "\n".join(ordered).strip()
    if len(rendered) <= limit:
        return rendered
    # Prefer whole selected lines, falling back to a bounded first line only
    # when one factual line itself exceeds the budget.
    fitted: list[str] = []
    for line in ordered:
        candidate = "\n".join([*fitted, line])
        if len(candidate) > limit:
            continue
        fitted.append(line)
    return "\n".join(fitted).strip() or rendered[:limit]
