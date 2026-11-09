"""Configurable retrieval text that never mutates citation-ready chunk text."""

from __future__ import annotations

import posixpath
from dataclasses import dataclass
from enum import Enum
from pathlib import PurePosixPath

from pinakes.models import Chunk


SEARCH_TEXT_VERSION = "1"


class RetrievalTextMode(str, Enum):
    """Stable retrieval representations used by controlled ablations."""

    BASELINE = "v0"
    METADATA_ENRICHED = "v1"


@dataclass(frozen=True)
class RetrievalMetadata:
    """Human-readable metadata derivable from a chunk without inference."""

    project: str | None
    document: str | None
    section: str | None


def build_search_text(
    chunk: Chunk,
    *,
    mode: RetrievalTextMode | str = RetrievalTextMode.BASELINE,
) -> str:
    """Build deterministic retrieval text while preserving the original body.

    Only repository-independent document context is added. The chunk body is
    appended without stripping or otherwise changing it so display and citation
    text remain separate from retrieval text.
    """

    selected_mode = RetrievalTextMode(mode)
    if selected_mode is RetrievalTextMode.METADATA_ENRICHED:
        return _build_metadata_enriched_text(chunk)

    context: list[str] = []
    title = chunk.title.strip()
    if title:
        context.append(f"Title: {title}")

    heading_parts = [part.strip() for part in chunk.heading_path if part.strip()]
    if heading_parts and heading_parts != [title]:
        context.append(f"Section: {' > '.join(heading_parts)}")

    source = _normalize_source_path(chunk.source_path)
    if source:
        context.append(f"Source: {source}")
        filename = PurePosixPath(source).name
        if filename:
            context.append(f"Filename: {filename}")

    if not context:
        return chunk.text
    return "\n".join(context) + "\n\n" + chunk.text


def extract_retrieval_metadata(chunk: Chunk) -> RetrievalMetadata:
    """Extract conservative metadata from existing chunk fields."""

    source = _normalize_source_path(chunk.source_path)
    parts = PurePosixPath(source).parts if source else ()
    project = None
    if len(parts) >= 2 and parts[0].casefold() == "10-projects":
        candidate = parts[1].strip()
        project = candidate or None

    document = chunk.title.strip() or None
    headings = [part.strip() for part in chunk.heading_path if part.strip()]
    if document and headings and headings[0].casefold() == document.casefold():
        headings = headings[1:]
    section = " > ".join(headings) or None
    return RetrievalMetadata(project=project, document=document, section=section)


def _build_metadata_enriched_text(chunk: Chunk) -> str:
    metadata = extract_retrieval_metadata(chunk)
    context = []
    if metadata.project:
        context.append(f"Project: {metadata.project}")
    if metadata.document:
        context.append(f"Document: {metadata.document}")
    if metadata.section:
        context.append(f"Section: {metadata.section}")
    if not context:
        return chunk.text
    return "\n".join(context) + "\n\n" + chunk.text


def _normalize_source_path(value: str) -> str:
    normalized = value.strip().replace("\\", "/")
    if not normalized:
        return ""
    normalized = posixpath.normpath(normalized)
    return "" if normalized == "." else normalized
