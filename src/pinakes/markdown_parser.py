"""Markdown parsing and metadata extraction."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path

from markdown_it import MarkdownIt

from pinakes.models import HeadingSpan, ParsedDocument, WikiLink
from pinakes.wikilinks import extract_parsed_wikilinks


TRAILING_HEADING_MARKERS_RE = re.compile(r"\s+#+\s*$|(?<=\S)#+\s*$")


def parse_document(
    source_path: Path,
    text: str,
    *,
    section_doc_types: Mapping[str, str] | None = None,
) -> ParsedDocument:
    """Parse Markdown text into a document model with structural metadata."""

    source = source_path.as_posix()
    file_name = source_path.name
    file_extension = source_path.suffix.lower()
    vault_section = source_path.parts[0] if len(source_path.parts) > 1 else ""
    doc_type = _document_type(vault_section, section_doc_types)
    content_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
    doc_id = _stable_id("doc", source, content_hash)
    body, body_start_line = split_front_matter(text)
    wikilinks = extract_wikilinks(body)
    heading_spans = [
        replace(span, start_line=span.start_line + body_start_line - 1,
                end_line=span.end_line + body_start_line - 1)
        for span in _heading_spans(body)
    ]
    title = _first_heading_title(heading_spans) or source_path.stem
    heading_spans = _ensure_document_title_prefix(heading_spans, title)

    return ParsedDocument(
        doc_id=doc_id,
        source_path=source,
        file_name=file_name,
        file_extension=file_extension,
        vault_section=vault_section,
        doc_type=doc_type,
        title=title,
        is_template=file_name.lower().startswith("tpl-"),
        is_empty=body.strip() == "",
        content_hash=content_hash,
        wikilinks=wikilinks,
        has_table=_has_table(body),
        has_code_block=_has_code_block(body),
        has_list=_has_list(body),
        text=body,
        heading_spans=heading_spans,
        body_start_line=body_start_line,
    )


def _document_type(
    vault_section: str,
    section_doc_types: Mapping[str, str] | None,
) -> str:
    if not section_doc_types:
        return "general"

    normalized_section = vault_section.strip().casefold()
    for section, doc_type in section_doc_types.items():
        if section.strip().casefold() != normalized_section:
            continue
        normalized_type = doc_type.strip()
        return normalized_type or "general"
    return "general"


def extract_wikilinks(text: str) -> list[WikiLink]:
    """Extract Obsidian wikilinks in their order of appearance."""

    return [
        WikiLink(
            target=(
                parsed.target
                if parsed.heading_fragment is None
                else f"{parsed.target}#{parsed.heading_fragment}"
            ),
            alias=parsed.alias,
        )
        for parsed in extract_parsed_wikilinks(text)
    ]


def clean_heading_text(text: str) -> str:
    """Normalize Markdown heading text, including malformed trailing markers."""

    return TRAILING_HEADING_MARKERS_RE.sub("", text.strip()).strip()


def _heading_spans(text: str) -> list[HeadingSpan]:
    lines = text.splitlines()
    headings = _heading_tokens(text)
    spans: list[HeadingSpan] = []
    stack: list[tuple[int, str]] = []

    for index, heading in enumerate(headings):
        level, title, start_line = heading
        end_line = headings[index + 1][2] - 1 if index + 1 < len(headings) else len(lines)
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, title))
        section_text = "\n".join(lines[start_line - 1 : end_line])
        spans.append(
            HeadingSpan(
                level=level,
                title=title,
                heading_path=[item[1] for item in stack],
                start_line=start_line,
                end_line=end_line,
                text=section_text,
            )
        )
    return spans


def _heading_tokens(text: str) -> list[tuple[int, str, int]]:
    parser = MarkdownIt("commonmark", {"sourceMap": True}).enable("table")
    tokens = parser.parse(text)
    headings: list[tuple[int, str, int]] = []
    for position, token in enumerate(tokens):
        if token.type != "heading_open" or token.map is None:
            continue
        inline = tokens[position + 1] if position + 1 < len(tokens) else None
        if inline is None or inline.type != "inline":
            continue
        level = int(token.tag[1])
        title = clean_heading_text(inline.content)
        if title:
            headings.append((level, title, token.map[0] + 1))
    return headings


def _first_heading_title(heading_spans: list[HeadingSpan]) -> str | None:
    return heading_spans[0].title if heading_spans else None


def _ensure_document_title_prefix(heading_spans: list[HeadingSpan], title: str) -> list[HeadingSpan]:
    normalized: list[HeadingSpan] = []
    for span in heading_spans:
        if span.heading_path and span.heading_path[0] == title:
            normalized.append(span)
        else:
            normalized.append(replace(span, heading_path=[title, *span.heading_path]))
    return normalized


def _stable_id(prefix: str, source_path: str, content_hash: str) -> str:
    digest = hashlib.sha256(f"{source_path}\n{content_hash}".encode("utf-8")).hexdigest()[:16]
    return f"{prefix}_{digest}"


def _has_code_block(text: str) -> bool:
    parser = MarkdownIt("commonmark", {"sourceMap": True}).enable("table")
    return any(token.type == "fence" for token in parser.parse(text))


def _has_table(text: str) -> bool:
    parser = MarkdownIt("commonmark", {"sourceMap": True}).enable("table")
    return any(token.type == "table_open" for token in parser.parse(text))


def _has_list(text: str) -> bool:
    parser = MarkdownIt("commonmark", {"sourceMap": True}).enable("table")
    return any(token.type in {"bullet_list_open", "ordered_list_open"} for token in parser.parse(text))


def split_front_matter(text: str) -> tuple[str, int]:
    """Exclude a closed leading YAML envelope without interpreting YAML values.

    Only a first-line ``---`` (optionally after a UTF-8 BOM) opens an envelope.
    ``---`` or ``...`` closes it. Unclosed envelopes remain ordinary Markdown.
    Return the body and its original one-based start line; hashes cover raw text.
    """
    lines = text.splitlines(keepends=True)
    if not lines or lines[0].lstrip("\ufeff").strip() != "---":
        return text.removeprefix("\ufeff"), 1
    for index, line in enumerate(lines[1:], start=1):
        if line.strip() in {"---", "..."}:
            return "".join(lines[index + 1:]), index + 2
    return text.removeprefix("\ufeff"), 1
