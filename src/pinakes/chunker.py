"""Heading-aware chunking for parsed Markdown documents."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

from markdown_it import MarkdownIt

from pinakes.markdown_parser import extract_wikilinks
from pinakes.models import Chunk, HeadingSpan, ParsedDocument


DEFAULT_MAX_CHUNK_CHARS = 2000
DEFAULT_OVERLAP_CHARS = 250

_PARAGRAPH_BOUNDARY_RE = re.compile(r"\n(?:[ \t]*\n)+")
_LINE_BOUNDARY_RE = re.compile(r"\n")
_SENTENCE_BOUNDARY_RE = re.compile(r"(?<=[.!?])(?:[ \t]+|\n+)")
_WHITESPACE_BOUNDARY_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class _TextSpan:
    text: str
    start_line: int
    end_line: int
    from_oversized_block: bool = False
    has_table: bool = False
    has_code_block: bool = False
    has_list: bool = False


def chunk_document(
    document: ParsedDocument,
    *,
    max_chunk_chars: int = DEFAULT_MAX_CHUNK_CHARS,
    overlap_chars: int = DEFAULT_OVERLAP_CHARS,
) -> list[Chunk]:
    """Create non-empty citation-ready chunks from a parsed document."""

    if document.is_empty:
        return []
    if max_chunk_chars <= 0:
        raise ValueError("max_chunk_chars must be greater than zero")
    if overlap_chars < 0:
        raise ValueError("overlap_chars cannot be negative")

    sections = document.heading_spans or [_whole_document_span(document)]
    chunks: list[Chunk] = []
    for section in sections:
        for span in _split_section(section, max_chunk_chars, overlap_chars):
            if span.text.strip():
                chunks.append(
                    _make_chunk(
                        document,
                        section.heading_path,
                        span,
                        len(chunks),
                    )
                )
    return chunks


def _whole_document_span(document: ParsedDocument) -> HeadingSpan:
    lines = document.text.splitlines()
    return HeadingSpan(
        level=1,
        title=document.title,
        heading_path=[document.title],
        start_line=document.body_start_line,
        end_line=document.body_start_line + max(len(lines), 1) - 1,
        text=document.text,
    )


def _split_section(
    section: HeadingSpan,
    max_chunk_chars: int,
    overlap_chars: int,
) -> list[_TextSpan]:
    if len(section.text) <= max_chunk_chars:
        return [_make_text_span(section.text, section.start_line, section.end_line)]

    blocks = [
        piece
        for block in _block_spans(section.text, section.start_line)
        for piece in _split_oversized_block(block, max_chunk_chars)
    ]
    chunks: list[_TextSpan] = []
    current: list[_TextSpan] = []

    for block in blocks:
        if block.from_oversized_block:
            if current:
                chunks.append(_join_blocks(current))
                current = []
            chunks.append(block)
            continue

        if current and _joined_length(current, block) > max_chunk_chars:
            chunks.append(_join_blocks(current))
            current = _overlap_blocks(
                current,
                overlap_chars,
                next_block=block,
                max_chunk_chars=max_chunk_chars,
            )
        current.append(block)

    if current:
        chunks.append(_join_blocks(current))
    return chunks


def _block_spans(text: str, section_start_line: int) -> list[_TextSpan]:
    lines = text.splitlines()
    parser = MarkdownIt("commonmark", {"sourceMap": True}).enable("table")
    raw_spans = [
        (token.map[0], token.map[1])
        for token in parser.parse(text)
        if token.map is not None and token.level == 0 and token.type not in {"heading_close"}
    ]

    spans: list[tuple[int, int]] = []
    for start, end in raw_spans:
        if spans and start < spans[-1][1]:
            previous_start, previous_end = spans[-1]
            spans[-1] = (previous_start, max(previous_end, end))
        elif not spans or (start, end) != spans[-1]:
            spans.append((start, end))

    blocks: list[_TextSpan] = []
    for start, end in spans:
        # CommonMark list maps may include a trailing blank line. Trim the
        # coordinates together with the text, or the next joined block drifts.
        while start < end and not lines[start]:
            start += 1
        while end > start and not lines[end - 1]:
            end -= 1
        block_lines = lines[start:end]
        block_text = "\n".join(block_lines)
        if not block_text.strip():
            continue
        blocks.append(
            _make_text_span(
                block_text,
                section_start_line + start,
                section_start_line + end - 1,
            )
        )
    return blocks or [
        _make_text_span(
            text,
            section_start_line,
            section_start_line + max(len(lines), 1) - 1,
        )
    ]


def _split_oversized_block(
    block: _TextSpan,
    max_chunk_chars: int,
) -> list[_TextSpan]:
    if len(block.text) <= max_chunk_chars:
        return [block]

    pieces: list[_TextSpan] = []
    start = 0
    while start < len(block.text):
        limit = min(start + max_chunk_chars, len(block.text))
        end = (
            len(block.text)
            if limit == len(block.text)
            else _preferred_split_position(block.text, start, limit)
        )
        if end <= start:
            end = limit

        piece_start_line = block.start_line + block.text.count("\n", 0, start)
        piece_end_line = block.start_line + block.text.count(
            "\n",
            0,
            max(start, end - 1),
        )
        pieces.append(
            _TextSpan(
                text=block.text[start:end],
                start_line=piece_start_line,
                end_line=piece_end_line,
                from_oversized_block=True,
                has_table=block.has_table,
                has_code_block=block.has_code_block,
                has_list=block.has_list,
            )
        )
        start = end
    return pieces


def _preferred_split_position(text: str, start: int, limit: int) -> int:
    """Choose the latest boundary using progressively finer fallbacks."""

    window = text[start:limit]
    for pattern in (
        _PARAGRAPH_BOUNDARY_RE,
        _LINE_BOUNDARY_RE,
        _SENTENCE_BOUNDARY_RE,
        _WHITESPACE_BOUNDARY_RE,
    ):
        matches = list(pattern.finditer(window))
        if matches:
            return start + matches[-1].end()
    return limit


def _make_text_span(text: str, start_line: int, end_line: int) -> _TextSpan:
    return _TextSpan(
        text=text,
        start_line=start_line,
        end_line=end_line,
        has_table=_contains_table(text),
        has_code_block=_contains_code_block(text),
        has_list=_contains_list(text),
    )


def _join_blocks(blocks: list[_TextSpan]) -> _TextSpan:
    return _TextSpan(
        text="".join(
            ("\n" * (block.start_line - blocks[index - 1].end_line) if index else "")
            + block.text for index, block in enumerate(blocks)
        ),
        start_line=blocks[0].start_line,
        end_line=blocks[-1].end_line,
        has_table=any(block.has_table for block in blocks),
        has_code_block=any(block.has_code_block for block in blocks),
        has_list=any(block.has_list for block in blocks),
    )


def _joined_length(blocks: list[_TextSpan], next_block: _TextSpan) -> int:
    return (
        sum(len(block.text) for block in blocks)
        + len(next_block.text)
        + sum(
            right.start_line - left.end_line
            for left, right in zip([*blocks, next_block], [*blocks, next_block][1:])
        )
    )


def _overlap_blocks(
    blocks: list[_TextSpan],
    overlap_chars: int,
    *,
    next_block: _TextSpan,
    max_chunk_chars: int,
) -> list[_TextSpan]:
    if overlap_chars == 0 or len(next_block.text) >= max_chunk_chars:
        return []

    selected: list[_TextSpan] = []
    for block in reversed(blocks):
        proposed = [block, *selected]
        if _joined_length(proposed, next_block) > max_chunk_chars:
            break
        selected = proposed
        if len(_join_blocks(selected).text) >= overlap_chars:
            break
    return selected


def _make_chunk(
    document: ParsedDocument,
    heading_path: list[str],
    span: _TextSpan,
    index: int,
) -> Chunk:
    text = span.text
    content_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
    stable = hashlib.sha256(
        f"{document.doc_id}\n{index}\n{span.start_line}\n{span.end_line}\n{content_hash}".encode("utf-8")
    ).hexdigest()[:16]
    return Chunk(
        chunk_id=f"chunk_{stable}",
        doc_id=document.doc_id,
        text=text,
        source_path=document.source_path,
        title=document.title,
        heading_path=heading_path,
        start_line=span.start_line,
        end_line=span.end_line,
        vault_section=document.vault_section,
        doc_type=document.doc_type,
        is_template=document.is_template,
        content_hash=content_hash,
        wikilinks=extract_wikilinks(text),
        has_table=span.has_table,
        has_code_block=span.has_code_block,
        has_list=span.has_list,
    )


def _contains_table(text: str) -> bool:
    return any(token.type == "table_open" for token in MarkdownIt("commonmark").enable("table").parse(text))


def _contains_code_block(text: str) -> bool:
    return any(token.type == "fence" for token in MarkdownIt("commonmark").enable("table").parse(text))


def _contains_list(text: str) -> bool:
    return any(
        token.type in {"bullet_list_open", "ordered_list_open"}
        for token in MarkdownIt("commonmark").enable("table").parse(text)
    )
