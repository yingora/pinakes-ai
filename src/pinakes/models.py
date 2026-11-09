"""Typed data models for parsed Markdown documents and searchable chunks."""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class WikiLink:
    """An Obsidian-style wikilink such as [[target]] or [[target|alias]]."""

    target: str
    alias: str | None = None


@dataclass(frozen=True)
class ParsedDocument:
    """A Markdown document plus metadata derived from its path and content."""

    doc_id: str
    source_path: str
    file_name: str
    file_extension: str
    vault_section: str
    doc_type: str
    title: str
    is_template: bool
    is_empty: bool
    content_hash: str
    wikilinks: list[WikiLink]
    has_table: bool
    has_code_block: bool
    has_list: bool
    text: str
    heading_spans: list["HeadingSpan"]
    body_start_line: int = 1


@dataclass(frozen=True)
class HeadingSpan:
    """A section of a document that starts at a Markdown heading."""

    level: int
    title: str
    heading_path: list[str]
    start_line: int
    end_line: int
    text: str


@dataclass(frozen=True)
class Chunk:
    """A citation-ready searchable chunk."""

    chunk_id: str
    doc_id: str
    text: str
    source_path: str
    title: str
    heading_path: list[str]
    start_line: int
    end_line: int
    vault_section: str
    doc_type: str
    is_template: bool
    content_hash: str
    wikilinks: list[WikiLink]
    has_table: bool
    has_code_block: bool
    has_list: bool


def to_jsonable(value: ParsedDocument | Chunk | WikiLink) -> dict[str, object]:
    """Convert dataclass models to dictionaries suitable for JSON output."""

    return asdict(value)
