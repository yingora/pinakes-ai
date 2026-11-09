"""Shared parsing, normalization, and deterministic Wikilink resolution."""

from __future__ import annotations

import posixpath
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import PurePosixPath

from pinakes.graph_models import GraphNode


WIKILINK_RE = re.compile(r"\[\[([^\]]*)\]\]")


@dataclass(frozen=True)
class ParsedWikilink:
    """A parsed Obsidian Wikilink with display and lookup fields separated."""

    raw_text: str
    target: str
    heading_fragment: str | None
    alias: str | None
    normalized_target: str


@dataclass(frozen=True)
class LinkResolution:
    """The deterministic outcome of resolving one Wikilink."""

    parsed_link: ParsedWikilink
    node_id: str | None
    reason: str | None = None
    candidate_node_ids: tuple[str, ...] = ()


def extract_parsed_wikilinks(text: str) -> list[ParsedWikilink]:
    """Extract supported Wikilinks in source order using one shared parser."""

    return [parse_wikilink(match.group(0)) for match in WIKILINK_RE.finditer(text)]


def parse_wikilink(value: str, *, alias: str | None = None) -> ParsedWikilink:
    r"""Parse a full ``[[...]]`` value or an already-extracted target.

    Markdown tables commonly escape an alias separator as ``\|``. Obsidian
    still treats it as the Wikilink alias separator, so it is normalized before
    splitting.
    """

    raw_text = value
    stripped = value.strip()
    if stripped.startswith("[[") and stripped.endswith("]]"):
        inner = stripped[2:-2]
    else:
        inner = stripped

    normalized_inner = inner.replace(r"\|", "|")
    if alias is None and "|" in normalized_inner:
        target_part, alias_part = normalized_inner.split("|", 1)
        parsed_alias = alias_part.strip() or None
    else:
        target_part = normalized_inner
        parsed_alias = alias.strip() or None if alias is not None else None

    target_part = target_part.strip()
    if not target_part:
        raise ValueError("Wikilink target cannot be empty")
    if "#" in target_part:
        document_target, heading = target_part.split("#", 1)
        heading_fragment = heading.strip() or None
    else:
        document_target = target_part
        heading_fragment = None
    document_target = document_target.strip()
    if not document_target:
        raise ValueError("Wikilink document target cannot be empty")

    normalized_target = normalize_link_target(document_target)
    if not normalized_target:
        raise ValueError("Wikilink target cannot be empty")
    return ParsedWikilink(
        raw_text=raw_text,
        target=document_target,
        heading_fragment=heading_fragment,
        alias=parsed_alias,
        normalized_target=normalized_target,
    )


def normalize_source_path(value: str) -> str:
    """Normalize a Vault-relative document path while preserving case."""

    normalized = value.strip().replace("\\", "/")
    while "//" in normalized:
        normalized = normalized.replace("//", "/")
    normalized = posixpath.normpath(normalized)
    if normalized in {"", "."}:
        raise ValueError("source path cannot be empty")
    if normalized.startswith("/") or _has_drive_prefix(normalized):
        raise ValueError("source path must be Vault-relative")
    if normalized == ".." or normalized.startswith("../"):
        raise ValueError("source path cannot escape the Vault")
    return normalized


def normalize_link_target(value: str) -> str:
    """Return a portable lookup target without a trailing Markdown suffix."""

    normalized = value.strip().replace("\\", "/")
    while "//" in normalized:
        normalized = normalized.replace("//", "/")
    if normalized.casefold().endswith(".md"):
        normalized = normalized[:-3]
    return normalized.strip().rstrip("/")


def document_node_id(source_path: str) -> str:
    """Return a stable case-sensitive identity derived only from source path."""

    import hashlib

    normalized = normalize_source_path(source_path)
    digest = hashlib.sha256(
        f"document-path\n{normalized}".encode("utf-8")
    ).hexdigest()[:20]
    return f"node_{digest}"


class WikilinkResolver:
    """Resolve Wikilinks against an in-memory graph node inventory only."""

    def __init__(self, nodes: Sequence[GraphNode]) -> None:
        self._nodes = tuple(nodes)
        self._by_path = {
            _without_md(normalize_source_path(node.source_path)): node
            for node in self._nodes
        }

    def resolve(self, source_path: str, raw_target: str, *, alias: str | None = None) -> LinkResolution:
        """Resolve using relative path, Vault path, unique name, then safe casefold."""

        try:
            source = normalize_source_path(source_path)
            parsed = parse_wikilink(raw_target, alias=alias)
        except ValueError:
            parsed = _invalid_parsed_link(raw_target, alias)
            return LinkResolution(parsed, None, "invalid_target")

        target = parsed.normalized_target
        if target.startswith("/") or _has_drive_prefix(target):
            return LinkResolution(parsed, None, "invalid_target")

        if target.startswith("./") or target.startswith("../"):
            combined = posixpath.normpath(
                posixpath.join(posixpath.dirname(source), target)
            )
            if combined == ".." or combined.startswith("../"):
                return LinkResolution(parsed, None, "invalid_target")
            exact = self._by_path.get(_without_md(combined))
            if exact is not None:
                return LinkResolution(parsed, exact.node_id)
            return LinkResolution(parsed, None, "not_found")

        normalized_path = posixpath.normpath(target)
        if normalized_path in {".", ".."} or normalized_path.startswith("../"):
            return LinkResolution(parsed, None, "invalid_target")
        exact = self._by_path.get(_without_md(normalized_path))
        if exact is not None:
            return LinkResolution(parsed, exact.node_id)

        exact_name_matches = self._name_matches(target, case_sensitive=True)
        if len(exact_name_matches) == 1:
            return LinkResolution(parsed, exact_name_matches[0].node_id)
        if len(exact_name_matches) > 1:
            return _ambiguous(parsed, exact_name_matches)

        folded_path_matches = [
            node
            for path, node in self._by_path.items()
            if path.casefold() == target.casefold()
        ]
        folded_name_matches = self._name_matches(target, case_sensitive=False)
        folded = _unique_nodes([*folded_path_matches, *folded_name_matches])
        if len(folded) == 1:
            return LinkResolution(parsed, folded[0].node_id)
        if len(folded) > 1:
            return _ambiguous(parsed, folded)
        return LinkResolution(parsed, None, "not_found")

    def _name_matches(self, target: str, *, case_sensitive: bool) -> list[GraphNode]:
        key = target if case_sensitive else target.casefold()
        matches: list[GraphNode] = []
        for node in self._nodes:
            names = {
                PurePosixPath(_without_md(node.source_path)).name,
                node.title,
                *node.aliases,
            }
            comparable = names if case_sensitive else {name.casefold() for name in names}
            if key in comparable:
                matches.append(node)
        return _unique_nodes(matches)


def _without_md(value: str) -> str:
    return value[:-3] if value.casefold().endswith(".md") else value


def _has_drive_prefix(value: str) -> bool:
    return len(value) >= 2 and value[1] == ":" and value[0].isalpha()


def _unique_nodes(nodes: Sequence[GraphNode]) -> list[GraphNode]:
    return sorted(
        {node.node_id: node for node in nodes}.values(),
        key=lambda node: (node.source_path.casefold(), node.source_path, node.node_id),
    )


def _ambiguous(
    parsed: ParsedWikilink,
    nodes: Sequence[GraphNode],
) -> LinkResolution:
    return LinkResolution(
        parsed,
        None,
        "ambiguous",
        tuple(node.node_id for node in _unique_nodes(nodes)),
    )


def _invalid_parsed_link(value: str, alias: str | None) -> ParsedWikilink:
    stripped = value.strip()
    if stripped.startswith("[[") and stripped.endswith("]]"):
        stripped = stripped[2:-2].strip()
    return ParsedWikilink(
        raw_text=value,
        target=stripped,
        heading_fragment=None,
        alias=alias.strip() or None if alias is not None else None,
        normalized_target="",
    )
