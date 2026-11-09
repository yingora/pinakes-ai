"""Human-readable entity normalization and deterministic Answer sanitation."""

from __future__ import annotations

import re
from pathlib import PurePosixPath
from typing import Iterable

from pinakes.models import Chunk


_WIKILINK_RE = re.compile(r"\[\[([^\]|#]+)(?:#[^\]|]+)?(?:\|([^\]]+))?\]\]")
_MARKDOWN_LINK_RE = re.compile(r"\[([^\]\n]+)\]\(([^)\n]+)\)")
_INTERNAL_PATH_RE = re.compile(
    r"(?<![\w])((?:\d{2}-[A-Za-z0-9 _.-]+/)+"
    r"(?:[A-Za-z0-9 _-]+(?:\.[A-Za-z0-9_-]+)*))",
    re.IGNORECASE,
)
_PLAIN_MARKDOWN_FILE_RE = re.compile(
    r"(?<![\w/])([A-Za-z0-9][A-Za-z0-9 _-]{1,80}\.md)(?![\w])",
    re.IGNORECASE,
)
_RAW_INTERNAL_MARKERS = (
    "00-start-here/",
    "10-projects/",
    "20-equipment/",
    "30-protocols/",
    "40-data-catalog/",
    "50-code-index/",
    "60-meetings/",
    "70-people/",
    "80-handover/",
    "90-admin/",
)
_ACRONYMS = frozenset(
    {"ai", "api", "cmos", "cpu", "fpm", "gpu", "id", "led", "pc", "po", "ros", "uv"}
)
_REDIRECTION_RE = re.compile(
    r"\b(?:see|read|consult|refer to|open|check|look at)\b.{0,80}"
    r"\b(?:file|document|note|protocol|guide|markdown|\.md)\b",
    re.IGNORECASE | re.DOTALL,
)


class EntityNormalizer:
    """Resolve Vault references to titles while keeping source metadata untouched."""

    def __init__(self, chunks: Iterable[Chunk] = ()) -> None:
        titles: dict[str, str] = {}
        for chunk in chunks:
            path = _normalize_path(chunk.source_path)
            without_suffix = path[:-3] if path.casefold().endswith(".md") else path
            display = _display_from_source(chunk)
            for key in {path, without_suffix}:
                if key:
                    titles.setdefault(key.casefold(), display)
        self._titles = titles

    def display_name(self, target: str, alias: str | None = None) -> str:
        if alias is not None and alias.strip():
            return alias.strip()
        if re.fullmatch(r"S[1-9][0-9]*", target.strip(), re.IGNORECASE):
            return f"[{target.strip().upper()}]"
        normalized = _normalize_path(target)
        without_suffix = normalized[:-3] if normalized.casefold().endswith(".md") else normalized
        known = self._titles.get(normalized.casefold()) or self._titles.get(
            without_suffix.casefold()
        )
        if known:
            return known
        return _humanize_path(without_suffix)

    def normalize_references(self, text: str) -> str:
        normalized = _WIKILINK_RE.sub(
            lambda match: self.display_name(match.group(1), match.group(2)),
            text,
        )
        normalized = _MARKDOWN_LINK_RE.sub(self._normalize_markdown_link, normalized)
        normalized = _INTERNAL_PATH_RE.sub(
            lambda match: self.display_name(match.group(1)),
            normalized,
        )
        normalized = _PLAIN_MARKDOWN_FILE_RE.sub(
            lambda match: self.display_name(match.group(1)),
            normalized,
        )
        # Malformed links should never leak just because the model omitted one
        # bracket.  Preserve their readable contents.
        normalized = normalized.replace("[[", "").replace("]]", "")
        return normalized

    def _normalize_markdown_link(self, match: re.Match[str]) -> str:
        label = match.group(1).strip().strip("`")
        target = match.group(2).strip()
        if re.match(r"^(?:https?://|mailto:|#)", target, re.IGNORECASE):
            return match.group(0)
        if not label:
            return self.display_name(target)
        return self.normalize_references(label)

    def sanitize_answer(self, answer: str) -> str:
        normalized = self.normalize_references(answer.strip())
        normalized = re.sub(r"[ \t]+\n", "\n", normalized)
        normalized = re.sub(r" {2,}", " ", normalized)
        normalized = re.sub(r"\n{3,}", "\n\n", normalized)
        return normalized.strip()

    def clean_evidence_text(self, text: str) -> str:
        """Normalize prompt-only evidence and remove duplicate navigation lines."""

        lines: list[str] = []
        seen: set[str] = set()
        for raw_line in text.splitlines():
            line = self.normalize_references(raw_line).rstrip()
            if _formatting_fragment(line):
                continue
            compact = " ".join(line.casefold().split())
            if compact and compact in seen:
                continue
            if compact:
                seen.add(compact)
            if _navigation_only_line(raw_line, line):
                continue
            lines.append(line)
        cleaned = "\n".join(lines).strip()
        return re.sub(r"\n{3,}", "\n\n", cleaned)


def answer_artifact_flags(answer: str) -> tuple[str, ...]:
    """Return transparent automatic quality flags for a normal Answer body."""

    lowered = answer.casefold()
    flags: list[str] = []
    if "[[" in answer or "]]" in answer:
        flags.append("RAW_WIKILINK_FAILURE")
    if any(marker in lowered for marker in _RAW_INTERNAL_MARKERS):
        flags.append("INTERNAL_PATH_FAILURE")
    if re.search(r"\b[^\s/]+\.md\b", answer, re.IGNORECASE):
        flags.append("INTERNAL_PATH_FAILURE")
    if is_file_redirection_answer(answer):
        flags.append("FILE_REDIRECTION_FAILURE")
    if not flags:
        flags.append("DIRECT_ANSWER_PASS")
    return tuple(dict.fromkeys(flags))


def is_file_redirection_answer(answer: str) -> bool:
    """Conservatively flag answers that redirect instead of answering."""

    if not _REDIRECTION_RE.search(answer):
        return False
    substantive_markers = (
        "because",
        "before",
        "first",
        "must",
        "should",
        "is responsible",
        "is owned",
        "introduces",
    )
    lowered = answer.casefold()
    return len(answer) < 320 and not any(marker in lowered for marker in substantive_markers)


def _display_from_source(chunk: Chunk) -> str:
    path = _normalize_path(chunk.source_path)
    parts = PurePosixPath(path).parts
    stem = PurePosixPath(path).stem
    if parts and parts[0].casefold().startswith("70-"):
        return _humanize_component(stem)
    # Overview/index titles are often formal paper titles; the containing
    # entity name is clearer in prose and remains generic across Vaults.
    if stem.casefold() in {"overview", "index", "readme", "profile"} and len(parts) >= 2:
        candidate = parts[-2]
        if candidate and not re.match(r"^\d{2}-", candidate):
            return _humanize_component(candidate)
    title = " ".join(chunk.title.split())
    return title if title else _humanize_component(stem)


def _humanize_path(value: str) -> str:
    parts = PurePosixPath(value.replace("\\", "/")).parts
    if not parts:
        return "reference"
    stem = PurePosixPath(parts[-1]).stem
    if stem.casefold() in {"overview", "index", "readme", "profile"} and len(parts) >= 2:
        stem = parts[-2]
    return _humanize_component(stem)


def _humanize_component(value: str) -> str:
    words = [part for part in re.split(r"[-_]+|\s+", value.strip()) if part]
    if not words:
        return "reference"
    rendered = [word.upper() if word.casefold() in _ACRONYMS else word[0].upper() + word[1:] for word in words]
    return " ".join(rendered)


def _normalize_path(value: str) -> str:
    return value.strip().replace("\\", "/").lstrip("./")


def _navigation_only_line(raw_line: str, normalized_line: str) -> bool:
    stripped = raw_line.strip()
    if not stripped:
        return False
    if _WIKILINK_RE.fullmatch(stripped.lstrip("-* ")):
        return True
    return bool(
        re.match(r"^\s*[-*]\s+(?:see|back to|index|contents)\b", normalized_line, re.IGNORECASE)
    )


def _formatting_fragment(line: str) -> bool:
    stripped = line.strip()
    if not stripped:
        return False
    return re.fullmatch(r"[-–—>*_`#|.:;\s]+", stripped) is not None


__all__ = [
    "EntityNormalizer",
    "answer_artifact_flags",
    "is_file_redirection_answer",
]
