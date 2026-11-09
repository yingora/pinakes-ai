"""Deterministic tokenization and in-memory BM25 retrieval."""

from __future__ import annotations

import re
from collections.abc import Sequence

from rank_bm25 import BM25Okapi

from pinakes.models import Chunk
from pinakes.search_text import RetrievalTextMode, build_search_text
from pinakes.vector_store import SearchResult


_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:[._*+-][A-Za-z0-9]+)*")
_IDENTIFIER_SEPARATOR_RE = re.compile(r"[._*+-]+")


def tokenize(text: str) -> list[str]:
    """Return lowercase words plus useful components of technical identifiers.

    Composite identifiers are kept intact and also split into components. For
    example, ``CALIBRA-2`` yields ``calibra-2``, ``calibra``, and ``2``. This
    supports both exact-identifier and partial-identifier queries without
    external tokenizer data.
    """

    tokens: list[str] = []
    for match in _TOKEN_RE.finditer(text.lower()):
        token = match.group(0)
        tokens.append(token)
        if _IDENTIFIER_SEPARATOR_RE.search(token):
            tokens.extend(part for part in _IDENTIFIER_SEPARATOR_RE.split(token) if part)
    return tokens


# Backward-compatible name from Sprint 3; the implementation is canonical.
build_searchable_text = build_search_text


class BM25Retriever:
    """Search chunks with BM25Okapi.

    BM25 scores are ranking scores, not probabilities. Results without positive
    lexical evidence are omitted, so a query may return an empty result set.
    """

    def __init__(
        self,
        chunks: Sequence[Chunk],
        *,
        retrieval_text_mode: RetrievalTextMode | str = RetrievalTextMode.BASELINE,
    ) -> None:
        self._chunks = list(chunks)
        self._retrieval_text_mode = RetrievalTextMode(retrieval_text_mode)
        corpus = [
            tokenize(build_search_text(chunk, mode=self._retrieval_text_mode))
            for chunk in self._chunks
        ]
        self._index = BM25Okapi(corpus) if corpus else None

    def search(self, query: str, *, top_k: int = 5) -> list[SearchResult]:
        """Return best-first BM25 results while preserving original chunks."""

        if not query.strip():
            raise ValueError("query cannot be empty")
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero")
        if self._index is None:
            return []

        scores = self._index.get_scores(tokenize(query))
        ranked = sorted(
            (
                (chunk, float(score))
                for chunk, score in zip(self._chunks, scores, strict=True)
                if float(score) > 0
            ),
            key=lambda item: (-float(item[1]), item[0].chunk_id),
        )
        return [
            SearchResult(chunk=chunk, score=score)
            for chunk, score in ranked[:top_k]
        ]
