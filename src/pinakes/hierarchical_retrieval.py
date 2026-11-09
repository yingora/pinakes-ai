"""Independent document-first, then document-conditioned chunk retrieval."""

from __future__ import annotations

import posixpath
import time
from dataclasses import dataclass
from pathlib import PurePosixPath
from collections.abc import Sequence

from rank_bm25 import BM25Okapi

from pinakes.bm25 import tokenize
from pinakes.embeddings import EmbeddingProvider
from pinakes.models import Chunk
from pinakes.query_planning import infer_document_class
from pinakes.search_text import RetrievalTextMode, build_search_text, extract_retrieval_metadata
from pinakes.vector_store import SearchResult


@dataclass(frozen=True)
class DocumentRecord:
    source_path: str
    title: str
    project: str | None
    headings: tuple[str, ...]
    search_text: str
    chunks: tuple[Chunk, ...]


@dataclass(frozen=True)
class DocumentRetrievalDiagnostic:
    source_path: str
    title: str
    selected: bool
    document_rank: int | None
    dense_rank: int | None
    bm25_rank: int | None
    fused_score: float
    base_document_rank: int | None = None
    class_compatible: bool | None = None


@dataclass(frozen=True)
class WithinDocumentDiagnostic:
    source_path: str
    chunk_id: str
    within_document_rank: int
    dense_rank: int | None
    bm25_rank: int | None
    merged_rank: int


@dataclass(frozen=True)
class HierarchicalDiagnostics:
    documents: tuple[DocumentRetrievalDiagnostic, ...]
    chunks: tuple[WithinDocumentDiagnostic, ...]
    document_retrieval_seconds: float
    within_document_retrieval_seconds: float
    query_representation: str
    need_queries: tuple[str, ...] = ()
    need_selected_sources: tuple[str, ...] = ()
    duplicate_need_sources: int = 0


class HierarchicalRetriever:
    """Retrieve documents independently, then rank chunks only inside them."""

    def __init__(
        self,
        chunks: Sequence[Chunk],
        embedding_provider: EmbeddingProvider,
        *,
        document_k: int = 5,
        chunks_per_document: int = 4,
        retrieval_text_mode: RetrievalTextMode | str = RetrievalTextMode.BASELINE,
        rrf_k: int = 60,
        atomic_need_retrieval: bool = True,
        class_aware_retrieval: bool = True,
        class_preference_window: int = 12,
        need_aware_chunk_selection: bool = True,
        need_semantic_chunk_query: bool = True,
        bounded_per_need_merge: bool = True,
    ) -> None:
        if document_k <= 0 or chunks_per_document <= 0:
            raise ValueError("document_k and chunks_per_document must be positive")
        if class_preference_window <= 0:
            raise ValueError("class_preference_window must be positive")
        self.document_k = document_k
        self.chunks_per_document = chunks_per_document
        self._provider = embedding_provider
        self._mode = RetrievalTextMode(retrieval_text_mode)
        self._rrf_k = rrf_k
        self.atomic_need_retrieval = atomic_need_retrieval
        self.class_aware_retrieval = class_aware_retrieval
        self.class_preference_window = class_preference_window
        self.need_aware_chunk_selection = need_aware_chunk_selection
        self.need_semantic_chunk_query = need_semantic_chunk_query
        self.bounded_per_need_merge = bounded_per_need_merge
        self.documents = build_document_records(chunks)
        self._document_embeddings = embedding_provider.embed_documents(
            [document.search_text for document in self.documents]
        )
        self._document_bm25 = BM25Okapi(
            [tokenize(document.search_text) for document in self.documents]
        )
        self._chunk_embeddings = {
            chunk.chunk_id: embedding
            for chunk, embedding in zip(
                chunks,
                embedding_provider.embed_documents(
                    [build_search_text(chunk, mode=self._mode) for chunk in chunks]
                ),
                strict=True,
            )
        }
        self.last_diagnostics = HierarchicalDiagnostics((), (), 0.0, 0.0, "")

    def search_with_plan(self, query: str, *, plan: object, top_k: int = 20) -> list[SearchResult]:
        """Guarantee one bounded Stage-1 opportunity per independent need."""

        question = str(getattr(plan, "question", query))
        needs = tuple(getattr(plan, "needs", ()))
        if len(needs) <= 1:
            retrieval_query = query
            preferred_document_classes = ()
            chunk_query = query
            if self.atomic_need_retrieval and needs:
                retrieval_query = str(
                    getattr(needs[0], "retrieval_query", "") or query
                )
                preferred_document_classes = tuple(
                    getattr(needs[0], "preferred_document_classes", ())
                )
                chunk_query = (
                    _need_chunk_query(needs[0])
                    if self.need_aware_chunk_selection
                    and self.need_semantic_chunk_query
                    else retrieval_query
                )
            return self.search(
                retrieval_query,
                top_k=top_k,
                preferred_document_classes=preferred_document_classes,
                chunk_query=chunk_query,
            )

        if self.atomic_need_retrieval:
            return self._search_atomic_needs(needs, top_k=top_k)

        return self._search_legacy_plan(question, needs, top_k=top_k)

    def _search_atomic_needs(
        self,
        needs: Sequence[object],
        *,
        top_k: int,
    ) -> list[SearchResult]:
        """Retrieve each need independently and cap the deduplicated union."""

        original_document_k = self.document_k
        seeded_sources: list[str] = []
        all_seed_sources: list[str] = []
        results_by_source: dict[str, list[SearchResult]] = {}
        need_results_by_source: dict[str, list[list[SearchResult]]] = {}
        diagnostics_by_query: list[tuple[DocumentRetrievalDiagnostic, ...]] = []
        chunk_diagnostics: dict[str, WithinDocumentDiagnostic] = {}
        document_seconds = 0.0
        chunk_seconds = 0.0
        query_parts = []
        try:
            self.document_k = 1
            for need in needs:
                need_query = str(
                    getattr(need, "retrieval_query", "")
                    or getattr(need, "query", "")
                )
                if not need_query.strip():
                    continue
                query_parts.append(need_query)
                need_results = self.search(
                    need_query,
                    top_k=self.chunks_per_document,
                    preferred_document_classes=tuple(
                        getattr(need, "preferred_document_classes", ())
                    ),
                    chunk_query=(
                        _need_chunk_query(need)
                        if self.need_aware_chunk_selection
                        and self.need_semantic_chunk_query
                        else need_query
                    ),
                )
                diagnostic = self.last_diagnostics
                diagnostics_by_query.append(diagnostic.documents)
                document_seconds += diagnostic.document_retrieval_seconds
                chunk_seconds += diagnostic.within_document_retrieval_seconds
                selected = next(
                    (item for item in diagnostic.documents if item.selected), None
                )
                if selected is None:
                    continue
                all_seed_sources.append(selected.source_path)
                if (
                    selected.source_path not in seeded_sources
                    and len(seeded_sources) < original_document_k
                ):
                    seeded_sources.append(selected.source_path)
                selected_results = [
                    item
                    for item in need_results
                    if _source(item.chunk.source_path) == selected.source_path
                ]
                results_by_source.setdefault(selected.source_path, []).extend(
                    selected_results
                )
                need_results_by_source.setdefault(selected.source_path, []).append(
                    selected_results
                )
                chunk_diagnostics.update(
                    (item.chunk_id, item) for item in diagnostic.chunks
                )
        finally:
            self.document_k = original_document_k

        final_results = []
        final_chunk_diagnostics = []
        for document_rank, source in enumerate(seeded_sources, 1):
            if self.need_aware_chunk_selection and self.bounded_per_need_merge:
                selected_for_document = _bounded_need_aware_merge(
                    need_results_by_source.get(source, ()),
                    limit=self.chunks_per_document,
                )
            else:
                unique = {}
                for item in results_by_source.get(source, ()):
                    unique.setdefault(item.chunk.chunk_id, item)
                selected_for_document = list(unique.values())[
                    : self.chunks_per_document
                ]
            for within_rank, item in enumerate(selected_for_document, 1):
                score = 1.0 / (self._rrf_k + document_rank) + 1.0 / (
                    self._rrf_k + within_rank
                )
                final_results.append(SearchResult(item.chunk, score))
                previous = chunk_diagnostics.get(item.chunk.chunk_id)
                final_chunk_diagnostics.append(
                    WithinDocumentDiagnostic(
                        source,
                        item.chunk.chunk_id,
                        within_rank,
                        previous.dense_rank if previous else None,
                        previous.bm25_rank if previous else None,
                        len(final_results),
                    )
                )

        all_document_diagnostics = []
        for document in self.documents:
            candidates = [
                next(
                    item
                    for item in diagnostics
                    if item.source_path == document.source_path
                )
                for diagnostics in diagnostics_by_query
            ]
            base = min(
                candidates,
                key=lambda item: item.document_rank
                if item.document_rank is not None
                else len(self.documents) + 1,
            )
            source = document.source_path
            all_document_diagnostics.append(
                DocumentRetrievalDiagnostic(
                    source,
                    document.title,
                    source in seeded_sources,
                    seeded_sources.index(source) + 1
                    if source in seeded_sources
                    else base.document_rank,
                    base.dense_rank,
                    base.bm25_rank,
                    base.fused_score,
                    base.base_document_rank,
                    base.class_compatible,
                )
            )
        self.last_diagnostics = HierarchicalDiagnostics(
            tuple(all_document_diagnostics),
            tuple(final_chunk_diagnostics),
            document_seconds,
            chunk_seconds,
            " || ".join(query_parts),
            tuple(query_parts),
            tuple(all_seed_sources),
            len(all_seed_sources) - len(set(all_seed_sources)),
        )
        return final_results[:top_k]

    def _search_legacy_plan(
        self,
        question: str,
        needs: Sequence[object],
        *,
        top_k: int,
    ) -> list[SearchResult]:
        """Retain the Sprint 21.1C full-query behavior for controlled comparison."""

        original_document_k = self.document_k
        seeded_sources: list[str] = []
        results_by_source: dict[str, list[SearchResult]] = {}
        diagnostic_by_source: dict[str, DocumentRetrievalDiagnostic] = {}
        chunk_diagnostics: dict[str, WithinDocumentDiagnostic] = {}
        document_seconds = 0.0
        chunk_seconds = 0.0
        query_parts = []
        try:
            self.document_k = 1
            for need in needs:
                need_query = str(getattr(need, "query", question))
                query_parts.append(need_query)
                need_results = self.search(
                    need_query, top_k=self.chunks_per_document
                )
                diagnostic = self.last_diagnostics
                document_seconds += diagnostic.document_retrieval_seconds
                chunk_seconds += diagnostic.within_document_retrieval_seconds
                selected = next(
                    (item for item in diagnostic.documents if item.selected), None
                )
                if selected is None:
                    continue
                if selected.source_path not in seeded_sources:
                    seeded_sources.append(selected.source_path)
                results_by_source.setdefault(selected.source_path, []).extend(
                    item
                    for item in need_results
                    if _source(item.chunk.source_path) == selected.source_path
                )
                diagnostic_by_source[selected.source_path] = selected
                chunk_diagnostics.update(
                    (item.chunk_id, item) for item in diagnostic.chunks
                )
        finally:
            self.document_k = original_document_k

        suffixes = [
            str(getattr(need, "query", "")).removeprefix(question).strip()
            for need in needs
        ]
        combined_query = f"{question} {' '.join(value for value in suffixes if value)}".strip()
        global_results = self.search(combined_query, top_k=top_k)
        global_diagnostics = self.last_diagnostics
        document_seconds += global_diagnostics.document_retrieval_seconds
        chunk_seconds += global_diagnostics.within_document_retrieval_seconds
        selected_sources = list(seeded_sources)
        for item in global_diagnostics.documents:
            if item.selected and item.source_path not in selected_sources:
                selected_sources.append(item.source_path)
            if len(selected_sources) >= original_document_k:
                break
        selected_sources = selected_sources[:original_document_k]
        for item in global_results:
            source = _source(item.chunk.source_path)
            if source in selected_sources:
                results_by_source.setdefault(source, []).append(item)
        chunk_diagnostics.update(
            (item.chunk_id, item) for item in global_diagnostics.chunks
        )

        final_results = []
        final_chunk_diagnostics = []
        for document_rank, source in enumerate(selected_sources, 1):
            unique = {}
            for item in results_by_source.get(source, ()):
                unique.setdefault(item.chunk.chunk_id, item)
            for within_rank, item in enumerate(
                list(unique.values())[: self.chunks_per_document], 1
            ):
                score = 1.0 / (self._rrf_k + document_rank) + 1.0 / (
                    self._rrf_k + within_rank
                )
                final_results.append(SearchResult(item.chunk, score))
                previous = chunk_diagnostics.get(item.chunk.chunk_id)
                final_chunk_diagnostics.append(
                    WithinDocumentDiagnostic(
                        source,
                        item.chunk.chunk_id,
                        within_rank,
                        previous.dense_rank if previous else None,
                        previous.bm25_rank if previous else None,
                        len(final_results),
                    )
                )

        global_by_source = {
            item.source_path: item for item in global_diagnostics.documents
        }
        all_document_diagnostics = []
        for document in self.documents:
            source = document.source_path
            base = diagnostic_by_source.get(source) or global_by_source[source]
            all_document_diagnostics.append(
                DocumentRetrievalDiagnostic(
                    source,
                    document.title,
                    source in selected_sources,
                    selected_sources.index(source) + 1 if source in selected_sources else base.document_rank,
                    base.dense_rank,
                    base.bm25_rank,
                    base.fused_score,
                )
            )
        self.last_diagnostics = HierarchicalDiagnostics(
            tuple(all_document_diagnostics),
            tuple(final_chunk_diagnostics),
            document_seconds,
            chunk_seconds,
            " || ".join(query_parts),
        )
        return final_results[:top_k]

    def search(
        self,
        query: str,
        *,
        top_k: int = 20,
        preferred_document_classes: Sequence[object] = (),
        chunk_query: str | None = None,
    ) -> list[SearchResult]:
        if not query.strip():
            raise ValueError("query cannot be empty")
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        query_embedding = self._provider.embed_query(query)
        chunk_query_text = chunk_query or query
        chunk_query_embedding = (
            query_embedding
            if chunk_query_text == query
            else self._provider.embed_query(chunk_query_text)
        )

        document_started = time.perf_counter()
        dense_documents = _rank_vectors(query_embedding, self._document_embeddings)
        sparse_scores = self._document_bm25.get_scores(tokenize(query))
        sparse_documents = sorted(
            range(len(self.documents)),
            key=lambda index: (-float(sparse_scores[index]), self.documents[index].source_path),
        )
        base_fused_documents = _rrf_indices(
            dense_documents, sparse_documents, self._rrf_k
        )
        preferred_values = frozenset(
            str(getattr(value, "value", value))
            for value in preferred_document_classes
        )
        fused_documents = (
            _prefer_document_classes(
                base_fused_documents,
                self.documents,
                preferred_values,
                window=self.class_preference_window,
            )
            if self.class_aware_retrieval and preferred_values
            else base_fused_documents
        )
        selected_indices = fused_documents[: self.document_k]
        document_seconds = time.perf_counter() - document_started

        chunk_started = time.perf_counter()
        merged: list[tuple[float, int, int, Chunk, int | None, int | None]] = []
        chunk_diagnostics: list[WithinDocumentDiagnostic] = []
        for document_rank, document_index in enumerate(selected_indices, 1):
            document = self.documents[document_index]
            local_bm25 = BM25Okapi(
                [tokenize(build_search_text(chunk, mode=self._mode)) for chunk in document.chunks]
            )
            dense = sorted(
                range(len(document.chunks)),
                key=lambda index: (
                    -_dot(
                        chunk_query_embedding,
                        self._chunk_embeddings[document.chunks[index].chunk_id],
                    ),
                    document.chunks[index].chunk_id,
                ),
            )
            local_scores = local_bm25.get_scores(tokenize(chunk_query_text))
            sparse = sorted(
                range(len(document.chunks)),
                key=lambda index: (-float(local_scores[index]), document.chunks[index].chunk_id),
            )
            fused = _rrf_indices(dense, sparse, self._rrf_k)
            dense_rank = {value: rank for rank, value in enumerate(dense, 1)}
            sparse_rank = {value: rank for rank, value in enumerate(sparse, 1)}
            for within_rank, chunk_index in enumerate(
                fused[: self.chunks_per_document], 1
            ):
                chunk = document.chunks[chunk_index]
                score = 1.0 / (self._rrf_k + document_rank) + 1.0 / (
                    self._rrf_k + within_rank
                )
                merged.append(
                    (
                        score,
                        document_rank,
                        within_rank,
                        chunk,
                        dense_rank.get(chunk_index),
                        sparse_rank.get(chunk_index),
                    )
                )
        merged.sort(key=lambda item: (-item[0], item[1], item[2], item[3].chunk_id))
        selected_chunks = merged[:top_k]
        for merged_rank, item in enumerate(selected_chunks, 1):
            _, _, within_rank, chunk, dense_rank, sparse_rank = item
            chunk_diagnostics.append(
                WithinDocumentDiagnostic(
                    chunk.source_path,
                    chunk.chunk_id,
                    within_rank,
                    dense_rank,
                    sparse_rank,
                    merged_rank,
                )
            )
        chunk_seconds = time.perf_counter() - chunk_started

        dense_document_rank = {value: rank for rank, value in enumerate(dense_documents, 1)}
        sparse_document_rank = {value: rank for rank, value in enumerate(sparse_documents, 1)}
        fused_document_rank = {value: rank for rank, value in enumerate(fused_documents, 1)}
        base_fused_document_rank = {
            value: rank for rank, value in enumerate(base_fused_documents, 1)
        }
        selected_set = set(selected_indices)
        diagnostics = tuple(
            DocumentRetrievalDiagnostic(
                document.source_path,
                document.title,
                index in selected_set,
                fused_document_rank.get(index),
                dense_document_rank.get(index),
                sparse_document_rank.get(index),
                _rrf_score(index, dense_document_rank, sparse_document_rank, self._rrf_k),
                base_fused_document_rank.get(index),
                (
                    infer_document_class(document.chunks[0]).value
                    in preferred_values
                    if preferred_values
                    else None
                ),
            )
            for index, document in enumerate(self.documents)
        )
        self.last_diagnostics = HierarchicalDiagnostics(
            diagnostics,
            tuple(chunk_diagnostics),
            document_seconds,
            chunk_seconds,
            query,
        )
        return [SearchResult(item[3], item[0]) for item in selected_chunks]


def build_document_records(chunks: Sequence[Chunk]) -> tuple[DocumentRecord, ...]:
    grouped: dict[str, list[Chunk]] = {}
    for chunk in chunks:
        grouped.setdefault(_source(chunk.source_path), []).append(chunk)
    records = []
    for source in sorted(grouped, key=lambda value: (value.casefold(), value)):
        document_chunks = tuple(
            sorted(grouped[source], key=lambda chunk: (chunk.start_line, chunk.chunk_id))
        )
        first = document_chunks[0]
        headings = tuple(
            dict.fromkeys(
                heading.strip()
                for chunk in document_chunks
                for heading in chunk.heading_path
                if heading.strip() and heading.strip().casefold() != first.title.strip().casefold()
            )
        )
        project = extract_retrieval_metadata(first).project
        fields = []
        if project:
            fields.append(f"Project: {project}")
        title = first.title.strip() or PurePosixPath(source).stem
        fields.append(f"Document: {title}")
        if headings:
            fields.append(f"Sections: {' | '.join(headings[:24])}")
        excerpts = []
        remaining = 1600
        for chunk in document_chunks[:8]:
            excerpt = " ".join(chunk.text.split())[: min(260, remaining)]
            if excerpt:
                excerpts.append(excerpt)
                remaining -= len(excerpt)
            if remaining <= 0:
                break
        if excerpts:
            fields.append("Representative text:\n" + "\n".join(excerpts))
        records.append(
            DocumentRecord(source, title, project, headings, "\n".join(fields), document_chunks)
        )
    return tuple(records)


def _rank_vectors(query, values):
    return sorted(range(len(values)), key=lambda index: (-_dot(query, values[index]), index))


def _dot(left, right):
    return sum(float(a) * float(b) for a, b in zip(left, right, strict=True))


def _rrf_indices(first, second, rrf_k):
    first_rank = {value: rank for rank, value in enumerate(first, 1)}
    second_rank = {value: rank for rank, value in enumerate(second, 1)}
    values = set(first_rank) | set(second_rank)
    return sorted(
        values,
        key=lambda value: (-_rrf_score(value, first_rank, second_rank, rrf_k), value),
    )


def _prefer_document_classes(
    ranked_indices: Sequence[int],
    documents: Sequence[DocumentRecord],
    preferred_values: frozenset[str],
    *,
    window: int,
) -> list[int]:
    """Stably promote compatible documents inside a bounded relevance window.

    Documents outside the window cannot be promoted.  Within it, relative
    semantic/RRF order is preserved both among compatible documents and among
    fallback documents, so class is a preference rather than a hard filter.
    """

    values = list(ranked_indices)
    head = values[:window]
    compatible = [
        index
        for index in head
        if infer_document_class(documents[index].chunks[0]).value
        in preferred_values
    ]
    compatible_set = set(compatible)
    fallback = [index for index in head if index not in compatible_set]
    return [*compatible, *fallback, *values[window:]]


def _need_chunk_query(need: object) -> str:
    """Project existing need semantics into chunk ranking without new rules."""

    base = str(
        getattr(need, "retrieval_query", "") or getattr(need, "query", "")
    ).strip()
    values = [base, *getattr(need, "focus_keywords", ())]
    unique = []
    seen = set()
    for value in values:
        normalized = str(value).strip()
        key = normalized.casefold()
        if normalized and key not in seen:
            unique.append(normalized)
            seen.add(key)
    return " ".join(unique)


def _bounded_need_aware_merge(
    rankings: Sequence[Sequence[SearchResult]],
    *,
    limit: int,
) -> list[SearchResult]:
    """Round-robin need rankings under one fixed per-document chunk cap."""

    if limit <= 0:
        raise ValueError("limit must be positive")
    selected = []
    seen = set()
    depth = 0
    while len(selected) < limit:
        added = False
        for ranking in rankings:
            while depth < len(ranking):
                candidate = ranking[depth]
                if candidate.chunk.chunk_id not in seen:
                    selected.append(candidate)
                    seen.add(candidate.chunk.chunk_id)
                    added = True
                    break
                break
            if len(selected) >= limit:
                break
        if not added:
            break
        depth += 1
    return selected


def _rrf_score(value, first_rank, second_rank, rrf_k):
    return sum(
        1.0 / (rrf_k + ranking[value])
        for ranking in (first_rank, second_rank)
        if value in ranking
    )


def _source(value):
    return posixpath.normpath(value.strip().replace("\\", "/")).lstrip("./")


__all__ = [
    "DocumentRecord", "DocumentRetrievalDiagnostic", "HierarchicalDiagnostics",
    "HierarchicalRetriever", "WithinDocumentDiagnostic", "build_document_records",
]
