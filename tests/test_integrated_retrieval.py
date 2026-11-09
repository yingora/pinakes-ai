from collections.abc import Sequence

from pinakes.adaptive_retrieval import AdaptiveRetriever, RouteBudget
from pinakes.integrated_retrieval import CandidateProvenance, IntegratedRetriever
from pinakes.latency import LatencyTrace
from pinakes.models import Chunk
from pinakes.query_planning import QueryPlanner, QueryRoute
from pinakes.vector_store import SearchResult


def chunk(chunk_id: str, text: str) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        doc_id=f"docs/{chunk_id}.md",
        text=text,
        source_path=f"docs/{chunk_id}.md",
        title=chunk_id,
        heading_path=[chunk_id, "Role"],
        start_line=1,
        end_line=2,
        vault_section="docs",
        doc_type="general",
        is_template=False,
        content_hash=chunk_id,
        wikilinks=[],
        has_table=False,
        has_code_block=False,
        has_list=False,
    )


class StaticRetriever:
    def __init__(self, results: Sequence[SearchResult]) -> None:
        self.results = list(results)

    def search(self, query: str, *, top_k: int = 5) -> list[SearchResult]:
        return self.results[:top_k]


class PlannedStaticRetriever(StaticRetriever):
    def search_with_plan(
        self, query: str, *, plan: object, top_k: int = 5
    ) -> list[SearchResult]:
        return self.search(query, top_k=top_k)


class IdentityReranker:
    model_name = "identity"
    is_loaded = True

    def rerank(self, query, candidates, *, top_k):
        return list(candidates)[:top_k]


def test_union_deduplicates_canonical_chunks_and_tracks_provenance() -> None:
    flat_only = chunk("flat", "flat text")
    shared = chunk("shared", "canonical shared text")
    hierarchy_only = chunk("hierarchy", "hierarchical complement")
    duplicate_object = chunk("shared", "non-canonical duplicate text")
    value = IntegratedRetriever(
        StaticRetriever([SearchResult(flat_only, 1.0), SearchResult(shared, 0.9)]),
        PlannedStaticRetriever(
            [SearchResult(duplicate_object, 0.8), SearchResult(hierarchy_only, 0.7)]
        ),
        hierarchical_candidate_k=2,
        crossencoder_complement_k=1,
    )

    results = value.search_with_plan("repository roles", plan=object(), top_k=2)

    assert [item.chunk.chunk_id for item in results] == [
        "flat",
        "shared",
        "hierarchy",
    ]
    assert results[1].chunk is shared
    assert results[1].chunk.text == "canonical shared text"
    assert value.last_provenance == {
        "flat": CandidateProvenance.FLAT_ONLY,
        "shared": CandidateProvenance.BOTH,
        "hierarchy": CandidateProvenance.HIERARCHICAL_ONLY,
    }


def test_union_and_crossencoder_complement_are_independently_bounded() -> None:
    flat = [SearchResult(chunk(f"flat-{index}", "flat"), 1.0) for index in range(4)]
    hierarchical = [
        SearchResult(chunk(f"hier-{index}", "hierarchical"), 1.0)
        for index in range(4)
    ]
    value = IntegratedRetriever(
        StaticRetriever(flat),
        PlannedStaticRetriever(hierarchical),
        hierarchical_candidate_k=3,
        crossencoder_complement_k=2,
    )

    union = value.search_with_plan("bounded retrieval", plan=object(), top_k=4)
    supplements = value.crossencoder_supplements(union)

    assert len(union) == 7
    assert [item.chunk.chunk_id for item in supplements] == ["hier-0", "hier-1"]


def test_adaptive_reranking_preserves_flat_pool_and_adds_complement() -> None:
    flat = [
        SearchResult(chunk(f"flat-{index}", f"flat evidence {index}"), 1.0)
        for index in range(4)
    ]
    complement = chunk(
        "hierarchy-only",
        "Runs acquisition and does not reconstruct conventional images.",
    )
    integrated = IntegratedRetriever(
        StaticRetriever(flat),
        PlannedStaticRetriever([SearchResult(complement, 1.0)]),
        hierarchical_candidate_k=1,
        crossencoder_complement_k=1,
    )
    budgets = {
        route: RouteBudget(candidate_k=4, rerank_k=2, evidence_k=5)
        for route in QueryRoute
    }
    retriever = AdaptiveRetriever(
        StaticRetriever(flat),  # type: ignore[arg-type]
        StaticRetriever(flat),  # type: ignore[arg-type]
        IdentityReranker(),
        [*(item.chunk for item in flat), complement],
        route_budgets=budgets,
        candidate_retriever=integrated,
        max_complementary_passes=0,
    )
    question = "Which repository runs acquisition and reconstructs images?"
    plan = QueryPlanner().plan(question)

    retriever.search_with_plan(
        question,
        plan=plan,
        trace=LatencyTrace(),
        top_k=5,
    )

    input_ids = [item.chunk.chunk_id for item in retriever.last_crossencoder_inputs]
    assert input_ids[:2] == ["flat-0", "flat-1"]
    assert "hierarchy-only" in input_ids
    assert len(input_ids) <= 3
