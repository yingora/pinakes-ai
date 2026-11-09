from collections.abc import Sequence

import pytest

from pinakes import reranking
from pinakes.models import Chunk
from pinakes.reranking import (
    DEFAULT_RERANKER_MODEL,
    Reranker,
    SentenceTransformerCrossEncoderReranker,
)
from pinakes.search_text import build_search_text
from pinakes.vector_store import SearchResult


def make_result(
    chunk_id: str,
    *,
    score: float = 100.0,
    text: str | None = None,
) -> SearchResult:
    chunk = Chunk(
        chunk_id=chunk_id,
        doc_id=f"doc_{chunk_id}",
        text=text or f"Body {chunk_id}",
        source_path=f"notes/{chunk_id}.md",
        title=f"Title {chunk_id}",
        heading_path=[f"Title {chunk_id}", "Section"],
        start_line=1,
        end_line=2,
        vault_section="notes",
        doc_type="general",
        is_template=False,
        content_hash=f"hash_{chunk_id}",
        wikilinks=[],
        has_table=False,
        has_code_block=False,
        has_list=False,
    )
    return SearchResult(chunk=chunk, score=score)


class FakeCrossEncoder:
    instances: list["FakeCrossEncoder"] = []
    next_scores: object = [0.0]

    def __init__(
        self,
        model_name: str,
        device: str | None = None,
        cache_folder: str | None = None,
        local_files_only: bool = False,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.cache_folder = cache_folder
        self.local_files_only = local_files_only
        self.predict_calls: list[dict[str, object]] = []
        FakeCrossEncoder.instances.append(self)

    def predict(
        self,
        pairs: list[list[str]],
        *,
        batch_size: int,
        show_progress_bar: bool,
    ) -> object:
        self.predict_calls.append(
            {
                "pairs": pairs,
                "batch_size": batch_size,
                "show_progress_bar": show_progress_bar,
            }
        )
        return self.next_scores


@pytest.fixture(autouse=True)
def fake_cross_encoder(monkeypatch: pytest.MonkeyPatch) -> None:
    FakeCrossEncoder.instances = []
    FakeCrossEncoder.next_scores = [0.0]
    monkeypatch.setattr(reranking, "_cross_encoder_class", lambda: FakeCrossEncoder)


def test_protocol_and_default_model() -> None:
    instance = SentenceTransformerCrossEncoderReranker()

    assert isinstance(instance, Reranker)
    assert instance.model_name == DEFAULT_RERANKER_MODEL


def test_model_loads_lazily_and_empty_candidates_do_not_load_it() -> None:
    instance = SentenceTransformerCrossEncoderReranker()

    assert instance.rerank("query", [], top_k=5) == []
    assert FakeCrossEncoder.instances == []


def test_custom_model_device_batch_size_and_pairs_are_passed() -> None:
    candidates = [make_result("a"), make_result("b")]
    FakeCrossEncoder.next_scores = [0.1, 0.2]
    instance = SentenceTransformerCrossEncoderReranker(
        "lab/reranker",
        device="cpu",
        batch_size=7,
    )

    instance.rerank("science query", candidates, top_k=2)

    model = FakeCrossEncoder.instances[0]
    assert model.model_name == "lab/reranker"
    assert model.device == "cpu"
    assert model.predict_calls == [
        {
            "pairs": [
                ["science query", build_search_text(candidates[0].chunk)],
                ["science query", build_search_text(candidates[1].chunk)],
            ],
            "batch_size": 7,
            "show_progress_bar": False,
        }
    ]


def test_deployment_environment_uses_owned_cache_and_forbids_downloads(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PINAKES_MODEL_CACHE", str(tmp_path / "模型 cache"))
    monkeypatch.setenv("PINAKES_OFFLINE", "true")

    SentenceTransformerCrossEncoderReranker().load()

    model = FakeCrossEncoder.instances[0]
    assert model.cache_folder == str(tmp_path / "模型 cache")
    assert model.local_files_only is True


def test_omitted_device_is_not_required_and_model_is_reused() -> None:
    instance = SentenceTransformerCrossEncoderReranker()
    FakeCrossEncoder.next_scores = [1.0]

    instance.rerank("first", [make_result("a")], top_k=1)
    instance.rerank("second", [make_result("b")], top_k=1)

    assert len(FakeCrossEncoder.instances) == 1
    assert FakeCrossEncoder.instances[0].device is None
    assert len(FakeCrossEncoder.instances[0].predict_calls) == 2


def test_higher_score_wins_ties_use_chunk_id_and_top_k_truncates() -> None:
    candidates = [make_result("b"), make_result("c"), make_result("a")]
    FakeCrossEncoder.next_scores = [0.5, 1.0, 0.5]

    found = SentenceTransformerCrossEncoderReranker().rerank(
        "query",
        candidates,
        top_k=2,
    )

    assert [result.chunk.chunk_id for result in found] == ["c", "a"]
    assert [result.score for result in found] == [1.0, 0.5]


def test_original_chunks_are_preserved_and_first_stage_score_is_replaced() -> None:
    candidate = make_result("a", score=99.0)
    FakeCrossEncoder.next_scores = [-2.5]

    found = SentenceTransformerCrossEncoderReranker().rerank(
        "query",
        [candidate],
        top_k=1,
    )

    assert found[0].chunk is candidate.chunk
    assert found[0].score == -2.5
    assert candidate.score == 99.0


class ToListScores:
    def tolist(self) -> list[float]:
        return [1, 2.5]


def test_numpy_like_scores_are_converted_to_python_floats() -> None:
    FakeCrossEncoder.next_scores = ToListScores()

    found = SentenceTransformerCrossEncoderReranker().rerank(
        "query",
        [make_result("a"), make_result("b")],
        top_k=2,
    )

    assert [result.score for result in found] == [2.5, 1.0]
    assert all(isinstance(result.score, float) for result in found)


@pytest.mark.parametrize("query", ["", "   "])
def test_empty_query_is_rejected_without_model_loading(query: str) -> None:
    with pytest.raises(ValueError, match="query cannot be empty"):
        SentenceTransformerCrossEncoderReranker().rerank(
            query,
            [make_result("a")],
            top_k=1,
        )
    assert FakeCrossEncoder.instances == []


@pytest.mark.parametrize("top_k", [0, -1])
def test_invalid_top_k_is_rejected(top_k: int) -> None:
    with pytest.raises(ValueError, match="top_k must be greater than zero"):
        SentenceTransformerCrossEncoderReranker().rerank(
            "query",
            [make_result("a")],
            top_k=top_k,
        )


@pytest.mark.parametrize("batch_size", [0, -1])
def test_invalid_batch_size_is_rejected(batch_size: int) -> None:
    with pytest.raises(ValueError, match="batch_size must be greater than zero"):
        SentenceTransformerCrossEncoderReranker(batch_size=batch_size)


def test_empty_model_name_is_rejected() -> None:
    with pytest.raises(ValueError, match="model_name cannot be empty"):
        SentenceTransformerCrossEncoderReranker(" ")


@pytest.mark.parametrize("scores", [[], [1.0, 2.0]])
def test_malformed_score_count_is_rejected(scores: list[float]) -> None:
    FakeCrossEncoder.next_scores = scores

    with pytest.raises(ValueError, match="score count must match candidate count"):
        SentenceTransformerCrossEncoderReranker().rerank(
            "query",
            [make_result("a")],
            top_k=1,
        )


@pytest.mark.parametrize("scores", [[[1.0]], ["bad"], [float("nan")]])
def test_malformed_score_values_are_rejected(scores: Sequence[object]) -> None:
    FakeCrossEncoder.next_scores = scores

    with pytest.raises(ValueError, match="reranker score"):
        SentenceTransformerCrossEncoderReranker().rerank(
            "query",
            [make_result("a")],
            top_k=1,
        )
