from collections.abc import Sequence

import pytest

from pinakes.answering import (
    INSUFFICIENT_EVIDENCE_ANSWER,
    AnswerGenerator,
    AnswerResult,
    GroundingStatus,
    SourceCitation,
    extract_citation_labels,
    is_insufficient_evidence_answer,
    render_sources,
)
from pinakes.context import EvidenceContext, EvidenceSource
from pinakes.llm import ChatResponse
from pinakes.models import Chunk
from pinakes.prompting import ChatMessage
from pinakes.vector_store import SearchResult


def make_chunk(chunk_id: str = "chunk_1") -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        doc_id=f"doc_{chunk_id}",
        text=f"Evidence {chunk_id}",
        source_path=rf"notes\{chunk_id}.md",
        title="Title",
        heading_path=["Title", "Section"],
        start_line=2,
        end_line=4,
        vault_section="notes",
        doc_type="general",
        is_template=False,
        content_hash="hash",
        wikilinks=[],
        has_table=False,
        has_code_block=False,
        has_list=False,
    )


def make_context(*labels: str, truncated: bool = False) -> EvidenceContext:
    sources = tuple(
        EvidenceSource(
            label=label,
            chunk_id=f"chunk_{index}",
            source_path=rf"notes\source-{index}.md",
            title="Title",
            heading_path=("Title", f"Section {index}"),
            start_line=index,
            end_line=index + 1,
            text=f"Evidence {index}",
            retrieval_score=float(index),
        )
        for index, label in enumerate(labels, start=1)
    )
    rendered = "\n\n".join(f"[{label}]\nContent:\nEvidence" for label in labels)
    return EvidenceContext(sources, rendered, len(rendered), truncated)


class FakeRetriever:
    def __init__(self, results: Sequence[SearchResult]) -> None:
        self.results = list(results)
        self.calls: list[tuple[str, int]] = []
        self.last_diagnostics: tuple[object, ...] = ()

    def search(self, query: str, *, top_k: int = 5) -> list[SearchResult]:
        self.calls.append((query, top_k))
        return self.results


class FakeContextBuilder:
    def __init__(self, context: EvidenceContext) -> None:
        self.context = context
        self.calls: list[list[SearchResult]] = []

    def build(self, results: Sequence[SearchResult]) -> EvidenceContext:
        self.calls.append(list(results))
        return self.context


class FakePromptBuilder:
    def __init__(self) -> None:
        self.calls: list[tuple[str, EvidenceContext]] = []

    def build(self, question: str, context: EvidenceContext) -> list[ChatMessage]:
        self.calls.append((question, context))
        return [ChatMessage("user", "prompt")]


class FakeChatModel:
    model_name = "fake-model"

    def __init__(self, content: str) -> None:
        self.content = content
        self.calls: list[list[ChatMessage]] = []

    def chat(self, messages: Sequence[ChatMessage]) -> ChatResponse:
        self.calls.append(list(messages))
        return ChatResponse(self.content, self.model_name)


def make_generator(
    context: EvidenceContext,
    *,
    answer: str = "Answer [S1].",
) -> tuple[AnswerGenerator, FakeRetriever, FakeContextBuilder, FakePromptBuilder, FakeChatModel]:
    result = SearchResult(make_chunk(), 1.0)
    retriever = FakeRetriever([result] if context.sources else [])
    context_builder = FakeContextBuilder(context)
    prompt_builder = FakePromptBuilder()
    model = FakeChatModel(answer)
    generator = AnswerGenerator(retriever, context_builder, prompt_builder, model)  # type: ignore[arg-type]
    return generator, retriever, context_builder, prompt_builder, model


def test_answer_preserves_retrieval_diagnostics_for_debugging() -> None:
    generator, retriever, _, _, _ = make_generator(make_context("S1"))
    marker = {"relation": "ownership", "adjustment": 0.6}
    retriever.last_diagnostics = (marker,)

    result = generator.answer("Who owns it?")

    assert result.retrieval_diagnostics == (marker,)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("one [S1]", ("S1",)),
        ("[S2] then [S1]", ("S2", "S1")),
        ("[S1] [S1] [S12]", ("S1", "S12")),
        ("[other] [S0] [S1, S2]", ()),
        ("none", ()),
    ],
)
def test_citation_extraction(text: str, expected: tuple[str, ...]) -> None:
    assert extract_citation_labels(text) == expected


@pytest.mark.parametrize("question", ["", " "])
def test_question_validation(question: str) -> None:
    generator, *_ = make_generator(make_context("S1"))
    with pytest.raises(ValueError, match="question cannot be empty"):
        generator.answer(question)


def test_top_k_validation() -> None:
    generator, *_ = make_generator(make_context("S1"))
    with pytest.raises(ValueError, match="top_k"):
        generator.answer("question", top_k=0)


def test_components_are_called_once_and_citations_map_in_first_use_order() -> None:
    context = make_context("S1", "S2", truncated=True)
    generator, retriever, context_builder, prompt_builder, model = make_generator(
        context,
        answer="  Second [S2]. First [S1]. Unknown [S9].  ",
    )

    result = generator.answer("  question  ", top_k=7)

    assert retriever.calls == [("question", 7)]
    assert len(context_builder.calls) == 1
    assert prompt_builder.calls == [("question", context)]
    assert len(model.calls) == 1
    assert result.answer == "Second [S2]. First [S1]. Unknown [S9]."
    assert [citation.label for citation in result.citations] == ["S2", "S1"]
    assert result.unknown_citation_labels == ("S9",)
    assert [source.label for source in result.all_sources] == ["S1", "S2"]
    assert result.evidence_truncated is True
    assert result.citations[0].source_path == r"notes\source-2.md"
    assert result.grounding_status is GroundingStatus.GROUNDED


def test_empty_evidence_refuses_without_calling_model() -> None:
    generator, retriever, context_builder, prompt_builder, model = make_generator(
        make_context()
    )

    result = generator.answer("unsupported")

    assert retriever.calls == [("unsupported", 5)]
    assert len(context_builder.calls) == 1
    assert len(prompt_builder.calls) == 1
    assert model.calls == []
    assert result.answer == INSUFFICIENT_EVIDENCE_ANSWER
    assert result.citations == ()
    assert result.all_sources == ()
    assert result.grounding_status is GroundingStatus.INSUFFICIENT_EVIDENCE


def test_no_valid_citations_preserves_all_evidence_for_transparency() -> None:
    generator, *_ = make_generator(make_context("S1"), answer="Uncited answer.")
    result = generator.answer("question")

    assert result.has_valid_citations is False
    assert result.grounding_status is GroundingStatus.UNCITED
    assert len(result.all_sources) == 1
    rendered = render_sources(result)
    assert "Warning: no valid citation labels were produced." not in rendered
    assert "Evidence supplied:" in rendered
    assert "[S1] notes/source-1.md" in rendered


def test_model_generated_refusal_has_insufficient_evidence_status() -> None:
    generator, *_, model = make_generator(
        make_context("S1"),
        answer=(
            "The available evidence does not provide information about the "
            "laboratory's annual electricity bill."
        ),
    )

    result = generator.answer("What is the annual electricity bill?")

    assert len(model.calls) == 1
    assert result.citations == ()
    assert result.grounding_status is GroundingStatus.INSUFFICIENT_EVIDENCE


@pytest.mark.parametrize(
    "answer",
    [
        "The available evidence does not provide the requested detail.",
        "THE AVAILABLE EVIDENCE IS INSUFFICIENT TO ANSWER.",
        "I could not find sufficient evidence for that conclusion.",
        "There is not enough evidence to determine this.",
        "The supplied evidence does not answer the question.",
        "The indexed knowledge base does not contain that information.",
    ],
)
def test_clear_refusal_indicators_are_recognized(answer: str) -> None:
    assert is_insufficient_evidence_answer(answer) is True


def test_evidence_word_alone_does_not_make_an_answer_a_refusal() -> None:
    assert (
        is_insufficient_evidence_answer(
            "The evidence describes an active project, but the answer has no citation."
        )
        is False
    )


def test_sources_render_paths_headings_and_line_ranges_deterministically() -> None:
    context = make_context("S1")
    generator, *_ = make_generator(context)
    result = generator.answer("question")

    assert render_sources(result) == (
        "Sources:\n"
        "[S1] notes/source-1.md — Title > Section 1 — lines 1-2"
    )


def test_sources_omit_empty_heading_and_render_single_line() -> None:
    citation = SourceCitation("S1", r"a\b.md", (), 3, 3, "chunk")
    result = AnswerResult(
        "q",
        "a [S1]",
        (citation,),
        (citation,),
        (),
        "model",
        False,
        EvidenceContext((), "", 0, False),
    )

    assert render_sources(result) == "Sources:\n[S1] a/b.md — line 3"
