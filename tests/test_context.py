from dataclasses import replace

import pytest

from pinakes.context import ContextBuilder, TRUNCATION_MARKER
from pinakes.models import Chunk
from pinakes.search_text import build_search_text
from pinakes.vector_store import SearchResult


def make_result(
    chunk_id: str = "chunk_1",
    *,
    text: str = "Original evidence.",
    source_path: str = r"notes\experiment.md",
    title: str = "Experiment",
    heading_path: list[str] | None = None,
    start_line: int = 3,
    end_line: int = 5,
    score: float = 0.75,
) -> SearchResult:
    chunk = Chunk(
        chunk_id=chunk_id,
        doc_id=f"doc_{chunk_id}",
        text=text,
        source_path=source_path,
        title=title,
        heading_path=heading_path if heading_path is not None else ["Experiment", "Result"],
        start_line=start_line,
        end_line=end_line,
        vault_section="notes",
        doc_type="general",
        is_template=False,
        content_hash=f"hash_{chunk_id}",
        wikilinks=[],
        has_table=False,
        has_code_block=False,
        has_list=False,
    )
    return SearchResult(chunk, score)


def test_labels_order_metadata_and_rendering_are_deterministic() -> None:
    results = [make_result("a"), make_result("b", text="Second")]

    first = ContextBuilder().build(results)
    second = ContextBuilder().build(results)

    assert [source.label for source in first.sources] == ["S1", "S2"]
    assert [source.chunk_id for source in first.sources] == ["a", "b"]
    assert first == second
    assert "Source:" not in first.rendered_text
    assert "Section: Experiment > Result" in first.rendered_text
    assert "Lines: 3-5" in first.rendered_text
    assert first.sources[0].heading_path == ("Experiment", "Result")
    assert first.sources[0].retrieval_score == 0.75


def test_embedding_only_metadata_never_leaks_into_rendered_evidence() -> None:
    result = make_result(
        text="Clean canonical evidence.",
        source_path="10-projects/Aurora/results/result.md",
        title="Result",
        heading_path=["Result", "Finding"],
    )

    enriched = build_search_text(result.chunk, mode="v1")
    context = ContextBuilder().build([result])

    assert "Project: Aurora" in enriched
    assert "Project: Aurora" not in context.rendered_text
    assert "Document: Result" not in context.rendered_text
    assert "Clean canonical evidence." in context.rendered_text


def test_structured_scope_and_verbatim_relations_add_clarity_without_losing_content() -> None:
    exact = "**Equipment ID:** E-1\n**Owner:** [[Alice]]\n**Hands-on expert:** [[Bob]]"
    context = ContextBuilder().build(
        [
            make_result(
                text=exact,
                source_path="20-equipment/camera.md",
                title="Camera",
            )
        ]
    )

    source = context.sources[0]
    assert source.document_scope == "equipment"
    assert source.entity_name == "Camera"
    assert source.relation_context == (
        "**Owner:** [[Alice]]",
        "**Hands-on expert:** [[Bob]]",
    )
    assert "Document scope: equipment" in context.rendered_text
    assert "Entity: Camera" in context.rendered_text
    assert "Declared relations (verbatim):" not in context.rendered_text
    assert "Content:\n**Equipment ID:** E-1\n**Owner:** Alice" in context.rendered_text
    assert "[[" not in context.rendered_text
    assert source.text == exact


def test_deduplicates_before_labelling_and_skips_blank_text() -> None:
    context = ContextBuilder().build(
        [
            make_result("same", text="First"),
            make_result("blank", text=" \n "),
            make_result("same", text="Duplicate"),
            make_result("last", text="Last"),
        ]
    )

    assert [(source.label, source.chunk_id) for source in context.sources] == [
        ("S1", "same"),
        ("S2", "last"),
    ]


def test_empty_results_and_only_blank_results_are_empty() -> None:
    assert ContextBuilder().build([]).rendered_text == ""
    context = ContextBuilder().build([make_result(text="  ")])
    assert context.sources == ()
    assert context.total_characters == 0
    assert context.truncated is False


def test_exact_budget_boundary_is_allowed() -> None:
    result = make_result()
    rendered = ContextBuilder().build([result]).rendered_text
    context = ContextBuilder(max_context_chars=len(rendered)).build([result])

    assert context.rendered_text == rendered
    assert context.total_characters == len(rendered)
    assert context.truncated is False


def test_later_candidate_is_omitted_before_budget_is_exceeded() -> None:
    first = make_result("a", text="first")
    first_length = len(ContextBuilder().build([first]).rendered_text)
    context = ContextBuilder(max_context_chars=first_length).build(
        [first, make_result("b", text="second")]
    )

    assert [source.chunk_id for source in context.sources] == ["a"]
    assert len(context.rendered_text) <= first_length
    assert context.truncated is True


def test_first_oversized_source_is_safely_truncated() -> None:
    result = make_result(text="x" * 500)
    header_only_size = len(ContextBuilder(max_chunk_chars=1).build([result]).rendered_text)
    context = ContextBuilder(max_context_chars=header_only_size + 20).build([result])

    assert len(context.sources) == 1
    assert context.sources[0].text == "x" * 500
    assert context.sources[0].text_truncated is True
    assert TRUNCATION_MARKER in context.rendered_text
    assert len(context.rendered_text) <= header_only_size + 20
    assert context.total_characters == len(context.rendered_text)
    assert context.truncated is True


def test_max_chunk_chars_marks_rendered_body_without_mutating_chunk() -> None:
    result = make_result(text="abcdefghij")
    snapshot = replace(result.chunk)
    context = ContextBuilder(max_chunk_chars=4).build([result])

    assert "\nContent:\nabcd\n" in context.rendered_text
    assert TRUNCATION_MARKER in context.rendered_text
    assert context.sources[0].text == "abcdefghij"
    assert result.chunk == snapshot


def test_focus_compression_keeps_relevant_lines_and_raw_source_text() -> None:
    text = "\n".join(
        [
            "Unrelated background " + "x" * 80,
            "**Owner:** Alice",
            "More unrelated history " + "y" * 80,
            "Direction reversal introduces 2–4 demo units of lost motion.",
            "Navigation only background " + "z" * 80,
        ]
    )
    context = ContextBuilder().build_with_budget(
        [make_result(text=text)],
        max_context_chars=700,
        max_source_chars=180,
        focus_terms=("owner", "reversal", "lost motion"),
    )

    assert "Owner" in context.rendered_text
    assert "lost motion" in context.rendered_text
    assert context.sources[0].text == text
    assert context.sources[0].prompt_text is not None
    assert "Owner" in context.sources[0].prompt_text
    assert "lost motion" in context.sources[0].prompt_text
    assert context.sources[0].text_truncated is True


def test_formatting_only_evidence_is_not_assigned_a_source_label() -> None:
    context = ContextBuilder().build(
        [make_result("noise", text="-\n>\n***"), make_result("fact", text="A real fact.")]
    )

    assert [source.chunk_id for source in context.sources] == ["fact"]
    assert context.sources[0].label == "S1"


def test_missing_title_heading_and_single_line_render_cleanly() -> None:
    context = ContextBuilder().build(
        [make_result(title=" ", heading_path=[], start_line=9, end_line=9)]
    )

    assert "Title:" not in context.rendered_text
    assert "Section:" not in context.rendered_text
    assert "Lines: 9" in context.rendered_text


@pytest.mark.parametrize("value", [0, -1])
def test_invalid_context_budget_is_rejected(value: int) -> None:
    with pytest.raises(ValueError, match="max_context_chars"):
        ContextBuilder(max_context_chars=value)


@pytest.mark.parametrize("value", [0, -1])
def test_invalid_chunk_budget_is_rejected(value: int) -> None:
    with pytest.raises(ValueError, match="max_chunk_chars"):
        ContextBuilder(max_chunk_chars=value)
