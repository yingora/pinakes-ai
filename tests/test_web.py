import json
from dataclasses import replace
from types import SimpleNamespace
from typing import Any

from pinakes import web
from pinakes.answering import AnswerResult, SourceCitation
from pinakes.context import EvidenceContext, EvidenceSource, TRUNCATION_MARKER
from pinakes.config import ApplicationConfig
from pinakes.web import (
    CHAT_HISTORY_KEY,
    active_configuration_view,
    answer_result_to_message,
    append_answer_message,
    append_error_message,
    append_user_message,
    clear_chat_history,
    format_line_range,
    initialize_chat_history,
)


def make_result(
    *,
    answer: str = "Grounded answer [S1].",
    citations: bool = True,
    unknown: tuple[str, ...] = (),
    truncated: bool = False,
) -> AnswerResult:
    source = EvidenceSource(
        label="S1",
        chunk_id="chunk_1",
        source_path=r"notes\result.md",
        title="Result",
        heading_path=("Result", "Conclusion"),
        start_line=4,
        end_line=6,
        text="Original evidence body.",
        retrieval_score=0.75,
        text_truncated=truncated,
    )
    block = "[S1]\nSource: notes/result.md\nContent:\nOriginal evidence body."
    if truncated:
        block += f"\n{TRUNCATION_MARKER}"
    context = EvidenceContext(
        (source,),
        block,
        len(block),
        truncated,
    )
    citation = SourceCitation(
        source.label,
        source.source_path,
        source.heading_path,
        source.start_line,
        source.end_line,
        source.chunk_id,
    )
    return AnswerResult(
        question="Question?",
        answer=answer,
        citations=(citation,) if citations else (),
        all_sources=(citation,),
        unknown_citation_labels=unknown,
        model_name="local-model",
        evidence_truncated=truncated,
        evidence_context=context,
    )


def test_session_history_initializes_once_and_clear_is_scoped() -> None:
    state: dict[str, Any] = {"unrelated": "keep"}
    history = initialize_chat_history(state)

    assert initialize_chat_history(state) is history
    append_user_message(history, "  First question  ")
    append_error_message(history, "Local model unavailable")
    assert history[0]["content"] == "First question"
    assert json.loads(json.dumps(history)) == history

    clear_chat_history(state)
    assert state[CHAT_HISTORY_KEY] == []
    assert state["unrelated"] == "keep"


def test_answer_message_has_human_readable_citations_and_exact_evidence() -> None:
    history: list[dict[str, object]] = []

    message = append_answer_message(history, make_result(truncated=True))

    assert message["sources"] == [
        {
            "label": "S1",
            "source_path": "notes/result.md",
            "title": "Result",
            "heading_path": ["Result", "Conclusion"],
            "start_line": 4,
            "end_line": 6,
            "chunk_id": "chunk_1",
        }
    ]
    evidence = message["evidence"]
    assert isinstance(evidence, list)
    assert evidence[0]["text"] == "Original evidence body."
    assert evidence[0]["prompt_block"].endswith(TRUNCATION_MARKER)
    assert evidence[0]["text_truncated"] is True
    assert "retrieval_score" not in evidence[0]
    assert json.loads(json.dumps(message)) == message


def test_answer_result_conversion_preserves_grounded_state() -> None:
    message = answer_result_to_message(make_result())

    assert message["grounding"]["status"] == "grounded"  # type: ignore[index]
    assert message["grounding"]["citation_count"] == 1  # type: ignore[index]


def test_active_configuration_view_exposes_demo_safe_settings_only() -> None:
    active = active_configuration_view(
        ApplicationConfig(
            ollama_model="qwen3.5:9b",
            integrated_candidate_retrieval_enabled=True,
            coverage_enforcement_enabled=False,
        )
    )

    assert active == {
        "local_model": "qwen3.5:9b",
        "retrieval": "Integrated hierarchy",
        "coverage": "Off",
    }
    assert "hierarchical_document_k" not in active


def test_answer_message_exposes_user_facing_processing_summary() -> None:
    result = replace(
        make_result(),
        diagnostics=SimpleNamespace(
            stage_seconds={"total_request": 12.345},
            route="standard",
        ),
    )

    message = answer_result_to_message(result)

    assert message["grounding"]["processing_seconds"] == 12.345  # type: ignore[index]
    assert message["grounding"]["route"] == "standard"  # type: ignore[index]


def test_insufficient_uncited_and_unknown_grounding_states_are_preserved() -> None:
    insufficient = answer_result_to_message(
        make_result(
            answer="The available evidence is insufficient to answer.",
            citations=False,
        )
    )
    uncited = answer_result_to_message(
        make_result(answer="Substantive uncited answer.", citations=False)
    )
    unknown = answer_result_to_message(make_result(unknown=("S9", "S10")))

    assert insufficient["grounding"]["status"] == "insufficient_evidence"  # type: ignore[index]
    assert uncited["grounding"]["status"] == "uncited"  # type: ignore[index]
    assert unknown["grounding"]["unknown_citation_labels"] == ["S9", "S10"]  # type: ignore[index]


def test_line_and_path_formatting() -> None:
    assert format_line_range(3, 3) == "Line 3"
    assert format_line_range(3, 7) == "Lines 3–7"
    assert web.normalize_source_path(r".\notes\run\..\result.md") == "notes/result.md"


def test_core_web_import_does_not_import_streamlit() -> None:
    assert "streamlit" not in web.__dict__
    assert callable(web.run_app)


def test_evidence_view_suppresses_formatting_only_entries() -> None:
    source = EvidenceSource(
        "S1",
        "noise",
        "notes/noise.md",
        "Noise",
        ("Noise",),
        1,
        1,
        "-\n>",
        0.1,
    )
    block = "[S1]\nContent:\n-\n>"
    context = EvidenceContext((source,), block, len(block), False)

    assert web.evidence_view(context) == []
