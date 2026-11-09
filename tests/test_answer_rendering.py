from pinakes.answer_rendering import (
    EntityNormalizer,
    answer_artifact_flags,
    is_file_redirection_answer,
)
from pinakes.models import Chunk


def chunk(path: str, title: str) -> Chunk:
    return Chunk(
        chunk_id=path,
        doc_id=path,
        text=f"# {title}",
        source_path=path,
        title=title,
        heading_path=[title],
        start_line=1,
        end_line=1,
        vault_section=path.split("/", 1)[0],
        doc_type="general",
        is_template=False,
        content_hash="hash",
        wikilinks=[],
        has_table=False,
        has_code_block=False,
        has_list=False,
    )


def test_wikilinks_and_internal_paths_become_human_readable() -> None:
    normalizer = EntityNormalizer(
        [
            chunk("10-projects/aurora/overview.md", "Formal Aurora paper title"),
            chunk("30-protocols/aurora-acquisition.md", "Aurora acquisition protocol"),
            chunk("70-people/Alice.md", "Alice"),
        ]
    )
    answer = (
        "[[70-people/Alice]] owns [[10-projects/aurora/overview]], and you should "
        "use [[30-protocols/aurora-acquisition|the Aurora protocol]] [S1]."
    )

    sanitized = normalizer.sanitize_answer(answer)

    assert sanitized == (
        "Alice owns Aurora, and you should use the Aurora protocol [S1]."
    )
    assert answer_artifact_flags(sanitized) == ("DIRECT_ANSWER_PASS",)


def test_malformed_citation_wikilinks_are_repaired_without_losing_citations() -> None:
    assert EntityNormalizer().sanitize_answer("Owned by [[S2]].") == "Owned by [S2]."


def test_unknown_paths_are_humanized_and_raw_artifacts_are_flagged() -> None:
    normalizer = EntityNormalizer()

    assert normalizer.sanitize_answer(
        "Use 30-protocols/sample-preparation.md."
    ) == "Use Sample Preparation."
    assert "RAW_WIKILINK_FAILURE" in answer_artifact_flags("Use [[internal]].")
    assert "INTERNAL_PATH_FAILURE" in answer_artifact_flags(
        "Use 30-protocols/internal.md."
    )


def test_file_redirection_detection_preserves_substantive_direct_answers() -> None:
    assert is_file_redirection_answer("See the onboarding.md file.")
    assert not is_file_redirection_answer(
        "Before the run, calibrate the stage and use monotonic motion [S1]."
    )


def test_internal_markdown_links_and_all_vault_roots_are_sanitized() -> None:
    normalizer = EntityNormalizer()
    answer = (
        "Use [the onboarding guide](00-start-here/onboarding.md), then update "
        "80-handover/final-notes.md."
    )

    sanitized = normalizer.sanitize_answer(answer)

    assert sanitized == "Use the onboarding guide, then update Final Notes."
    assert answer_artifact_flags(sanitized) == ("DIRECT_ANSWER_PASS",)


def test_formatting_only_evidence_fragments_are_removed() -> None:
    cleaned = EntityNormalizer().clean_evidence_text("-\n>\n***\nUseful fact.\n")

    assert cleaned == "Useful fact."
