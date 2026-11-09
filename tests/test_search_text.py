from dataclasses import replace

from pinakes.models import Chunk
from pinakes.search_text import (
    SEARCH_TEXT_VERSION,
    RetrievalTextMode,
    build_search_text,
    extract_retrieval_metadata,
)


def make_chunk(**overrides: object) -> Chunk:
    values: dict[str, object] = {
        "chunk_id": "chunk_1",
        "doc_id": "doc_1",
        "text": "Original body.\n",
        "source_path": r"notes\experiment\overview.md",
        "title": "Experiment",
        "heading_path": ["Experiment", "Current state"],
        "start_line": 1,
        "end_line": 2,
        "vault_section": "notes",
        "doc_type": "general",
        "is_template": False,
        "content_hash": "hash",
        "wikilinks": [],
        "has_table": False,
        "has_code_block": False,
        "has_list": False,
    }
    values.update(overrides)
    return Chunk(**values)  # type: ignore[arg-type]


def test_search_text_contains_universal_context_and_exact_body() -> None:
    chunk = make_chunk()

    text = build_search_text(chunk)

    assert text == (
        "Title: Experiment\n"
        "Section: Experiment > Current state\n"
        "Source: notes/experiment/overview.md\n"
        "Filename: overview.md\n\n"
        "Original body.\n"
    )


def test_missing_title_and_heading_are_omitted_cleanly() -> None:
    chunk = make_chunk(title="", heading_path=[], source_path="note.md", text="Body")

    assert build_search_text(chunk) == "Source: note.md\nFilename: note.md\n\nBody"


def test_all_missing_context_returns_body_unchanged() -> None:
    chunk = make_chunk(title="", heading_path=[], source_path="", text=" \nBody\n ")

    assert build_search_text(chunk) == " \nBody\n "


def test_source_paths_are_normalized_deterministically() -> None:
    chunk = make_chunk(source_path=r".\notes\run\..\overview.md")

    text = build_search_text(chunk)

    assert "Source: notes/overview.md" in text
    assert "Filename: overview.md" in text
    assert "\\" not in text
    assert build_search_text(chunk) == build_search_text(chunk)


def test_duplicate_single_title_heading_is_not_repeated() -> None:
    text = build_search_text(make_chunk(heading_path=["Experiment"]))

    assert "Title: Experiment" in text
    assert "Section:" not in text


def test_chunk_is_not_mutated() -> None:
    chunk = make_chunk()
    snapshot = replace(chunk)

    build_search_text(chunk)

    assert chunk == snapshot


def test_format_version_exists_and_is_stable_string() -> None:
    assert SEARCH_TEXT_VERSION == "1"


def test_repository_specific_metadata_is_not_added() -> None:
    text = build_search_text(
        make_chunk(vault_section="10-projects", doc_type="project")
    )

    assert "Vault section:" not in text
    assert "Document type:" not in text


def test_metadata_enriched_text_is_deterministic_and_preserves_body() -> None:
    chunk = make_chunk(
        source_path=r"10-projects\Aurora\results\repeatability.md",
        title="Repeatability",
        heading_path=["Repeatability", "Accepted stacks"],
    )

    metadata = extract_retrieval_metadata(chunk)
    text = build_search_text(chunk, mode=RetrievalTextMode.METADATA_ENRICHED)

    assert metadata.project == "Aurora"
    assert metadata.document == "Repeatability"
    assert metadata.section == "Accepted stacks"
    assert text == (
        "Project: Aurora\nDocument: Repeatability\n"
        "Section: Accepted stacks\n\nOriginal body.\n"
    )
    assert chunk.text == "Original body.\n"


def test_metadata_enriched_text_does_not_invent_project() -> None:
    chunk = make_chunk(source_path="70-people/Analyst Example.md")

    text = build_search_text(chunk, mode="v1")

    assert "Project:" not in text
    assert "70-people" not in text


def test_default_mode_remains_sprint17_baseline() -> None:
    chunk = make_chunk()

    assert build_search_text(chunk) == build_search_text(chunk, mode="v0")
