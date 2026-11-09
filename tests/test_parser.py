from pathlib import Path

from pinakes.markdown_parser import parse_document


def test_title_falls_back_to_filename() -> None:
    document = parse_document(Path("note.md"), "plain text")

    assert document.title == "note"


def test_malformed_trailing_heading_markers_are_normalized() -> None:
    document = parse_document(Path("10-projects/demo.md"), "## TITLE##\nBody")

    assert document.title == "TITLE"
    assert document.heading_spans[0].title == "TITLE"


def test_heading_hierarchy_and_neutral_default_doc_type() -> None:
    document = parse_document(Path("30-protocols/pcr.md"), "# Protocol\n## Setup\n### Step")

    assert document.doc_type == "general"
    assert document.vault_section == "30-protocols"
    assert document.source_path == "30-protocols/pcr.md"
    assert document.heading_spans[2].heading_path == ["Protocol", "Setup", "Step"]


def test_fake_vault_directory_names_have_no_implicit_ontology() -> None:
    document = parse_document(Path("10-projects/demo.md"), "# Demo")

    assert document.doc_type == "general"


def test_explicit_section_document_type_mapping_is_optional_and_normalized() -> None:
    document = parse_document(
        Path("Research/demo.md"),
        "# Demo",
        section_doc_types={" research ": " study "},
    )

    assert document.vault_section == "Research"
    assert document.doc_type == "study"


def test_unknown_or_empty_mapped_type_falls_back_to_general() -> None:
    unknown = parse_document(
        Path("notes/demo.md"),
        "# Demo",
        section_doc_types={"research": "study"},
    )
    empty = parse_document(
        Path("notes/demo.md"),
        "# Demo",
        section_doc_types={"notes": " "},
    )

    assert unknown.doc_type == "general"
    assert empty.doc_type == "general"


def test_wikilinks_with_aliases_and_relative_targets() -> None:
    document = parse_document(Path("note.md"), "See [[Sample A|sample]] and [[./relative-target]].")

    assert [(link.target, link.alias) for link in document.wikilinks] == [
        ("Sample A", "sample"),
        ("./relative-target", None),
    ]


def test_structural_flags() -> None:
    text = "# Note\n\n| A | B |\n| - | - |\n| 1 | 2 |\n\n```python\nprint('x')\n```\n\n- item"
    document = parse_document(Path("note.md"), text)

    assert document.has_table is True
    assert document.has_code_block is True
    assert document.has_list is True


def test_stable_document_ids_repeat() -> None:
    first = parse_document(Path("note.md"), "# Same\nText")
    second = parse_document(Path("note.md"), "# Same\nText")

    assert first.doc_id == second.doc_id
    assert first.content_hash == second.content_hash
