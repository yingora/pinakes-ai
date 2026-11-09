from pathlib import Path

import pytest

from pinakes.graph_models import GraphNode
from pinakes.markdown_parser import parse_document
from pinakes.wikilinks import (
    WikilinkResolver,
    document_node_id,
    extract_parsed_wikilinks,
    normalize_link_target,
    normalize_source_path,
    parse_wikilink,
)


@pytest.mark.parametrize(
    ("text", "target", "heading", "alias"),
    [
        ("[[Target]]", "Target", None, None),
        ("[[Target|Alias]]", "Target", None, "Alias"),
        ("[[Target#Heading]]", "Target", "Heading", None),
        ("[[Target#Heading|Alias]]", "Target", "Heading", "Alias"),
        ("[[./relative-note]]", "./relative-note", None, None),
        ("[[../folder/note]]", "../folder/note", None, None),
        ("[[folder/note.md]]", "folder/note.md", None, None),
        (r"[[folder\note.md]]", r"folder\note.md", None, None),
    ],
)
def test_common_wikilink_forms(
    text: str,
    target: str,
    heading: str | None,
    alias: str | None,
) -> None:
    parsed = parse_wikilink(text)

    assert parsed.target == target
    assert parsed.heading_fragment == heading
    assert parsed.alias == alias
    assert parsed.normalized_target == target.replace("\\", "/").removesuffix(".md")


def test_markdown_table_escaped_alias_is_parsed_consistently() -> None:
    parsed = parse_wikilink(r"[[folder/note\|overview]]")
    document = parse_document(
        Path("index.md"),
        r"| Link |" "\n|---|" "\n" r"| [[folder/note\|overview]] |",
    )

    assert (parsed.target, parsed.alias) == ("folder/note", "overview")
    assert (document.wikilinks[0].target, document.wikilinks[0].alias) == (
        "folder/note",
        "overview",
    )


def test_extraction_preserves_raw_text_and_order() -> None:
    links = extract_parsed_wikilinks("First [[ One | A ]] then [[Two#H]].")

    assert [link.raw_text for link in links] == ["[[ One | A ]]", "[[Two#H]]"]
    assert [(link.target, link.alias) for link in links] == [
        ("One", "A"),
        ("Two", None),
    ]


@pytest.mark.parametrize("value", ["[[]]", "[[ |alias]]", "[[#heading]]", "  "])
def test_empty_document_targets_are_rejected(value: str) -> None:
    with pytest.raises(ValueError, match="target"):
        parse_wikilink(value)


def test_normalization_is_portable_case_preserving_and_deterministic() -> None:
    assert normalize_source_path(r".\Folder\Note.md") == "Folder/Note.md"
    assert normalize_link_target(r" Folder\Note.MD ") == "Folder/Note"
    assert document_node_id(r".\Folder\Note.md") == document_node_id(
        "Folder/Note.md"
    )
    assert document_node_id("Folder/Note.md") != document_node_id("folder/note.md")


def _node(path: str, title: str | None = None) -> GraphNode:
    return GraphNode(
        document_node_id(path),
        path,
        title or Path(path).stem,
        (),
        True,
        (),
    )


def test_resolution_priority_and_heading_resolution() -> None:
    relative = _node("projects/demo/target.md")
    vault_path = _node("shared/note.md")
    titled = _node("people/person.md", "Research Owner")
    resolver = WikilinkResolver((relative, vault_path, titled))

    assert resolver.resolve("projects/demo/source.md", "./target#Result").node_id == relative.node_id
    assert resolver.resolve("source.md", "shared/note.md").node_id == vault_path.node_id
    assert resolver.resolve("source.md", "Research Owner").node_id == titled.node_id
    assert resolver.resolve("source.md", "research owner").node_id == titled.node_id


def test_parent_relative_resolution_stays_within_inventory() -> None:
    target = _node("projects/shared.md")
    resolver = WikilinkResolver((target,))

    assert (
        resolver.resolve("projects/demo/source.md", "../shared").node_id
        == target.node_id
    )


def test_ambiguous_stem_or_title_is_never_silently_selected() -> None:
    first = _node("a/same.md", "Shared")
    second = _node("b/same.md", "Shared")
    resolver = WikilinkResolver((first, second))

    by_stem = resolver.resolve("source.md", "same")
    by_title = resolver.resolve("source.md", "Shared")

    assert by_stem.reason == "ambiguous"
    assert by_title.reason == "ambiguous"
    assert set(by_stem.candidate_node_ids) == {first.node_id, second.node_id}


def test_not_found_and_traversal_outside_vault_are_distinct() -> None:
    resolver = WikilinkResolver(())

    assert resolver.resolve("folder/source.md", "missing").reason == "not_found"
    assert (
        resolver.resolve("folder/source.md", "../../outside").reason
        == "invalid_target"
    )
    assert (
        resolver.resolve("folder/source.md", "safe/../../outside").reason
        == "invalid_target"
    )


def test_fake_folder_names_have_no_resolution_semantics() -> None:
    equipment = _node("20-equipment/device.md")
    resolver = WikilinkResolver((equipment,))

    assert resolver.resolve("10-projects/demo.md", "device").node_id == equipment.node_id
    assert resolver.resolve("10-projects/demo.md", "equipment").reason == "not_found"
