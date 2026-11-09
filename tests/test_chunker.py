from pathlib import Path

from pinakes.chunker import chunk_document
from pinakes.markdown_parser import parse_document


def test_line_number_correctness() -> None:
    text = "Intro\n\n# One\nBody\n\n## Two\nMore"
    document = parse_document(Path("note.md"), text)

    chunks = chunk_document(document)

    assert chunks[0].start_line == 3
    assert chunks[0].end_line == 5
    assert chunks[1].start_line == 6
    assert chunks[1].end_line == 7


def test_tables_remain_intact_when_splitting() -> None:
    text = "# Data\n\nIntro paragraph.\n\n| A | B |\n| - | - |\n| 1 | 2 |\n\nFinal paragraph."
    document = parse_document(Path("note.md"), text)

    chunks = chunk_document(document, max_chunk_chars=35, overlap_chars=0)

    table_chunks = [chunk for chunk in chunks if "| A | B |" in chunk.text]
    assert len(table_chunks) == 1
    assert "| - | - |" in table_chunks[0].text
    assert "| 1 | 2 |" in table_chunks[0].text


def test_fenced_code_blocks_remain_intact_when_splitting() -> None:
    text = "# Code\n\nIntro.\n\n```python\nprint('a')\nprint('b')\n```\n\nAfter."
    document = parse_document(Path("note.md"), text)

    chunks = chunk_document(document, max_chunk_chars=45, overlap_chars=0)

    code_chunks = [chunk for chunk in chunks if "```python" in chunk.text]
    assert len(code_chunks) == 1
    assert "print('b')" in code_chunks[0].text
    assert code_chunks[0].text.count("```") == 2


def test_long_section_splits_on_paragraph_boundaries() -> None:
    paragraphs = [f"Paragraph {index} " + ("x" * 30) for index in range(6)]
    text = "# Long\n\n" + "\n\n".join(paragraphs)
    document = parse_document(Path("note.md"), text)

    chunks = chunk_document(document, max_chunk_chars=95, overlap_chars=0)

    assert len(chunks) > 1
    assert all(chunk.text.startswith("# Long") or chunk.text.startswith("Paragraph") for chunk in chunks)
    assert all(len(chunk.text) <= 95 for chunk in chunks)


def test_empty_files_produce_zero_chunks() -> None:
    document = parse_document(Path("empty.md"), "")

    assert chunk_document(document) == []


def test_stable_chunk_ids_repeat() -> None:
    document = parse_document(Path("note.md"), "# Same\n\nText")

    first = chunk_document(document)
    second = chunk_document(document)

    assert [chunk.chunk_id for chunk in first] == [chunk.chunk_id for chunk in second]


def test_chunk_wikilinks_are_extracted() -> None:
    document = parse_document(Path("note.md"), "# Link\nSee [[Target|Alias]].")

    chunks = chunk_document(document)

    assert chunks[0].wikilinks[0].target == "Target"
    assert chunks[0].wikilinks[0].alias == "Alias"


def _assert_lossless_bounded_split(
    text: str,
    *,
    max_chunk_chars: int,
    overlap_chars: int = 0,
) -> list[str]:
    chunks = chunk_document(
        parse_document(Path("note.md"), text),
        max_chunk_chars=max_chunk_chars,
        overlap_chars=overlap_chars,
    )

    assert chunks
    assert all(chunk.text.strip() for chunk in chunks)
    assert all(len(chunk.text) <= max_chunk_chars for chunk in chunks)
    assert "".join(chunk.text for chunk in chunks) == text
    assert [chunk.start_line for chunk in chunks] == sorted(
        chunk.start_line for chunk in chunks
    )
    return [chunk.chunk_id for chunk in chunks]


def test_oversized_paragraph_splits_without_content_loss() -> None:
    text = "First sentence has detail. Second sentence has more detail! " * 5

    _assert_lossless_bounded_split(text, max_chunk_chars=55)


def test_oversized_single_sentence_uses_whitespace_fallback() -> None:
    text = "This " + "measurement " * 20 + "finished."

    _assert_lossless_bounded_split(text, max_chunk_chars=40)


def test_oversized_single_token_uses_hard_character_fallback() -> None:
    text = "spectrometer" * 20

    _assert_lossless_bounded_split(text, max_chunk_chars=31)


def test_oversized_fenced_code_block_is_bounded_and_keeps_flags() -> None:
    text = "```python\n" + "\n".join(f"print({index})" for index in range(20)) + "\n```"
    document = parse_document(Path("code.md"), text)

    chunks = chunk_document(document, max_chunk_chars=35, overlap_chars=10)

    assert "".join(chunk.text for chunk in chunks) == text
    assert all(len(chunk.text) <= 35 for chunk in chunks)
    assert all(chunk.has_code_block for chunk in chunks)
    assert [(chunk.start_line, chunk.end_line) for chunk in chunks] == sorted(
        (chunk.start_line, chunk.end_line) for chunk in chunks
    )


def test_oversized_table_prefers_rows_and_keeps_flags() -> None:
    text = "\n".join(
        ["| Item | Value |", "|---|---|"]
        + [f"| sample-{index} | measurement-{index} |" for index in range(12)]
    )
    document = parse_document(Path("table.md"), text)

    chunks = chunk_document(document, max_chunk_chars=48, overlap_chars=12)

    assert "".join(chunk.text for chunk in chunks) == text
    assert all(len(chunk.text) <= 48 for chunk in chunks)
    assert all(chunk.has_table for chunk in chunks)


def test_oversized_fallback_is_stable_and_does_not_apply_overlap() -> None:
    text = "word " * 80
    document = parse_document(Path("note.md"), text)

    first = chunk_document(document, max_chunk_chars=30, overlap_chars=20)
    second = chunk_document(document, max_chunk_chars=30, overlap_chars=20)

    assert "".join(chunk.text for chunk in first) == text
    assert [chunk.chunk_id for chunk in first] == [chunk.chunk_id for chunk in second]
    assert all(len(chunk.text) <= 30 for chunk in first)


def test_normal_block_overlap_never_breaks_size_bound() -> None:
    text = "# Note\n\n" + "\n\n".join(
        f"Paragraph {index} has useful detail." for index in range(8)
    )

    chunks = chunk_document(
        parse_document(Path("note.md"), text),
        max_chunk_chars=65,
        overlap_chars=50,
    )

    assert all(len(chunk.text) <= 65 for chunk in chunks)
