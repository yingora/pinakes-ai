"""Original-source provenance across ingestion, chunk splitting and answers."""
from pathlib import Path
from types import SimpleNamespace

import pytest
from pinakes.answering import AnswerGenerator
from pinakes.canonical_facts import CanonicalFactInterpreter
from pinakes.chunker import chunk_document
from pinakes.context import ContextBuilder
from pinakes.indexing import load_chunks
from pinakes.llm import ChatResponse
from pinakes.markdown_parser import parse_document
from pinakes.prompting import GroundedPromptBuilder
from pinakes.vector_store import SearchResult


@pytest.mark.parametrize('newline', ['\n', '\r\n'])
@pytest.mark.parametrize('closing', ['---', '...'])
@pytest.mark.parametrize('bom', ['', '\ufeff'])
def test_metadata_is_not_evidence_and_headings_use_original_lines(newline, closing, bom):
    raw = bom + newline.join(['---', 'title: Wrong title', 'secret: "[[Private]]"',
                              closing, '', '# Aurora', 'Owner is Mira.', '', '## Notes', 'Use camera.'])
    document = parse_document(Path('Aurora.md'), raw)
    chunks = chunk_document(document)
    assert document.title == 'Aurora'
    assert document.body_start_line == 5
    assert not document.wikilinks
    assert [(c.start_line, c.end_line) for c in chunks] == [(6, 8), (9, 10)]
    assert all('secret:' not in c.text and 'Wrong title' not in c.text for c in chunks)
    for chunk in chunks:
        assert chunk.text == '\n'.join(raw.splitlines()[chunk.start_line-1:chunk.end_line])


def test_headingless_body_and_metadata_only_document():
    raw = '---\ntitle: Metadata\n---\nOwner is Mira.\nSecond line.'
    document = parse_document(Path('note.md'), raw)
    chunk, = chunk_document(document)
    assert document.title == 'note'
    assert (chunk.start_line, chunk.end_line) == (4, 5)
    assert chunk.text == 'Owner is Mira.\nSecond line.'
    assert chunk_document(parse_document(Path('empty.md'), '---\ntitle: Only\n---\n')) == []


def test_unclosed_and_nonleading_delimiters_are_not_silently_discarded():
    for raw in ('---\nA thematic break and body', '# Body\n---\nMore text'):
        document = parse_document(Path('note.md'), raw)
        assert document.text == raw
        assert document.body_start_line == 1


def test_hash_covers_metadata_even_when_body_does_not():
    a = parse_document(Path('note.md'), '---\ntag: one\n---\nBody')
    b = parse_document(Path('note.md'), '---\ntag: two\n---\nBody')
    assert a.text == b.text == 'Body'
    assert a.content_hash != b.content_hash


@pytest.mark.parametrize('overlap', [0, 25])
def test_split_blocks_and_fact_annotations_keep_physical_source_lines(overlap):
    raw = '---\ntag: demo\n---\n# Aurora\n- Owner: Mira\n- Operator: Leo\n\n\n\n' + '\n'.join(
        f'- Field {i}: value {i}' for i in range(15))
    document = parse_document(Path('Aurora.md'), raw)
    chunks = chunk_document(document, max_chunk_chars=85, overlap_chars=overlap)
    assert len(chunks) > 1
    for chunk in chunks:
        # Every rendered line maps to its original physical line, including blank gaps.
        for offset, line in enumerate(chunk.text.splitlines()):
            assert line in raw.splitlines()[chunk.start_line - 1 + offset]
        context = ContextBuilder().build([SearchResult(chunk, 1.0)])
        for fact in CanonicalFactInterpreter().interpret(context):
            assert fact.exact_fragment in raw.splitlines()[fact.source_line-1]


def test_citation_labels_bind_to_filtered_sources_and_original_spans():
    raw = '---\ntitle: Ignore\n---\n# Aurora\nOwner is Mira.\n'
    chunk, = chunk_document(parse_document(Path('notes/Aurora.md'), raw))
    class Retriever:
        def search(self, query, *, top_k=5):
            return [SearchResult(chunk, 1.0), SearchResult(chunk, 0.5)]
    class Model:
        model_name = 'fake'
        def chat(self, messages):
            assert any('Lines: 4-5' in m.content for m in messages)
            assert all('title: Ignore' not in m.content for m in messages)
            return ChatResponse('Mira owns Aurora [S1]. Unknown [S9].', 'fake')
    result = AnswerGenerator(Retriever(), ContextBuilder(), GroundedPromptBuilder(), Model(),
        evidence_assembler=SimpleNamespace(assemble=lambda results, **kwargs: results)).answer('Who owns Aurora?')
    assert len(result.citations) == 1
    citation, = result.citations
    assert (citation.source_path, citation.start_line, citation.end_line) == ('notes/Aurora.md', 4, 5)
    assert citation.chunk_id == chunk.chunk_id
    assert result.unknown_citation_labels == ('S9',)


def test_reassembled_small_blocks_do_not_insert_fictional_line_breaks():
    raw = '# Aurora\n- Owner: Mira\n\n\n\n- Operator: Leo\n\nLong paragraph ' + 'x ' * 50
    chunks = chunk_document(parse_document(Path('note.md'), raw), max_chunk_chars=80, overlap_chars=20)
    for chunk in chunks:
        for offset, line in enumerate(chunk.text.splitlines()):
            assert line in raw.splitlines()[chunk.start_line - 1 + offset]
        context = ContextBuilder().build([SearchResult(chunk, 1.0)])
        for fact in CanonicalFactInterpreter().interpret(context):
            assert fact.exact_fragment in raw.splitlines()[fact.source_line-1]


def test_source_spans_across_300_mixed_markdown_configurations():
    from itertools import product
    blocks = ['Paragraph alpha.', '- Owner: Mira\n- Operator: Leo',
              '```python\nx=1\n```', '| A | B |\n|---|---|\n| 1 | 2 |', '> quote\n> second']
    for left, right, gap, limit in product(blocks, blocks, range(1, 5), [35, 70, 100]):
        raw = '---\ntitle: excluded\n---\n# Aurora\n' + left + '\n' * gap + right + '\n\nEnd.'
        chunks = chunk_document(parse_document(Path('synthetic.md'), raw), max_chunk_chars=limit, overlap_chars=10)
        for chunk in chunks:
            assert len(chunk.text) <= limit
            for offset, line in enumerate(chunk.text.splitlines()):
                assert line in raw.splitlines()[chunk.start_line - 1 + offset], (left, right, gap, limit)
