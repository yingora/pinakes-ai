from pinakes.hierarchical_retrieval import HierarchicalRetriever, build_document_records
from pinakes.models import Chunk
from pinakes.query_planning import QueryPlanner


class KeywordEmbeddings:
    model_name = "keyword-test"

    def embed_documents(self, texts):
        return [self._vector(text) for text in texts]

    def embed_query(self, text):
        return self._vector(text)

    @staticmethod
    def _vector(text):
        lowered = text.casefold()
        return [
            float(lowered.count("acquisition")),
            float(lowered.count("reconstruct")),
            float(lowered.count("calibration")),
        ]


def chunk(chunk_id, source, title, heading, text, line=1):
    return Chunk(
        chunk_id=chunk_id,
        doc_id=source,
        text=text,
        source_path=source,
        title=title,
        heading_path=[title, heading],
        start_line=line,
        end_line=line + 1,
        vault_section=source.split("/", 1)[0],
        doc_type="general",
        is_template=False,
        content_hash=chunk_id,
        wikilinks=[],
        has_table=False,
        has_code_block=False,
        has_list=False,
    )


def test_document_identity_groups_chunks_by_normalized_source() -> None:
    records = build_document_records(
        [
            chunk("a", r"50-code-index\control.md", "Control", "Role", "Acquisition"),
            chunk("b", "50-code-index/control.md", "Control", "Warnings", "Do not reconstruct"),
        ]
    )

    assert len(records) == 1
    assert records[0].source_path == "50-code-index/control.md"
    assert [item.chunk_id for item in records[0].chunks] == ["a", "b"]


def test_document_first_then_within_document_retrieval_is_bounded() -> None:
    control = [
        chunk("control-header", "50-code-index/control.md", "Control", "Header", "Repository metadata"),
        chunk("control-role", "50-code-index/control.md", "Control", "Role", "Runs acquisition and does not reconstruct images", 3),
        chunk("control-extra", "50-code-index/control.md", "Control", "Notes", "Unrelated maintenance", 5),
    ]
    reconstruction = [
        chunk("recon-role", "50-code-index/recon.md", "Reconstruction", "Role", "Reconstruct conventional data")
    ]
    unrelated = [
        chunk("other", "20-equipment/camera.md", "Camera", "Use", "Acquisition camera calibration")
    ]
    retriever = HierarchicalRetriever(
        [*control, *reconstruction, *unrelated],
        KeywordEmbeddings(),
        document_k=2,
        chunks_per_document=1,
    )

    results = retriever.search("Which repository runs acquisition and reconstructs data?", top_k=10)

    assert len({item.chunk.source_path for item in results}) <= 2
    assert all(
        sum(other.chunk.source_path == item.chunk.source_path for other in results) <= 1
        for item in results
    )
    assert "control-role" in {item.chunk.chunk_id for item in results}
    selected_documents = {
        item.source_path for item in retriever.last_diagnostics.documents if item.selected
    }
    assert all(item.chunk.source_path in selected_documents for item in results)


def test_stage_two_never_leaks_chunks_from_unselected_documents() -> None:
    selected = chunk("selected", "50-code-index/control.md", "Control", "Role", "Acquisition repository")
    tempting = chunk("tempting", "notes/tempting.md", "Tempting", "Exact", "Acquisition acquisition acquisition")
    retriever = HierarchicalRetriever(
        [selected, tempting], KeywordEmbeddings(), document_k=1, chunks_per_document=2
    )

    results = retriever.search("Control acquisition repository", top_k=10)
    selected_sources = {
        item.source_path for item in retriever.last_diagnostics.documents if item.selected
    }

    assert len(selected_sources) == 1
    assert {item.chunk.source_path for item in results} <= selected_sources


def test_multi_need_document_retrieval_gives_each_need_a_bounded_seed() -> None:
    chunks = [
        chunk("control", "50-code-index/control.md", "Control", "Role", "Controls acquisition and does not reconstruct images"),
        chunk("recon", "50-code-index/recon.md", "Recon", "Role", "Reconstructs conventional data"),
        chunk("ai", "50-code-index/ai.md", "AI", "Scope", "Prepares models and a forward model for training"),
        chunk("noise", "notes/noise.md", "Noise", "Notes", "Aurora AI Aurora AI Aurora AI"),
    ]
    retriever = HierarchicalRetriever(
        chunks, KeywordEmbeddings(), document_k=3, chunks_per_document=1
    )
    question = (
        "Which repository runs Aurora acquisition, which reconstructs conventional "
        "Aurora data, and which prepares Aurora AI models?"
    )
    plan = QueryPlanner().plan(question)

    results = retriever.search_with_plan(question, plan=plan, top_k=10)

    selected_sources = {
        item.source_path for item in retriever.last_diagnostics.documents if item.selected
    }
    assert "50-code-index/control.md" in selected_sources
    assert "control" in {item.chunk.chunk_id for item in results}
    assert len(selected_sources) <= 3
