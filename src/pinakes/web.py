"""Ask-first Streamlit presentation layer for the Pinakes application service."""

from __future__ import annotations

import json
import sqlite3
import posixpath
from collections.abc import MutableMapping
from dataclasses import replace
from pathlib import Path
from typing import Any

from pinakes.answering import AnswerResult, GroundingStatus
from pinakes.answer_rendering import EntityNormalizer
from pinakes.application import (
    GenerationFailure,
    KnowledgeBaseState,
    PinakesApplication,
    RetrievalFailure,
    SystemNotReadyError,
    SystemStatus,
)
from pinakes.config import (
    ApplicationConfig,
    default_config_path,
    load_application_config,
    save_application_config,
)
from pinakes.context import EvidenceContext
from pinakes.interaction_log import configured_store


CHAT_HISTORY_KEY = "pinakes_chat_history"


def initialize_chat_history(
    state: MutableMapping[str, Any],
) -> list[dict[str, object]]:
    history = state.get(CHAT_HISTORY_KEY)
    if not isinstance(history, list):
        history = []
        state[CHAT_HISTORY_KEY] = history
    return history


def clear_chat_history(state: MutableMapping[str, Any]) -> None:
    state[CHAT_HISTORY_KEY] = []


def append_user_message(
    history: list[dict[str, object]],
    question: str,
) -> dict[str, object]:
    normalized = question.strip()
    if not normalized:
        raise ValueError("question cannot be empty")
    message: dict[str, object] = {"role": "user", "content": normalized}
    history.append(message)
    return message


def append_answer_message(
    history: list[dict[str, object]],
    result: AnswerResult,
) -> dict[str, object]:
    message = answer_result_to_message(result)
    history.append(message)
    return message


def append_error_message(
    history: list[dict[str, object]],
    error_message: str,
) -> dict[str, object]:
    message: dict[str, object] = {
        "role": "assistant",
        "content": "",
        "error": error_message.strip() or "Pinakes encountered an unexpected error.",
        "sources": [],
        "evidence": [],
        "grounding": None,
    }
    history.append(message)
    return message


def answer_result_to_message(result: AnswerResult) -> dict[str, object]:
    """Convert backend-owned grounding data into a session-safe UI record."""

    evidence_by_label = {
        source.label: source for source in result.evidence_context.sources
    }
    grounding: dict[str, object] = {
        "status": result.grounding_status.value,
        "evidence_count": len(result.all_sources),
        "citation_count": len(result.citations),
        "evidence_truncated": result.evidence_truncated,
        "unknown_citation_labels": list(result.unknown_citation_labels),
        "model_name": result.model_name,
    }
    if result.coverage_enforcement is not None:
        grounding["coverage_checked"] = True
        grounding["coverage_repair_applied"] = (
            result.coverage_enforcement.repair_triggered
        )
        grounding["coverage_before"] = result.coverage_enforcement.before.coverage
        grounding["coverage_after"] = result.coverage_enforcement.after.coverage
    if result.diagnostics is not None:
        grounding["processing_seconds"] = result.diagnostics.stage_seconds.get(
            "total_request"
        )
        grounding["route"] = result.diagnostics.route
    message: dict[str, object] = {
        "role": "assistant",
        "content": result.answer,
        "question": result.question,
        "error": None,
        "sources": [
            _citation_view(
                citation,
                title=(
                    evidence_by_label[citation.label].title
                    if citation.label in evidence_by_label
                    else None
                ),
            )
            for citation in result.citations
        ],
        "grounding": grounding,
        "evidence": evidence_view(result.evidence_context),
    }
    json.dumps(message, ensure_ascii=False)
    return message


def _citation_view(source: Any, *, title: str | None = None) -> dict[str, object]:
    return {
        "label": source.label,
        "source_path": normalize_source_path(source.source_path),
        "title": title,
        "heading_path": list(source.heading_path),
        "start_line": source.start_line,
        "end_line": source.end_line,
        "chunk_id": source.chunk_id,
    }


def evidence_view(context: EvidenceContext) -> list[dict[str, object]]:
    blocks = _split_rendered_evidence(context)
    normalizer = EntityNormalizer()
    items: list[dict[str, object]] = []
    for source, block in zip(context.sources, blocks, strict=True):
        visible_text = normalizer.clean_evidence_text(
            source.prompt_text if source.prompt_text is not None else source.text
        )
        if not any(character.isalnum() for character in visible_text):
            continue
        items.append(
            {
            **_citation_view(source, title=source.title),
            "text": visible_text,
            "text_truncated": source.text_truncated,
            "prompt_block": block,
            }
        )
    return items


def _split_rendered_evidence(context: EvidenceContext) -> list[str]:
    """Preserve the exact per-source blocks supplied to grounded generation."""

    if not context.sources:
        return []
    starts: list[int] = []
    search_from = 0
    for source in context.sources:
        marker = f"[{source.label}]\n"
        position = context.rendered_text.find(marker, search_from)
        if position < 0:
            raise ValueError(f"rendered evidence is missing label [{source.label}]")
        starts.append(position)
        search_from = position + len(marker)
    blocks: list[str] = []
    for index, start in enumerate(starts):
        if index + 1 == len(starts):
            blocks.append(context.rendered_text[start:])
        else:
            blocks.append(
                context.rendered_text[start : starts[index + 1]].removesuffix("\n\n")
            )
    return blocks


def format_line_range(start_line: int, end_line: int) -> str:
    if start_line == end_line:
        return f"Line {start_line}"
    return f"Lines {start_line}\N{EN DASH}{end_line}"


def normalize_source_path(value: str) -> str:
    normalized = value.strip().replace("\\", "/")
    if not normalized:
        return ""
    normalized = posixpath.normpath(normalized)
    return "" if normalized == "." else normalized


def active_configuration_view(config: ApplicationConfig) -> dict[str, str]:
    """Return the small, user-facing subset of active production settings."""

    return {
        "local_model": config.ollama_model,
        "retrieval": (
            "Integrated hierarchy"
            if config.integrated_candidate_retrieval_enabled
            else "Standard"
        ),
        "coverage": "On" if config.coverage_enforcement_enabled else "Off",
    }


def run_app() -> None:
    """Render the end-user application; import Streamlit only on demand."""

    st = _streamlit_module()
    st.set_page_config(page_title="Pinakes AI", layout="centered")
    history = initialize_chat_history(st.session_state)
    config_path = default_config_path()
    config_error: str | None = None
    try:
        config = load_application_config(config_path)
    except ValueError as exc:
        config_error = str(exc)
        config = ApplicationConfig(runtime_root=Path.cwd())
    application = _cached_application(st)(config)

    with st.sidebar:
        st.markdown("## Pinakes AI")
        page = st.radio("View", ("Ask", "Admin / Setup"), label_visibility="collapsed")
        st.caption("Local processing · Offline-first")
        st.caption("No cloud model or hosted embedding service is used.")
        if st.button("Clear conversation", use_container_width=True):
            clear_chat_history(st.session_state)
            st.rerun()

    if page == "Admin / Setup":
        _render_admin(st, application, config, config_path, config_error)
        return
    _render_ask(st, application, history, config, config_error)


def _render_ask(
    st: Any,
    application: PinakesApplication,
    history: list[dict[str, object]],
    config: ApplicationConfig,
    config_error: str | None,
) -> None:
    st.title("Pinakes AI")
    st.caption("Ask your laboratory knowledge base")
    if application.config.vault_kind == "demo":
        st.warning(
            "Demo mode: answers use fictional demonstration notes, not real laboratory knowledge."
        )
    if config_error is not None:
        st.warning("Pinakes configuration needs administrator attention.")

    status = application.get_system_status()
    _render_compact_status(st, status)
    _render_active_configuration(st, config)
    if not status.knowledge_base.ready:
        st.warning(status.knowledge_base.user_message)
    elif not status.local_model.ready:
        st.warning(status.local_model.user_message)
    elif status.knowledge_base.state is KnowledgeBaseState.UPDATED:
        st.info("Knowledge base updated")

    for message in history:
        _render_message(st, message)

    submitted = st.chat_input(
        "Ask your laboratory knowledge base...",
        disabled=not status.ready,
    )
    if not isinstance(submitted, str) or not submitted.strip():
        return
    user_message = append_user_message(history, submitted)
    _render_message(st, user_message)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Finding supporting evidence and preparing a local answer..."):
                result = application.ask(submitted)
            message = append_answer_message(history, result)
            try:
                store = configured_store()
                if store is not None:
                    message["interaction_id"] = store.record(
                        evidence_count=len(result.all_sources),
                        citation_count=len(result.citations),
                    )
                    message["interaction_db"] = str(store.path)
            except (OSError, sqlite3.Error):
                st.warning("Local metadata could not be saved. The answer is still available.")
        except (SystemNotReadyError, RetrievalFailure, GenerationFailure) as exc:
            message = append_error_message(history, str(exc))
        _render_assistant_body(st, message)


def _render_compact_status(st: Any, status: SystemStatus) -> None:
    knowledge, model, processing = st.columns(3)
    knowledge.metric(
        "Knowledge base",
        "Ready" if status.knowledge_base.ready else "Attention",
    )
    model.metric("Local model", "Ready" if status.local_model.ready else "Attention")
    processing.metric("Local processing", "Active")


def _render_active_configuration(st: Any, config: ApplicationConfig) -> None:
    active = active_configuration_view(config)
    st.caption(
        f"Model: {active['local_model']} · "
        f"Retrieval: {active['retrieval']} · "
        f"Coverage check: {active['coverage']}"
    )


def _render_admin(
    st: Any,
    application: PinakesApplication,
    config: ApplicationConfig,
    config_path: Path,
    config_error: str | None,
) -> None:
    st.title("Admin / Setup")
    st.caption("Deployment configuration and knowledge-base maintenance")
    st.info("This separates setup from ordinary use; it is not an authentication boundary.")
    if config_error is not None:
        st.error(f"Configuration error: {config_error}")

    with st.form("pinakes_setup"):
        vault_kind = st.selectbox(
            "Knowledge base type",
            ("laboratory", "demo"),
            index=0 if config.vault_kind == "laboratory" else 1,
            format_func=lambda value: (
                "Real laboratory Vault" if value == "laboratory" else "Bundled Demo Vault"
            ),
        )
        vault_value = st.text_input(
            "Laboratory Vault path",
            str(config.vault_path) if config.vault_path is not None else "",
        )
        ollama_model = st.text_input("Ollama model", config.ollama_model)
        ollama_url = st.text_input("Ollama URL", config.ollama_url)
        integrated_candidate_retrieval_enabled = st.checkbox(
            "Use integrated hierarchical retrieval",
            value=config.integrated_candidate_retrieval_enabled,
            help=(
                "Combines the standard production retriever with the accepted "
                "document and within-document hierarchy."
            ),
        )
        coverage_enforcement_enabled = st.checkbox(
            "Verify supported answer coverage",
            value=config.coverage_enforcement_enabled,
            help=(
                "Checks generated answers for supported required information and "
                "may append a bounded cited repair. This can add substantial latency."
            ),
        )
        save = st.form_submit_button("Save configuration")
    if save:
        try:
            updated = replace(
                config,
                vault_path=Path(vault_value) if vault_value.strip() else None,
                vault_kind=vault_kind,
                ollama_model=ollama_model,
                ollama_url=ollama_url,
                integrated_candidate_retrieval_enabled=(
                    integrated_candidate_retrieval_enabled
                ),
                coverage_enforcement_enabled=coverage_enforcement_enabled,
            )
            saved_path = save_application_config(updated, config_path)
        except (OSError, TypeError, ValueError) as exc:
            st.error(f"Configuration was not saved: {exc}")
        else:
            clear_chat_history(st.session_state)
            _cached_application(st).clear()
            st.success(f"Configuration saved to {saved_path}")
            st.rerun()

    diagnostics = application.get_admin_diagnostics()
    st.markdown("### System readiness")
    kb_column, model_column = st.columns(2)
    kb_column.metric(
        "Knowledge base",
        "Ready" if diagnostics.knowledge_state in {"ready", "updated"} else "Attention",
    )
    model_column.metric(
        "Local model",
        "Ready" if diagnostics.model_state == "ready" else "Attention",
    )
    st.caption(diagnostics.knowledge_detail)
    st.caption(diagnostics.model_detail)
    if diagnostics.last_application_error:
        st.caption(f"Last Ask error: {diagnostics.last_application_error}")
    if st.button("Check readiness now"):
        diagnostics = application.get_admin_diagnostics(refresh=True)
        st.success("Readiness check completed.")

    st.markdown("### Knowledge base")
    st.write(
        "Mode: "
        + ("Real laboratory" if config.vault_kind == "laboratory" else "Demo only")
    )
    st.write(f"Configured Vault: {diagnostics.configured_vault or 'Not configured'}")
    st.write(
        "Documents: "
        + (str(diagnostics.document_count) if diagnostics.document_count is not None else "—")
    )
    st.write(
        "Chunks: "
        + (str(diagnostics.chunk_count) if diagnostics.chunk_count is not None else "—")
    )
    st.write(f"Last indexed: {diagnostics.last_indexed or '—'}")
    if diagnostics.last_update is not None:
        _render_update_report(st, diagnostics.last_update)

    st.markdown("### Maintenance")
    state = diagnostics.knowledge_state
    if state == KnowledgeBaseState.INITIAL_SETUP_REQUIRED.value:
        if st.button("Build initial index", type="primary"):
            result = application.rebuild_index()
            if result.ready:
                st.success(result.admin_message)
            else:
                st.error(result.admin_message)
    confirm = st.checkbox("I understand that rebuild replaces the selected Pinakes index artifacts.")
    if st.button("Rebuild knowledge base", disabled=not confirm):
        result = application.rebuild_index()
        if result.ready:
            st.success(result.admin_message)
        else:
            st.error(result.admin_message)

    with st.expander("Advanced configuration and paths", expanded=False):
        st.write(f"Runtime root: {diagnostics.runtime_root}")
        st.write(f"Embedding model: {config.embedding_model}")
        st.write(f"Reranker model: {config.reranker_model}")
        st.write(f"Retrieval path: {config.retrieval_mode}")
        st.write(f"Collection: {config.collection_name}")
        st.write(f"Chunks snapshot: {config.chunks_path}")
        st.write(f"Index state: {config.state_path}")
        st.write(f"Update journal: {config.journal_path}")


def _render_update_report(st: Any, report: Any) -> None:
    st.caption(
        f"Added: {len(report.added_documents)} · "
        f"Modified: {len(report.modified_documents)} · "
        f"Deleted: {len(report.deleted_documents)} · "
        f"Unchanged: {len(report.unchanged_documents)} · "
        f"Embedded chunks: {report.embedded_chunks}"
    )


def _render_message(st: Any, message: dict[str, object]) -> None:
    role = str(message.get("role", "assistant"))
    with st.chat_message(role):
        if role == "assistant":
            _render_assistant_body(st, message)
        else:
            st.markdown(str(message.get("content", "")))


def _render_assistant_body(st: Any, message: dict[str, object]) -> None:
    error = message.get("error")
    if isinstance(error, str) and error:
        st.error(error)
        return

    _render_feedback(st, message)
    st.markdown("### Answer")
    st.markdown(str(message.get("content", "")))
    sources = message.get("sources")
    st.markdown("### Sources")
    if isinstance(sources, list) and sources:
        for index, source in enumerate(sources, start=1):
            if isinstance(source, dict):
                st.markdown(f"{index}. {_source_markdown(source)}")
    else:
        st.caption("No source was cited in the generated answer.")

    grounding = message.get("grounding")
    if isinstance(grounding, dict):
        model_name = grounding.get("model_name")
        processing_seconds = grounding.get("processing_seconds")
        route = grounding.get("route")
        summary = []
        if isinstance(model_name, str) and model_name:
            summary.append(f"Model: {model_name}")
        if isinstance(route, str) and route:
            summary.append(f"Route: {route}")
        if isinstance(processing_seconds, (int, float)):
            summary.append(f"Completed locally in {processing_seconds:.1f}s")
        if summary:
            st.caption(" · ".join(summary))
        status = grounding.get("status")
        if status == GroundingStatus.INSUFFICIENT_EVIDENCE.value:
            st.info("The indexed evidence was insufficient for a grounded answer.")
        elif status == GroundingStatus.UNCITED.value:
            st.warning("The answer did not contain a valid Pinakes source label.")

    evidence = message.get("evidence")
    st.markdown("### Supporting evidence")
    if not isinstance(evidence, list) or not evidence:
        st.caption("No supporting evidence was supplied.")
        return
    for index, item in enumerate(evidence, start=1):
        if not isinstance(item, dict):
            continue
        text = str(item.get("text", "")).strip()
        if not any(character.isalnum() for character in text):
            continue
        title = str(item.get("title") or item.get("source_path") or f"Source {index}")
        with st.expander(f"Source {index} — {title}", expanded=False):
            st.markdown(_source_markdown(item))
            st.markdown(text)
            if item.get("text_truncated"):
                st.caption("This evidence was truncated to fit the local model context.")


def _source_markdown(source: dict[str, object]) -> str:
    label = str(source.get("label", ""))
    path = normalize_source_path(str(source.get("source_path", "")))
    title = source.get("title")
    headings_value = source.get("heading_path")
    headings = (
        [str(value) for value in headings_value if str(value).strip()]
        if isinstance(headings_value, list)
        else []
    )
    start_line = int(source.get("start_line", 0))
    end_line = int(source.get("end_line", start_line))
    display = f"**[{label}] {title}** — `{path}`" if title else f"**[{label}] {path}**"
    details = []
    if headings:
        details.append(" › ".join(headings))
    details.append(format_line_range(start_line, end_line))
    return display + "  \n" + " · ".join(details)


_CACHED_APPLICATION_BUILDERS: dict[int, Any] = {}


def _cached_application(st: Any) -> Any:
    key = id(st)
    cached = _CACHED_APPLICATION_BUILDERS.get(key)
    if cached is None:
        cached = st.cache_resource(show_spinner=False, scope="session")(
            PinakesApplication
        )
        _CACHED_APPLICATION_BUILDERS[key] = cached
    return cached


def _streamlit_module() -> Any:
    try:
        import streamlit
    except ImportError as exc:
        raise RuntimeError(
            'The Web UI requires the optional dependency: pip install -e ".[web]"'
        ) from exc
    return streamlit


__all__ = [
    "CHAT_HISTORY_KEY",
    "active_configuration_view",
    "answer_result_to_message",
    "append_answer_message",
    "append_error_message",
    "append_user_message",
    "clear_chat_history",
    "evidence_view",
    "format_line_range",
    "initialize_chat_history",
    "normalize_source_path",
    "run_app",
]

if __name__ == "__main__":
    run_app()


def _render_feedback(st: Any, message: dict[str, object]) -> None:
    identity = message.get("interaction_id")
    if not isinstance(identity, str):
        return
    st.caption("Local feedback stores counts and your rating; question and answer text are not saved.")
    store = configured_store()
    if store is None or str(store.path) != message.get("interaction_db"):
        return
    with st.form(f"feedback_{identity}"):
        useful = st.selectbox("Was this answer useful?", ("Useful", "Not useful"))
        submitted = st.form_submit_button("Save feedback")
    if submitted:
        try:
            store.feedback(identity, useful == "Useful")
        except (OSError, ValueError, sqlite3.Error):
            st.warning("Feedback could not be saved locally.")
        else:
            st.success("Feedback saved locally.")
