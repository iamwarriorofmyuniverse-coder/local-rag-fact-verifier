"""Streamlit UI for the 100% Local RAG & Fact-Verification Engine."""

from __future__ import annotations

import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from ingest import (
    DEFAULT_COLLECTION_NAME,
    DEFAULT_EMBED_MODEL,
    DEFAULT_OLLAMA_URL,
    OllamaEmbedError,
    clear_index,
    get_index_stats,
    ingest_directory,
)
from verifier import (
    DEFAULT_CHAT_MODEL,
    FactVerifier,
    OllamaChatError,
    VerificationResult,
    list_ollama_chat_models,
)

load_dotenv()

DATA_DIR = Path(os.getenv("DATA_DIR", "./data"))
CHROMA_DIR = Path(os.getenv("CHROMA_DB_DIR", "./chroma_db"))

st.set_page_config(
    page_title="Local RAG & Fact-Verification Engine",
    page_icon="🔍",
    layout="wide",
)


def _init_session_state() -> None:
    if "messages" not in st.session_state:
        st.session_state["messages"] = []
    if "uploaded_signatures" not in st.session_state:
        st.session_state["uploaded_signatures"] = set()
    if "pending_prompt" not in st.session_state:
        st.session_state["pending_prompt"] = None
    if "uploader_key" not in st.session_state:
        st.session_state["uploader_key"] = 0
    if "user_cleared_index" not in st.session_state:
        st.session_state["user_cleared_index"] = False
    if "auto_indexed_once" not in st.session_state:
        st.session_state["auto_indexed_once"] = False


def _render_verification_turn(result: VerificationResult) -> None:
    """Render an answer alongside exact source snippets and contradiction alerts."""
    col_answer, col_sources = st.columns([1.25, 1.0], gap="large")

    with col_answer:
        st.markdown("#### Verified Answer")
        if result.citation_compliant and not result.insufficient_evidence:
            st.success(f"Citation Check Passed ({len(result.citations_used)} cited source(s))")
        elif result.insufficient_evidence:
            st.info("Insufficient evidence found in indexed local documents.")
        else:
            details = []
            if result.ungrounded_claims:
                details.append(f"{len(result.ungrounded_claims)} ungrounded claim(s)")
            if result.invalid_citations:
                details.append(f"{len(result.invalid_citations)} invalid citation(s)")
            st.warning("Citation Compliance Warning: " + ", ".join(details))

        st.markdown(result.answer)

        if result.contradictions:
            st.error(f"Cross-Document Contradictions Flagged ({len(result.contradictions)})")
            for idx, conflict in enumerate(result.contradictions, start=1):
                with st.container(border=True):
                    st.markdown(f"**Conflict {idx}: {conflict.topic}**")
                    st.markdown(f"- **Source A** `{conflict.source_a}`: {conflict.claim_a}")
                    st.markdown(f"- **Source B** `{conflict.source_b}`: {conflict.claim_b}")
                    st.caption(conflict.explanation)

    with col_sources:
        st.markdown("#### Exact Source Snippets")
        if not result.retrieved_chunks:
            st.caption("No chunks retrieved from ChromaDB.")
            return

        for idx, chunk in enumerate(result.retrieved_chunks, start=1):
            with st.expander(
                f"{idx}. {chunk.citation} — similarity {chunk.score:.2f}",
                expanded=(idx <= 3),
            ):
                st.caption(f"Source path: `{chunk.source_path}`")
                st.code(chunk.text, language=None)


def _pick_default_model(installed_models: list[str]) -> str:
    preferred = [DEFAULT_CHAT_MODEL, "llama3.2", "qwen2.5", "gemma3:4b", "llama3:8b"]
    for candidate in preferred:
        if candidate in installed_models:
            return candidate
        for available in installed_models:
            if available.split(":")[0] == candidate:
                return available
    return installed_models[0] if installed_models else DEFAULT_CHAT_MODEL


def main() -> None:
    _init_session_state()
    data_dir = Path(os.getenv("DATA_DIR", str(DATA_DIR)))
    chroma_dir = Path(os.getenv("CHROMA_DB_DIR", str(CHROMA_DIR)))
    data_dir.mkdir(parents=True, exist_ok=True)
    chroma_dir.mkdir(parents=True, exist_ok=True)

    st.title("Local RAG & Fact-Verification Engine")
    st.caption(
        "100% local document indexing & cross-reference verification powered by "
        "Ollama (`nomic-embed-text`), ChromaDB, PyMuPDF, and Streamlit."
    )

    with st.sidebar:
        st.header("Configuration")
        ollama_url = st.text_input("Ollama Base URL", value=DEFAULT_OLLAMA_URL)
        embed_model = st.text_input("Embedding Model", value=DEFAULT_EMBED_MODEL)

        installed_chat_models = list_ollama_chat_models(ollama_url)
        if installed_chat_models:
            default_choice = _pick_default_model(installed_chat_models)
            options = installed_chat_models + ["Custom..."]
            selected = st.selectbox(
                "Verification LLM",
                options=options,
                index=options.index(default_choice),
            )
            chat_model = (
                st.text_input("Custom LLM Model", value=DEFAULT_CHAT_MODEL)
                if selected == "Custom..."
                else selected
            )
        else:
            chat_model = st.text_input("Verification LLM", value=DEFAULT_CHAT_MODEL)

        top_k = st.slider("Top-K Retrieved Chunks", min_value=1, max_value=12, value=6)

        # Auto-index ./data out of the box when ChromaDB is empty on startup.
        initial_stats = get_index_stats(chroma_dir=chroma_dir, collection_name=DEFAULT_COLLECTION_NAME)
        if (
            initial_stats["total_chunks"] == 0
            and not st.session_state["user_cleared_index"]
            and not st.session_state["auto_indexed_once"]
            and any(data_dir.iterdir())
        ):
            st.session_state["auto_indexed_once"] = True
            try:
                ingest_directory(
                    data_dir=data_dir,
                    chroma_dir=chroma_dir,
                    ollama_url=ollama_url,
                    embed_model=embed_model,
                    rebuild=False,
                )
            except OllamaEmbedError as exc:
                st.warning(f"Auto-index skipped until Ollama is ready: {exc}")

        st.divider()
        st.header("Upload & Auto-Index")
        uploaded_files = st.file_uploader(
            "Drag and drop `.pdf`, `.md`, `.txt`, or `.py` files",
            type=["pdf", "md", "txt", "py"],
            accept_multiple_files=True,
            key=f"uploader_{st.session_state['uploader_key']}",
        )

        if uploaded_files:
            new_files_saved = []
            for uploaded in uploaded_files:
                sig = (uploaded.name, uploaded.size)
                if sig in st.session_state["uploaded_signatures"]:
                    continue
                safe_name = Path(uploaded.name).name
                dest_path = data_dir / safe_name
                dest_path.write_bytes(uploaded.getbuffer())
                st.session_state["uploaded_signatures"].add(sig)
                new_files_saved.append(safe_name)

            if new_files_saved:
                st.session_state["user_cleared_index"] = False
                with st.spinner(f"Indexing {', '.join(new_files_saved)}..."):
                    try:
                        summary = ingest_directory(
                            data_dir=data_dir,
                            chroma_dir=chroma_dir,
                            ollama_url=ollama_url,
                            embed_model=embed_model,
                            rebuild=False,
                        )
                        st.success(
                            f"Indexed {summary.files_indexed} file(s), "
                            f"{summary.chunks_stored} chunk(s) stored."
                        )
                    except OllamaEmbedError as exc:
                        st.error(str(exc))

        st.divider()
        st.header("Vector Index Controls")
        col_sync, col_rebuild = st.columns(2)
        with col_sync:
            if st.button("Sync ./data", use_container_width=True):
                st.session_state["user_cleared_index"] = False
                with st.spinner("Indexing ./data..."):
                    try:
                        summary = ingest_directory(
                            data_dir=data_dir,
                            chroma_dir=chroma_dir,
                            ollama_url=ollama_url,
                            embed_model=embed_model,
                            rebuild=False,
                        )
                        st.success(
                            f"Indexed {summary.files_indexed}, skipped {summary.files_skipped} "
                            f"(total {summary.total_collection_chunks} chunks)."
                        )
                    except OllamaEmbedError as exc:
                        st.error(str(exc))

        with col_rebuild:
            if st.button("Rebuild Index", type="primary", use_container_width=True):
                st.session_state["user_cleared_index"] = False
                with st.spinner("Rebuilding ChromaDB index..."):
                    try:
                        summary = ingest_directory(
                            data_dir=data_dir,
                            chroma_dir=chroma_dir,
                            ollama_url=ollama_url,
                            embed_model=embed_model,
                            rebuild=True,
                        )
                        st.success(
                            f"Rebuilt index: {summary.total_collection_chunks} chunks across "
                            f"{summary.files_indexed} file(s)."
                        )
                    except OllamaEmbedError as exc:
                        st.error(str(exc))

        if st.button("Clear Vector Index", use_container_width=True):
            clear_index(chroma_dir=chroma_dir, collection_name=DEFAULT_COLLECTION_NAME)
            st.session_state["uploaded_signatures"] = set()
            st.session_state["uploader_key"] += 1
            st.session_state["user_cleared_index"] = True
            st.warning("Cleared all vectors from ChromaDB.")

        stats = get_index_stats(chroma_dir=chroma_dir, collection_name=DEFAULT_COLLECTION_NAME)
        st.metric("Indexed Chunks", stats["total_chunks"])
        if stats["files"]:
            st.caption("Indexed Sources:")
            for src, info in sorted(stats["files"].items()):
                st.markdown(f"- `{src}` ({info['chunks']} chunks)")
        else:
            st.info("Index is empty. Click **Sync ./data** or **Rebuild Index** to index `data/sample_specs.txt`.")

    st.subheader("Fact-Check & Cross-Reference Chat")
    q1, q2, q3 = st.columns(3)
    if q1.button("Check compute & battery specs", use_container_width=True):
        st.session_state["pending_prompt"] = (
            "What are the SoC, RAM, storage, and holdover battery specs for AetherNode X1?"
        )
    if q2.button("Check API limits & latency SLA", use_container_width=True):
        st.session_state["pending_prompt"] = (
            "What are the API rate limits and first-token latency guarantees?"
        )
    if q3.button("Cross-reference for contradictions", use_container_width=True):
        st.session_state["pending_prompt"] = (
            "Cross-reference all documents and flag any contradictions in numbers, limits, or policies."
        )

    for msg in st.session_state["messages"]:
        with st.chat_message(msg["role"]):
            if msg["role"] == "user":
                st.markdown(msg["content"])
            else:
                _render_verification_turn(VerificationResult.model_validate(msg["result"]))

    user_input = st.chat_input("Ask a question or paste a claim to fact-check against local files...")
    prompt = user_input or st.session_state.pop("pending_prompt", None)

    if prompt:
        st.session_state["messages"].append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Retrieving ChromaDB evidence and verifying claims..."):
                try:
                    verifier = FactVerifier(
                        chroma_dir=chroma_dir,
                        collection_name=DEFAULT_COLLECTION_NAME,
                        ollama_url=ollama_url,
                        embed_model=embed_model,
                        chat_model=chat_model,
                    )
                    result = verifier.verify(query=prompt, top_k=top_k)
                    _render_verification_turn(result)
                    st.session_state["messages"].append(
                        {"role": "assistant", "result": result.model_dump()}
                    )
                except (OllamaEmbedError, OllamaChatError) as exc:
                    st.error(str(exc))
                except Exception as exc:  # noqa: BLE001
                    st.error(f"Verification error: {exc}")


if __name__ == "__main__":
    main()
