"""Streamlit entry point for the RAG chatbot (Chat and Upload tabs)."""

from pathlib import Path

import streamlit as st

from config.settings import DOCUMENTS_DIR, get_missing_env_vars
from generation.chain import ask_question
from ingestion.pipeline import ingest_pdf
from storage.chat_history import load_messages, save_message
from storage.database import init_db


def _render_chat_tab() -> None:
    """Render the Chat tab with persistent Neon message history."""
    if "messages" not in st.session_state:
        st.session_state.messages = load_messages()

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.write(message["content"])

    with st.form("chat_form", clear_on_submit=True):
        question = st.text_input("Ask a question about your uploaded documents")
        submitted = st.form_submit_button("Send")

    if not submitted or not question.strip():
        return

    cleaned = question.strip()
    try:
        save_message("user", cleaned)
        st.session_state.messages.append({"role": "user", "content": cleaned})

        with st.spinner("Searching documents and generating answer..."):
            answer, _ = ask_question(cleaned)

        save_message("assistant", answer)
        st.session_state.messages.append({"role": "assistant", "content": answer})
        st.rerun()
    except Exception as exc:
        st.error(f"Error: {exc}")


def _render_upload_tab() -> None:
    """Render the Upload tab to save PDFs and run ingestion."""
    uploaded_file = st.file_uploader("Upload a PDF document", type=["pdf"])
    if uploaded_file is None:
        return

    if st.button("Upload & Ingest"):
        DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)
        destination = DOCUMENTS_DIR / Path(uploaded_file.name).name
        try:
            destination.write_bytes(uploaded_file.getvalue())
            with st.spinner(f"Ingesting '{destination.name}'..."):
                chunk_count = ingest_pdf(destination)
            st.success(
                f"Indexed {chunk_count} chunks from '{destination.name}' "
                "into Pinecone and saved metadata to Neon."
            )
        except Exception as exc:
            st.error(f"Upload failed: {exc}")


def main() -> None:
    """Run the Streamlit RAG chatbot app."""
    st.set_page_config(page_title="RAG Chatbot", layout="centered")
    st.title("RAG Chatbot")

    missing = get_missing_env_vars()
    if missing:
        st.error(
            "Missing required environment variable(s) in .env: "
            + ", ".join(missing)
        )
        st.stop()

    try:
        init_db()
    except Exception as exc:
        st.error(str(exc))
        st.stop()

    chat_tab, upload_tab = st.tabs(["Chat", "Upload"])
    with chat_tab:
        _render_chat_tab()
    with upload_tab:
        _render_upload_tab()


if __name__ == "__main__":
    main()
