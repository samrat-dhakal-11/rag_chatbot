"""Basic unit tests for config, ingestion, retrieval, and RAG generation."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from langchain_core.documents import Document
from langchain_core.runnables import RunnableLambda
import pytest

from config import settings
from generation import chain
from ingestion import chunker, parser, pipeline
from retrieval import retriever, vector_store


def test_settings_defaults_and_missing_env_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """Settings enforce required env keys and expose expected model names."""
    assert settings.CHAT_MODEL == "gpt-5.4-mini"
    assert settings.EMBEDDING_MODEL == "text-embedding-3-small"

    for key in settings.REQUIRED_ENV_VARS:
        monkeypatch.delenv(key, raising=False)

    with patch.object(settings, "load_dotenv"):
        missing = settings.get_missing_env_vars()
        assert set(missing) == set(settings.REQUIRED_ENV_VARS)
        with pytest.raises(ValueError, match="Missing required environment variable"):
            settings.get_settings()


def test_parse_pdf_missing_file() -> None:
    """Parser raises FileNotFoundError for missing PDF paths."""
    with pytest.raises(FileNotFoundError):
        parser.parse_pdf("does_not_exist.pdf")


def test_parse_pdf_passes_llama_parse_key(tmp_path: Path) -> None:
    """Parser passes LLAMA_PARSE_KEY explicitly to LlamaParse and returns Documents."""
    pdf_path = tmp_path / "sample.pdf"
    pdf_path.write_bytes(b"%PDF-1.4 sample")

    fake_settings = settings.Settings(
        openai_api_key="test-openai",
        pinecone_api_key="test-pinecone",
        pinecone_index_name="rag-chatbot",
        neon_database_url="postgres://test",
        llama_parse_key="llx-explicit-key",
    )
    fake_parser = MagicMock()
    fake_parser.load_data.return_value = [
        SimpleNamespace(text="# Heading\n\nSome markdown content."),
        SimpleNamespace(text="   "),
    ]

    with (
        patch.object(parser, "get_settings", return_value=fake_settings),
        patch.object(parser, "LlamaParse", return_value=fake_parser) as mock_cls,
    ):
        docs = parser.parse_pdf(pdf_path)

    mock_cls.assert_called_once_with(
        api_key="llx-explicit-key",
        result_type="markdown",
        verbose=False,
    )
    assert len(docs) == 1
    assert docs[0].metadata["source"] == "sample.pdf"
    assert docs[0].metadata["page"] == 1
    assert "markdown content" in docs[0].page_content


def test_split_documents_preserves_metadata_and_validates_overlap() -> None:
    """Chunker splits text, adds chunk_index metadata, and rejects bad overlap."""
    docs = [
        Document(
            page_content="LangChain makes RAG pipelines modular. " * 20,
            metadata={"source": "notes.pdf", "page": 1},
        )
    ]

    chunks = chunker.split_documents(docs, chunk_size=200, chunk_overlap=40)
    assert len(chunks) > 1
    assert [c.metadata["chunk_index"] for c in chunks] == list(range(len(chunks)))
    assert all(c.metadata["source"] == "notes.pdf" for c in chunks)

    with pytest.raises(ValueError, match="chunk_overlap"):
        chunker.split_documents(docs, chunk_size=100, chunk_overlap=100)


def test_ingest_pdf_runs_full_pipeline(tmp_path: Path) -> None:
    """Pipeline parses, chunks, upserts to Pinecone, and saves Neon metadata."""
    pdf_path = tmp_path / "guide.pdf"
    pdf_path.write_bytes(b"%PDF-1.4")

    parsed_docs = [
        Document(
            page_content="Pinecone stores vector embeddings. " * 15,
            metadata={"source": "guide.pdf", "page": 1},
        )
    ]

    with (
        patch.object(pipeline, "parse_pdf", return_value=parsed_docs) as mock_parse,
        patch.object(pipeline, "upsert_documents", return_value=3) as mock_upsert,
        patch.object(pipeline, "save_document_record") as mock_save,
    ):
        count = pipeline.ingest_pdf(pdf_path, chunk_size=200, chunk_overlap=20)

    assert count == 3
    mock_parse.assert_called_once_with(pdf_path)
    assert mock_upsert.call_count == 1
    assert len(mock_upsert.call_args.args[0]) > 1
    mock_save.assert_called_once_with(file_name="guide.pdf", chunk_count=3)


def test_retrieve_documents_and_vector_ids() -> None:
    """Retriever forwards top-k search and vector store generates clean IDs."""
    sample_doc = Document(
        page_content="Neon stores chat history.",
        metadata={"source": "My Doc (1).pdf", "chunk_index": 2},
    )
    assert vector_store._make_vector_id(sample_doc, 0) == "My-Doc-1-pdf-2"

    with patch.object(retriever, "similarity_search", return_value=[sample_doc]) as mock_search:
        results = retriever.retrieve_documents("Where is history saved?", k=3)

    mock_search.assert_called_once_with("Where is history saved?", k=3)
    assert results == [sample_doc]


def test_ask_question_returns_grounded_answer_and_handles_empty() -> None:
    """RAG chain returns not-found when empty and invokes LLM when context exists."""
    with patch.object(chain, "retrieve_documents", return_value=[]):
        answer, docs = chain.ask_question("Anything?")
    assert answer == chain.NOT_FOUND_MESSAGE
    assert docs == []

    retrieved = [Document(page_content="Python 3.12 is used.", metadata={"source": "spec.pdf"})]
    fake_llm = RunnableLambda(lambda _: "Python 3.12 is used according to spec.pdf.")

    with (
        patch.object(chain, "retrieve_documents", return_value=retrieved),
        patch.object(chain, "get_llm", return_value=fake_llm),
    ):
        answer, docs = chain.ask_question("Which Python version is used?")

    assert "Python 3.12" in answer
    assert docs == retrieved
