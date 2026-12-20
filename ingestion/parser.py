"""PDF parsing using LlamaParse."""

from pathlib import Path

from langchain_core.documents import Document
from llama_parse import LlamaParse

from config.settings import get_settings


def parse_pdf(file_path: Path | str) -> list[Document]:
    """Parse a PDF file into LangChain Documents containing markdown text."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF file not found: {path}")
    if path.suffix.lower() != ".pdf":
        raise ValueError(f"Expected a PDF file, got: {path.name}")

    settings = get_settings()
    parser = LlamaParse(
        api_key=settings.llama_parse_key,
        result_type="markdown", # type: ignore
        verbose=False,
    )#

    try:
        parsed_docs = parser.load_data(str(path))
    except Exception as exc:
        raise RuntimeError(f"Failed to parse '{path.name}' with LlamaParse: {exc}") from exc

    documents: list[Document] = []
    for page_index, item in enumerate(parsed_docs):
        text = getattr(item, "text", "").strip()
        if not text:
            continue
        documents.append(
            Document(
                page_content=text,
                metadata={
                    "source": path.name,
                    "file_path": str(path),
                    "page": page_index + 1,
                },
            )
        )

    if not documents:
        raise ValueError(f"No readable text could be extracted from '{path.name}'.")

    return documents
