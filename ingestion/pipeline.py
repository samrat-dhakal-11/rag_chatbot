"""Ingestion pipeline: parse PDFs, chunk text, store vectors in Pinecone, log metadata in Neon."""

from pathlib import Path
import sys

from config.settings import CHUNK_OVERLAP, CHUNK_SIZE, DOCUMENTS_DIR
from ingestion.chunker import split_documents
from ingestion.parser import parse_pdf
from retrieval.vector_store import upsert_documents
from storage.chat_history import save_document_record


def ingest_pdf(
    file_path: Path | str,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> int:
    """Ingest a single PDF file and return the number of indexed chunks."""
    path = Path(file_path)
    documents = parse_pdf(path)
    chunks = split_documents(documents, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunk_count = upsert_documents(chunks)
    save_document_record(file_name=path.name, chunk_count=chunk_count)
    return chunk_count


def ingest_directory(directory: Path | str = DOCUMENTS_DIR) -> dict[str, int]:
    """Ingest all PDF files in the given directory and return {filename: chunk_count}."""
    docs_dir = Path(directory)
    if not docs_dir.exists():
        raise FileNotFoundError(f"Documents directory not found: {docs_dir}")

    pdf_files = sorted(docs_dir.glob("*.pdf"))
    if not pdf_files:
        print(f"No PDF files found in {docs_dir}")
        return {}

    results: dict[str, int] = {}
    for pdf_path in pdf_files:
        print(f"Ingesting {pdf_path.name}...")
        count = ingest_pdf(pdf_path)
        results[pdf_path.name] = count
        print(f"Indexed {count} chunks from {pdf_path.name}")

    return results


def main() -> None:
    """CLI entry point for `python -m ingestion.pipeline`."""
    try:
        results = ingest_directory()
    except Exception as exc:
        print(f"Ingestion failed: {exc}", file=sys.stderr)
        sys.exit(1)

    if results:
        total = sum(results.values())
        print(f"Done. Indexed {total} chunks across {len(results)} document(s).")


if __name__ == "__main__":
    main()
