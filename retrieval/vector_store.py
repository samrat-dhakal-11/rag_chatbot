"""Pinecone vector store connection, upsert, and similarity search."""

import re

from langchain_core.documents import Document
from langchain_pinecone import PineconeVectorStore
from pinecone import Pinecone, ServerlessSpec

from config.settings import TOP_K, get_settings
from retrieval.embeddings import get_embeddings


def _get_pinecone_client() -> Pinecone:
    """Create a Pinecone client using the configured API key."""
    settings = get_settings()
    return Pinecone(api_key=settings.pinecone_api_key)


def ensure_index_exists(pc: Pinecone, index_name: str, dimension: int) -> None:
    """Create the Pinecone serverless index if it does not already exist."""
    existing_names = {idx.name for idx in pc.list_indexes()}
    if index_name in existing_names:
        return

    pc.create_index(
        name=index_name,
        dimension=dimension,
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1"),
    )


def get_vector_store() -> PineconeVectorStore:
    """Return a LangChain PineconeVectorStore connected to the configured index."""
    settings = get_settings()
    try:
        pc = _get_pinecone_client()
        ensure_index_exists(pc, settings.pinecone_index_name, settings.embedding_dimensions)
        index = pc.Index(settings.pinecone_index_name)
    except Exception as exc:
        raise RuntimeError(
            f"Failed to connect to Pinecone index '{settings.pinecone_index_name}': {exc}"
        ) from exc

    return PineconeVectorStore(index=index, embedding=get_embeddings())


def _make_vector_id(doc: Document, fallback_index: int) -> str:
    """Build a deterministic ASCII vector ID for idempotent upserts."""
    raw_source = str(doc.metadata.get("source", "doc"))
    safe_source = re.sub(r"[^a-zA-Z0-9_-]+", "-", raw_source).strip("-") or "doc"
    chunk_index = doc.metadata.get("chunk_index", fallback_index)
    return f"{safe_source}-{chunk_index}"


def upsert_documents(documents: list[Document]) -> int:
    """Embed and upsert LangChain Documents into Pinecone."""
    if not documents:
        return 0

    vector_store = get_vector_store()
    ids = [_make_vector_id(doc, idx) for idx, doc in enumerate(documents)]
    try:
        vector_store.add_documents(documents=documents, ids=ids)
    except Exception as exc:
        raise RuntimeError(f"Failed to upsert documents into Pinecone: {exc}") from exc

    return len(documents)


def similarity_search(query: str, k: int = TOP_K) -> list[Document]:
    """Search Pinecone for the top-k chunks most similar to the query."""
    if not query.strip():
        return []

    vector_store = get_vector_store()
    try:
        return vector_store.similarity_search(query, k=k)
    except Exception as exc:
        raise RuntimeError(f"Pinecone similarity search failed: {exc}") from exc
