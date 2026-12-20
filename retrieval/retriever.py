"""Retriever helpers returning top-k relevant document chunks."""

from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStoreRetriever

from config.settings import TOP_K
from retrieval.vector_store import get_vector_store, similarity_search


def get_retriever(k: int = TOP_K) -> VectorStoreRetriever:
    """Return a LangChain retriever configured for top-k similarity search."""
    return get_vector_store().as_retriever(
        search_type="similarity",
        search_kwargs={"k": k},
    )


def retrieve_documents(query: str, k: int = TOP_K) -> list[Document]:
    """Return the top-k most relevant document chunks for a question."""
    return similarity_search(query, k=k)
