"""LangChain RAG chain combining retrieval, prompting, and answer generation."""

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import Runnable, RunnablePassthrough

from config.settings import TOP_K
from generation.llm import get_llm
from generation.prompts import RAG_PROMPT
from retrieval.retriever import get_retriever, retrieve_documents

NOT_FOUND_MESSAGE = "I could not find that information in the uploaded documents."


def format_docs(docs: list[Document]) -> str:
    """Format retrieved LangChain Documents into a single context string."""
    parts = []
    for doc in docs:
        source = doc.metadata.get("source", "unknown")
        parts.append(f"[Source: {source}]\n{doc.page_content}")
    return "\n\n---\n\n".join(parts)


def build_rag_chain(k: int = TOP_K) -> Runnable:
    """Build an LCEL LangChain RAG chain: retrieve -> prompt -> llm -> text."""
    retriever = get_retriever(k=k)
    llm = get_llm()
    return (
        {
            "context": retriever | format_docs,
            "question": RunnablePassthrough(),
        }
        | RAG_PROMPT
        | llm
        | StrOutputParser()
    )


def ask_question(question: str, k: int = TOP_K) -> tuple[str, list[Document]]:
    """Answer a question using retrieved Pinecone chunks and return (answer, sources)."""
    cleaned = question.strip()
    if not cleaned:
        raise ValueError("Please enter a non-empty question.")

    docs = retrieve_documents(cleaned, k=k)
    if not docs:
        return NOT_FOUND_MESSAGE, []

    chain = RAG_PROMPT | get_llm() | StrOutputParser()
    try:
        answer = chain.invoke({"context": format_docs(docs), "question": cleaned})
    except Exception as exc:
        raise RuntimeError(f"Failed to generate answer with OpenAI: {exc}") from exc

    return answer.strip() or NOT_FOUND_MESSAGE, docs
