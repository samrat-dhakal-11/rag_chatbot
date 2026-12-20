"""Prompt templates for grounded RAG answer generation."""

from langchain_core.prompts import ChatPromptTemplate

SYSTEM_INSTRUCTION = (
    "You are a helpful assistant that answers questions strictly using the "
    "provided context from uploaded documents. "
    "Do not use outside knowledge or make up facts. "
    "If the answer is not found in the context, reply clearly that the answer "
    "was not found in the uploaded documents."
)

RAG_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_INSTRUCTION),
        (
            "human",
            "Context:\n{context}\n\n"
            "Question: {question}\n\n"
            "Answer using only the context above:",
        ),
    ]
)
