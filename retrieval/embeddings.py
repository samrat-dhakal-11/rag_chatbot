"""OpenAI embedding model configuration."""

from langchain_openai import OpenAIEmbeddings

from config.settings import get_settings


def get_embeddings() -> OpenAIEmbeddings:
    """Return configured OpenAIEmbeddings using text-embedding-3-small."""
    settings = get_settings()
    return OpenAIEmbeddings(
        model=settings.embedding_model,
        api_key=settings.openai_api_key,
    )
