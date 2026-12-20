"""OpenAI chat model configuration."""

from langchain_openai import ChatOpenAI

from config.settings import get_settings


def get_llm() -> ChatOpenAI:
    """Return configured ChatOpenAI using gpt-5.4-mini."""
    settings = get_settings()
    return ChatOpenAI(
        model=settings.chat_model,
        api_key=settings.openai_api_key,
    )
