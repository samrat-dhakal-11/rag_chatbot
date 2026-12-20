"""Configuration loader and validation for the RAG chatbot."""

from dataclasses import dataclass
import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
DOCUMENTS_DIR = BASE_DIR / "data" / "documents"

# Model and RAG defaults
CHAT_MODEL = "gpt-5.4-mini"
EMBEDDING_MODEL = "text-embedding-3-small"
EMBEDDING_DIMENSIONS = 1536
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
TOP_K = 4

REQUIRED_ENV_VARS = (
    "OPENAI_API_KEY",
    "PINECONE_API_KEY",
    "PINECONE_INDEX_NAME",
    "NEON_DATABASE_URL",
    "LLAMA_PARSE_KEY",
)

load_dotenv(BASE_DIR / ".env")


@dataclass(frozen=True)
class Settings:
    """Validated runtime settings loaded from environment variables."""

    openai_api_key: str
    pinecone_api_key: str
    pinecone_index_name: str
    neon_database_url: str
    llama_parse_key: str
    chat_model: str = CHAT_MODEL
    embedding_model: str = EMBEDDING_MODEL
    embedding_dimensions: int = EMBEDDING_DIMENSIONS
    chunk_size: int = CHUNK_SIZE
    chunk_overlap: int = CHUNK_OVERLAP
    top_k: int = TOP_K


def get_missing_env_vars() -> list[str]:
    """Return required environment variable names that are missing or empty."""
    return [name for name in REQUIRED_ENV_VARS if not os.getenv(name, "").strip()]


def get_settings() -> Settings:
    """Load and validate required environment variables."""
    load_dotenv(BASE_DIR / ".env", override=False)
    missing = get_missing_env_vars()
    if missing:
        raise ValueError(
            "Missing required environment variable(s) in .env: "
            + ", ".join(missing)
        )

    return Settings(
        openai_api_key=os.environ["OPENAI_API_KEY"].strip(),
        pinecone_api_key=os.environ["PINECONE_API_KEY"].strip(),
        pinecone_index_name=os.environ["PINECONE_INDEX_NAME"].strip(),
        neon_database_url=os.environ["NEON_DATABASE_URL"].strip(),
        llama_parse_key=os.environ["LLAMA_PARSE_KEY"].strip(),
    )
