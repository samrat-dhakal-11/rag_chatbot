"""Persistence helpers for chat messages and ingested document records in Neon."""

from storage.database import get_connection, init_db


def save_message(role: str, content: str) -> None:
    """Save a single chat message ('user' or 'assistant') to Neon."""
    if role not in ("user", "assistant"):
        raise ValueError(f"Invalid message role: {role}")

    init_db()
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "INSERT INTO chat_messages (role, content) VALUES (%s, %s)",
                (role, content),
            )


def load_messages() -> list[dict[str, str]]:
    """Load all chat messages in chronological order from Neon."""
    init_db()
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT role, content FROM chat_messages ORDER BY id ASC"
            )
            rows = cur.fetchall()
    return [{"role": role, "content": content} for role, content in rows]


def save_document_record(file_name: str, chunk_count: int) -> None:
    """Save metadata for an ingested PDF document to Neon."""
    init_db()
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "INSERT INTO documents (file_name, chunk_count) VALUES (%s, %s)",
                (file_name, chunk_count),
            )


def load_document_records() -> list[dict[str, object]]:
    """Load ingested document metadata records from Neon (newest first)."""
    init_db()
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT file_name, chunk_count, uploaded_at "
                "FROM documents ORDER BY id DESC"
            )
            rows = cur.fetchall()
    return [
        {
            "file_name": file_name,
            "chunk_count": chunk_count,
            "uploaded_at": uploaded_at,
        }
        for file_name, chunk_count, uploaded_at in rows
    ]
