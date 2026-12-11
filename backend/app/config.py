from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import List

from pydantic import BaseModel

BACKEND_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = BACKEND_DIR / "airgap_ai.db"

DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful AI assistant. "
    "Answer clearly and accurately. "
    "Use examples when helpful."
)


def _load_dotenv(env_path: Path) -> None:
    """Load key=value pairs from a .env file without overriding existing env vars."""
    if not env_path.is_file():
        return

    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue

        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            os.environ.setdefault(key, value)


class Settings(BaseModel):
    """Application settings resolved from environment variables and .env."""

    ollama_url: str
    default_model: str
    embedding_model: str
    database_url: str
    default_system_prompt: str
    cors_origins: List[str]
    max_history_messages: int
    rag_top_k: int
    rag_chunk_size: int
    rag_chunk_overlap: int
    max_tool_iterations: int


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings."""
    _load_dotenv(BACKEND_DIR / ".env")

    raw_origins = os.getenv(
        "CORS_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173",
    )
    cors_origins = [
        origin.strip()
        for origin in raw_origins.split(",")
        if origin.strip()
    ]

    return Settings(
        ollama_url=os.getenv("OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/"),
        default_model=os.getenv("DEFAULT_MODEL", "qwen3.5:4b-mlx"),
        embedding_model=os.getenv("EMBEDDING_MODEL", "nomic-embed-text"),
        database_url=os.getenv(
            "DATABASE_URL",
            f"sqlite+aiosqlite:///{DEFAULT_DB_PATH}",
        ),
        default_system_prompt=os.getenv(
            "DEFAULT_SYSTEM_PROMPT",
            DEFAULT_SYSTEM_PROMPT,
        ),
        cors_origins=cors_origins,
        max_history_messages=max(
            1,
            int(os.getenv("MAX_HISTORY_MESSAGES", "50")),
        ),
        rag_top_k=max(1, int(os.getenv("RAG_TOP_K", "4"))),
        rag_chunk_size=max(200, int(os.getenv("RAG_CHUNK_SIZE", "900"))),
        rag_chunk_overlap=max(0, int(os.getenv("RAG_CHUNK_OVERLAP", "150"))),
        max_tool_iterations=max(1, int(os.getenv("MAX_TOOL_ITERATIONS", "4"))),
    )
