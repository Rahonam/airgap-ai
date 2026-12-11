from __future__ import annotations

from typing import AsyncGenerator

from sqlalchemy import event, text
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import DeclarativeBase

from .config import get_settings


class Base(DeclarativeBase):
    """Base SQLAlchemy ORM model."""


def create_engine_and_sessionmaker(
    database_url: str,
) -> tuple[AsyncEngine, async_sessionmaker[AsyncSession]]:
    """Create an async SQLAlchemy engine and session factory."""
    async_engine = create_async_engine(database_url, echo=False)

    if database_url.startswith("sqlite"):
        @event.listens_for(async_engine.sync_engine, "connect")
        def _set_sqlite_pragma(dbapi_connection, _connection_record) -> None:
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()

    session_factory = async_sessionmaker(
        bind=async_engine,
        class_=AsyncSession,
        expire_on_commit=False,
    )
    return async_engine, session_factory


settings = get_settings()
engine, AsyncSessionLocal = create_engine_and_sessionmaker(settings.database_url)


def get_session_factory() -> async_sessionmaker[AsyncSession]:
    """FastAPI dependency returning the async session factory."""
    return AsyncSessionLocal


async def get_db() -> AsyncGenerator[AsyncSession, None]:
    """FastAPI dependency that yields an async database session."""
    async with AsyncSessionLocal() as session:
        yield session


_MESSAGE_MIGRATION_COLUMNS = (
    ("thinking", "TEXT"),
    ("model", "VARCHAR(120)"),
    ("stats_json", "TEXT"),
    ("citations_json", "TEXT"),
    ("tool_calls_json", "TEXT"),
)


async def init_db(target_engine: AsyncEngine = engine) -> None:
    """Create database tables and apply idempotent SQLite column migrations."""
    async with target_engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)

        if target_engine.dialect.name == "sqlite":
            result = await connection.execute(text("PRAGMA table_info(messages)"))
            existing_columns = {row[1] for row in result.fetchall()}
            for column_name, column_type in _MESSAGE_MIGRATION_COLUMNS:
                if column_name not in existing_columns:
                    await connection.execute(
                        text(
                            f"ALTER TABLE messages ADD COLUMN {column_name} {column_type}"
                        )
                    )
