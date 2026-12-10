"""Async SQLAlchemy engine and session management with Supabase Supavisor support."""

from collections.abc import AsyncGenerator
from typing import Any

from sqlalchemy import text
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import DeclarativeBase
from sqlalchemy.pool import NullPool

from app.config import get_settings
from app.logging_config import logger


class Base(DeclarativeBase):
    """Declarative base for ORM models."""


def _build_engine() -> AsyncEngine:
    settings = get_settings()
    db_url = settings.effective_database_url
    connect_args: dict[str, Any] = {}
    engine_kwargs: dict[str, Any] = {
        "echo": False,
        "future": True,
    }

    if settings.is_postgres:
        # Supavisor (port 6543, Transaction Mode) does not support asyncpg prepared statement caching.
        connect_args["statement_cache_size"] = 0
        connect_args["prepared_statement_cache_size"] = 0
        if "localhost" not in db_url and "127.0.0.1" not in db_url:
            connect_args["ssl"] = "require"

        # Use NullPool on Vercel serverless or Supavisor port 6543 to avoid stale pooled sockets.
        if settings.is_vercel or settings.is_supabase_pooler:
            engine_kwargs["poolclass"] = NullPool
        else:
            engine_kwargs["pool_pre_ping"] = True
            engine_kwargs["pool_size"] = 5
            engine_kwargs["max_overflow"] = 10
    else:
        connect_args["check_same_thread"] = False

    engine_kwargs["connect_args"] = connect_args
    logger.info("Initializing AsyncEngine (postgres=%s, serverless=%s)", settings.is_postgres, settings.is_vercel)
    return create_async_engine(db_url, **engine_kwargs)


engine: AsyncEngine = _build_engine()
AsyncSessionLocal = async_sessionmaker(
    bind=engine,
    class_=AsyncSession,
    expire_on_commit=False,
    autoflush=False,
)


async def get_db() -> AsyncGenerator[AsyncSession, None]:
    """FastAPI dependency yielding an AsyncSession."""
    async with AsyncSessionLocal() as session:
        try:
            yield session
        finally:
            await session.close()


async def init_db() -> None:
    """Create database tables if they do not yet exist."""
    from app import models  # noqa: F401 - ensures models are registered on Base.metadata

    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    logger.info("Database schema verified/initialized.")


async def check_db_health() -> tuple[bool, str]:
    """Verify live database connectivity."""
    try:
        async with engine.connect() as conn:
            await conn.execute(text("SELECT 1"))
        return True, "connected"
    except Exception as exc:
        logger.error("Database health check failed: %s", exc)
        return False, str(exc)
