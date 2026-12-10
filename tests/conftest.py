"""Pytest fixtures configuring an isolated async SQLite database for tests."""

import os
from pathlib import Path

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient

# Ensure test environment is configured before importing app modules
TEST_DB_PATH = Path(__file__).resolve().parent / "test_orders.db"
os.environ["DATABASE_URL"] = f"sqlite+aiosqlite:///{TEST_DB_PATH.as_posix()}"
os.environ["API_KEY"] = "test-secret-key"
os.environ["OPENAI_API_KEY"] = ""
os.environ["APP_ENV"] = "test"

from app.config import get_settings  # noqa: E402
from app.database import Base, engine, init_db  # noqa: E402
from app.main import app  # noqa: E402


@pytest_asyncio.fixture(scope="session", autouse=True)
async def setup_test_database():
    get_settings.cache_clear()
    if TEST_DB_PATH.exists():
        TEST_DB_PATH.unlink()
    await init_db()
    yield
    await engine.dispose()
    if TEST_DB_PATH.exists():
        TEST_DB_PATH.unlink()


@pytest_asyncio.fixture(autouse=True)
async def clean_tables():
    """Reset rows between tests so every test runs cleanly."""
    async with engine.begin() as conn:
        for table in reversed(Base.metadata.sorted_tables):
            await conn.execute(table.delete())
    yield


@pytest_asyncio.fixture
async def client() -> AsyncClient:
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://testserver") as ac:
        yield ac


@pytest.fixture
def api_headers() -> dict[str, str]:
    return {"X-API-Key": "test-secret-key"}
