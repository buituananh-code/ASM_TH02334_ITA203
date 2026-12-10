"""Application configuration and environment normalization."""

import os
from functools import lru_cache
from pathlib import Path
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables and .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    APP_NAME: str = "Smart Order AI System"
    APP_ENV: str = "development"
    LOG_LEVEL: str = "INFO"

    DATABASE_URL: str = ""
    OPENAI_API_KEY: str = ""
    OPENAI_BASE_URL: str = ""
    OPENAI_MODEL: str = "gpt-4o-mini"
    API_KEY: str = "fpt-ita203-secret-api-key"

    MODEL_PATH: str = str(BASE_DIR / "ml" / "order_priority_model.pkl")
    METRICS_PATH: str = str(BASE_DIR / "ml" / "model_metrics.json")

    @property
    def is_vercel(self) -> bool:
        return bool(os.getenv("VERCEL"))

    @property
    def effective_database_url(self) -> str:
        """Return an async-compatible SQLAlchemy URL with Supabase Supavisor support."""
        raw = (self.DATABASE_URL or "").strip()
        if not raw:
            db_path = Path("/tmp/local_orders.db") if self.is_vercel else (BASE_DIR / "local_orders.db")
            return f"sqlite+aiosqlite:///{db_path.as_posix()}"

        if raw.startswith("postgres://"):
            raw = "postgresql+asyncpg://" + raw[len("postgres://"):]
        elif raw.startswith("postgresql://"):
            raw = "postgresql+asyncpg://" + raw[len("postgresql://"):]
        elif raw.startswith("postgresql+psycopg2://"):
            raw = "postgresql+asyncpg://" + raw[len("postgresql+psycopg2://"):]

        parsed = urlparse(raw)
        if parsed.scheme.startswith("postgresql+asyncpg"):
            filtered_params = [
                (k, v)
                for k, v in parse_qsl(parsed.query)
                if k.lower() not in {"pgbouncer", "sslmode", "supa"}
            ]
            cleaned = parsed._replace(query=urlencode(filtered_params))
            return urlunparse(cleaned)
        return raw

    @property
    def is_postgres(self) -> bool:
        return self.effective_database_url.startswith("postgresql+")

    @property
    def is_supabase_pooler(self) -> bool:
        url = self.effective_database_url
        return "supabase" in url or ":6543" in url


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
