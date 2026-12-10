"""API Key authentication dependency for securing REST API endpoints."""

import secrets

from fastapi import HTTPException, Security, status
from fastapi.security import APIKeyHeader

from app.config import get_settings
from app.logging_config import logger

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


async def verify_api_key(api_key: str | None = Security(api_key_header)) -> str:
    """Validate X-API-Key header using constant-time comparison."""
    settings = get_settings()
    expected = settings.API_KEY

    if not api_key:
        logger.warning("Unauthorized API access attempt: missing X-API-Key header")
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing X-API-Key header. Provide a valid API key to access this endpoint.",
        )

    if not secrets.compare_digest(api_key, expected):
        logger.warning("Forbidden API access attempt: invalid X-API-Key")
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Invalid X-API-Key.",
        )

    return api_key
