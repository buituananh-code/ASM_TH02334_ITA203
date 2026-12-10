"""FastAPI application factory, lifespan DB initialization, and router registration."""

from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.config import get_settings
from app.database import init_db
from app.logging_config import logger
from app.routers import api_orders, web
from app.services.ml_service import get_ml_service


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Initialize DB tables and warm up the ML model on startup."""
    await init_db()
    try:
        get_ml_service()._ensure_loaded()
    except FileNotFoundError as exc:
        logger.warning("ML model warm-up skipped: %s", exc)
    yield


def create_app() -> FastAPI:
    settings = get_settings()
    application = FastAPI(
        title=settings.APP_NAME,
        description=(
            "Hệ thống hỗ trợ phân loại và đánh giá đơn hàng tự động bằng FastAPI, "
            "SQLAlchemy Async (Supabase Supavisor), Scikit-learn (.pkl) và OpenAI BackgroundTasks."
        ),
        version="1.0.0",
        lifespan=lifespan,
    )
    application.include_router(api_orders.router)
    application.include_router(web.router)
    return application


app = create_app()
