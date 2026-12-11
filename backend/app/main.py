from __future__ import annotations

import logging
from contextlib import asynccontextmanager

import httpx
from fastapi import Depends, FastAPI
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from .config import get_settings
from .database import get_db, init_db
from .routers import chat, conversations, documents, telemetry
from .schemas import HealthResponse
from .services.ollama import OllamaClient, get_ollama_client

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize database schema and shared HTTP/Ollama clients."""
    settings = get_settings()
    await init_db()

    async with httpx.AsyncClient() as http_client:
        app.state.ollama_client = OllamaClient(
            base_url=settings.ollama_url,
            http_client=http_client,
        )
        logger.info("AirGap AI API ready (Ollama: %s)", settings.ollama_url)
        yield


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    settings = get_settings()

    application = FastAPI(
        title="AirGap AI API",
        version="0.2.0",
        description="Self-hosted open-weight AI chat API powered by Ollama with zero external data egress.",
        lifespan=lifespan,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    application.include_router(conversations.router)
    application.include_router(chat.router)
    application.include_router(documents.router)
    application.include_router(telemetry.router)

    @application.get("/health", response_model=HealthResponse, tags=["system"])
    async def health(
        db: AsyncSession = Depends(get_db),
        ollama_client: OllamaClient = Depends(get_ollama_client),
    ) -> HealthResponse:
        """Check database and Ollama connectivity."""
        db_ok = True
        try:
            await db.execute(text("SELECT 1"))
        except Exception:
            db_ok = False

        ollama_ok = await ollama_client.check_health()

        return HealthResponse(
            status="ok" if (db_ok and ollama_ok) else "degraded",
            database="ok" if db_ok else "error",
            ollama="ok" if ollama_ok else "unavailable",
            default_model=settings.default_model,
        )

    return application


app = create_app()
