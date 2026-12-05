"""FastAPI application entrypoint with lifespan startup initialization and CORS."""

import logging
from contextlib import asynccontextmanager
from typing import AsyncGenerator
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.errors import register_exception_handlers
from app.routes import initialize_app_state, router
from churn.logging_setup import setup_logging

logger = logging.getLogger("churn.api")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Manages application startup and shutdown lifecycle.

    Loads the saved model pipeline once at startup, scores all customers,
    and caches results in memory. If no model exists, logs a clear warning
    and refuses to silently auto-train.
    """
    # Keep API logging to stdout only so request handling never writes to reports/.
    setup_logging(enable_file_logging=False)
    logger.info("Initializing Customer Churn Prediction API...")
    initialize_app_state()
    yield
    logger.info("Shutting down Customer Churn Prediction API.")


def create_app() -> FastAPI:
    """Application factory for FastAPI service."""
    app = FastAPI(
        title="Customer Churn Prediction API",
        description=(
            "Production-grade ML platform API for scoring customer churn risk, "
            "exploring customer cohorts, simulating cost-optimal decision thresholds, "
            "and generating actionable retention recommendations."
        ),
        version="1.0.0",
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=lifespan,
    )

    # CORS configuration for local React / Vite frontend development
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:3000",
            "http://127.0.0.1:3000",
            "*",  # Allow any local origin for developer flexibility
        ],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Register error handlers and API routers
    register_exception_handlers(app)
    app.include_router(router)

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)
