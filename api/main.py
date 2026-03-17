"""
FastAPI main application for Shrimp Larvae Counting System.

This module initializes the FastAPI application with proper configuration,
middleware, and route registration.
"""

import logging
from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import FastAPI, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware

from api.routes import health, counting
from core.logging import setup_logging
from core.config import config
from monitoring import (
    metrics,
    get_prometheus_metrics_handler,
    update_system_resource_metrics,
    update_gpu_resource_metrics
)

# Setup logging
setup_logging()
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """
    Application lifespan events.
    
    Handles startup and shutdown events.
    """
    # Startup
    logger.info("Starting Shrimp Larvae Counting API...")
    logger.info(f"Environment: {config.environment}")
    logger.info(f"API Version: {config.version}")
    
    yield
    
    # Shutdown
    logger.info("Shutting down Shrimp Larvae Counting API...")


def create_app() -> FastAPI:
    """
    Create and configure the FastAPI application.
    
    Returns:
        Configured FastAPI application instance
    """
    app = FastAPI(
        title="Shrimp Larvae Counting API",
        description="Backend API for AI-powered shrimp larvae counting system",
        version=config.version,
        docs_url="/api/v1/docs",
        redoc_url="/api/v1/redoc",
        openapi_url="/api/v1/openapi.json",
        lifespan=lifespan
    )
    
    # Add middleware
    setup_middleware(app)
    
    # Register routes
    setup_routes(app)
    
    return app


def setup_middleware(app: FastAPI) -> None:
    """
    Configure application middleware.
    
    Args:
        app: FastAPI application instance
    """
    # CORS middleware
    app.add_middleware(
        CORSMiddleware,
        allow_origins=config.api.cors_origins,
        allow_credentials=True,
        allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
        allow_headers=["*"],
    )
    
    # Trusted host middleware
    app.add_middleware(
        TrustedHostMiddleware,
        allowed_hosts=["localhost", "127.0.0.1", "*"]
    )
    
    logger.info("Middleware configured successfully")


def setup_routes(app: FastAPI) -> None:
    """
    Register API routes with versioning.
    
    Args:
        app: FastAPI application instance
    """
    # Create API router with version prefix
    api_router = FastAPI(
        title="Shrimp Larvae Counting API",
        version="1.0",
        docs_url=None,
        redoc_url=None,
        openapi_url=None
    )
    
    # Include route modules
    api_router.include_router(health.router, prefix="/health", tags=["Health"])
    api_router.include_router(counting.router, prefix="/counting", tags=["Counting"])
    
    # Mount API router under version prefix
    app.mount("/api/v1", api_router)
    
    # Add metrics endpoint at root level
    @app.get("/metrics", include_in_schema=False)
    async def metrics_endpoint() -> Response:
        """Prometheus metrics endpoint."""
        return get_prometheus_metrics_handler()()
    
    logger.info("Routes registered successfully")


# Create the application instance
app = create_app()


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "api.main:app",
        host=config.api.host,
        port=config.api.port,
        reload=config.api.debug,
        log_level=config.api.log_level
    )