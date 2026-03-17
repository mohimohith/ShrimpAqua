"""
API module for the shrimp counting system.

This module provides FastAPI endpoints for shrimp counting operations,
including video upload, processing status, and result retrieval.
"""

import logging
from typing import Dict, Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import JSONResponse

from core.logging import get_logger
from core.config import config

logger = get_logger(__name__)


def create_app() -> FastAPI:
    """Create and configure FastAPI application."""
    app = FastAPI(
        title="Shrimp Larvae Counting API",
        description="Backend API for AI-powered shrimp larvae counting system",
        version=config.version,
        docs_url="/api/v1/docs",
        redoc_url="/api/v1/redoc",
        openapi_url="/api/v1/openapi.json"
    )
    
    # Add middleware
    setup_middleware(app)
    
    # Register routes
    setup_routes(app)
    
    # Register error handlers
    register_error_handlers(app)
    
    logger.info("Shrimp counting API application created")
    
    return app


def setup_middleware(app: FastAPI) -> None:
    """Setup middleware for the application."""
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
    """Setup routes for the application."""
    # Import and include routers
    from api.routes.health import router as health_router
    from api.routes.counting import router as counting_router
    
    # Create API router with version prefix
    api_router = FastAPI(
        title="Shrimp Larvae Counting API",
        version="1.0",
        docs_url=None,
        redoc_url=None,
        openapi_url=None
    )
    
    # Include route modules
    api_router.include_router(health_router, prefix="/health", tags=["Health"])
    api_router.include_router(counting_router, prefix="/counting", tags=["Counting"])
    
    # Mount API router under version prefix
    app.mount("/api/v1", api_router)
    
    logger.info("Routes registered successfully")


def register_error_handlers(app: FastAPI) -> None:
    """Register error handlers for the application."""
    
    @app.exception_handler(HTTPException)
    async def http_exception_handler(request, exc: HTTPException):
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "error": "HTTP Error",
                "message": exc.detail,
                "status_code": exc.status_code
            }
        )
    
    @app.exception_handler(Exception)
    async def general_exception_handler(request, exc: Exception):
        logger.error(f"Unhandled exception: {exc}")
        return JSONResponse(
            status_code=500,
            content={
                "error": "Internal Server Error",
                "message": "An unexpected error occurred",
                "status_code": 500
            }
        )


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
