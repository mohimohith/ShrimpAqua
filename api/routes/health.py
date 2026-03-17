"""
Health check endpoint for the Shrimp Larvae Counting API.

This module provides a health check endpoint to monitor the API status
and system health.
"""

import logging
from datetime import datetime
from typing import Dict, Any

from fastapi import APIRouter, HTTPException

from core.config import config
from core.logging import get_logger

logger = get_logger(__name__)
router = APIRouter()


@router.get("/", response_model=Dict[str, Any])
async def health_check() -> Dict[str, Any]:
    """
    Health check endpoint to verify API status.
    
    Returns:
        Health status information
    """
    try:
        health_info = {
            "status": "ok",
            "service": "shrimp-counter",
            "version": config.version,
            "environment": config.environment,
            "timestamp": datetime.utcnow().isoformat(),
            "uptime": "running",
            "api_version": "v1",
            "dependencies": {
                "fastapi": "available",
                "uvicorn": "available"
            }
        }
        
        logger.info("Health check requested - API is healthy")
        return health_info
        
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        raise HTTPException(
            status_code=503,
            detail={
                "status": "error",
                "service": "shrimp-counter",
                "error": str(e),
                "timestamp": datetime.utcnow().isoformat()
            }
        )


@router.get("/ready")
async def readiness_check() -> Dict[str, Any]:
    """
    Readiness check endpoint to verify if the API is ready to serve traffic.
    
    Returns:
        Readiness status
    """
    try:
        # Add any readiness checks here (database connections, model loading, etc.)
        readiness_info = {
            "status": "ready",
            "service": "shrimp-counter",
            "timestamp": datetime.utcnow().isoformat(),
            "checks": {
                "api_server": "ok",
                "configuration": "ok"
            }
        }
        
        logger.info("Readiness check requested - API is ready")
        return readiness_info
        
    except Exception as e:
        logger.error(f"Readiness check failed: {e}")
        raise HTTPException(
            status_code=503,
            detail={
                "status": "not ready",
                "service": "shrimp-counter",
                "error": str(e),
                "timestamp": datetime.utcnow().isoformat()
            }
        )


@router.get("/live")
async def liveness_check() -> Dict[str, Any]:
    """
    Liveness check endpoint to verify if the API is alive.
    
    Returns:
        Liveness status
    """
    try:
        liveness_info = {
            "status": "alive",
            "service": "shrimp-counter",
            "timestamp": datetime.utcnow().isoformat()
        }
        
        logger.info("Liveness check requested - API is alive")
        return liveness_info
        
    except Exception as e:
        logger.error(f"Liveness check failed: {e}")
        raise HTTPException(
            status_code=503,
            detail={
                "status": "not alive",
                "service": "shrimp-counter",
                "error": str(e),
                "timestamp": datetime.utcnow().isoformat()
            }
        )