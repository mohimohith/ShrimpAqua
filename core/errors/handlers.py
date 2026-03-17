"""
Centralized error handling for the shrimp counting system.

This module provides global exception handlers for FastAPI with structured
error responses and comprehensive logging.
"""

import logging
import traceback
from typing import Dict, Any, Optional, Union
from datetime import datetime

from fastapi import Request, HTTPException, status
from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError
from sqlalchemy.exc import SQLAlchemyError, IntegrityError, OperationalError
from pydantic import ValidationError
import redis.exceptions

from core.logging.logger import get_logger

logger = get_logger(__name__)


class ShrimpCountingError(Exception):
    """Base exception for shrimp counting system."""
    
    def __init__(self, message: str, error_code: str = "internal_error", 
                 status_code: int = status.HTTP_500_INTERNAL_SERVER_ERROR,
                 details: Optional[Dict[str, Any]] = None):
        self.message = message
        self.error_code = error_code
        self.status_code = status_code
        self.details = details or {}
        super().__init__(self.message)


class ValidationError(ShrimpCountingError):
    """Validation error for input data."""
    
    def __init__(self, message: str, details: Optional[Dict[str, Any]] = None):
        super().__init__(
            message=message,
            error_code="validation_error",
            status_code=status.HTTP_400_BAD_REQUEST,
            details=details
        )


class NotFoundError(ShrimpCountingError):
    """Resource not found error."""
    
    def __init__(self, message: str, resource_type: str = "resource", resource_id: Optional[str] = None):
        details = {"resource_type": resource_type}
        if resource_id:
            details["resource_id"] = resource_id
        
        super().__init__(
            message=message,
            error_code="not_found",
            status_code=status.HTTP_404_NOT_FOUND,
            details=details
        )


class ConflictError(ShrimpCountingError):
    """Resource conflict error."""
    
    def __init__(self, message: str, details: Optional[Dict[str, Any]] = None):
        super().__init__(
            message=message,
            error_code="conflict",
            status_code=status.HTTP_409_CONFLICT,
            details=details
        )


class ServiceUnavailableError(ShrimpCountingError):
    """Service unavailable error."""
    
    def __init__(self, message: str, service_name: str = "service", details: Optional[Dict[str, Any]] = None):
        error_details = {"service_name": service_name, **(details or {})}
        
        super().__init__(
            message=message,
            error_code="service_unavailable",
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            details=error_details
        )


class DatabaseError(ShrimpCountingError):
    """Database operation error."""
    
    def __init__(self, message: str, operation: str = "database_operation", details: Optional[Dict[str, Any]] = None):
        error_details = {"operation": operation, **(details or {})}
        
        super().__init__(
            message=message,
            error_code="database_error",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            details=error_details
        )


class ModelInferenceError(ShrimpCountingError):
    """Model inference error."""
    
    def __init__(self, message: str, model_name: Optional[str] = None, details: Optional[Dict[str, Any]] = None):
        error_details = {}
        if model_name:
            error_details["model_name"] = model_name
        error_details.update(details or {})
        
        super().__init__(
            message=message,
            error_code="model_inference_error",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            details=error_details
        )


class VideoProcessingError(ShrimpCountingError):
    """Video processing error."""
    
    def __init__(self, message: str, video_path: Optional[str] = None, details: Optional[Dict[str, Any]] = None):
        error_details = {}
        if video_path:
            error_details["video_path"] = video_path
        error_details.update(details or {})
        
        super().__init__(
            message=message,
            error_code="video_processing_error",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            details=error_details
        )


class StorageError(ShrimpCountingError):
    """File storage error."""
    
    def __init__(self, message: str, file_path: Optional[str] = None, details: Optional[Dict[str, Any]] = None):
        error_details = {}
        if file_path:
            error_details["file_path"] = file_path
        error_details.update(details or {})
        
        super().__init__(
            message=message,
            error_code="storage_error",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            details=error_details
        )


def create_error_response(
    error_code: str,
    message: str,
    status_code: int,
    details: Optional[Dict[str, Any]] = None,
    request: Optional[Request] = None
) -> JSONResponse:
    """
    Create standardized error response.
    
    Args:
        error_code: Error code identifier
        message: Human-readable error message
        status_code: HTTP status code
        details: Additional error details
        request: FastAPI request object (optional)
    
    Returns:
        JSONResponse with standardized error format
    """
    error_response = {
        "error": error_code,
        "message": message,
        "timestamp": datetime.utcnow().isoformat(),
        "status_code": status_code
    }
    
    # Add request details if available
    if request:
        error_response["request"] = {
            "method": request.method,
            "url": str(request.url),
            "client_ip": request.client.host if request.client else None
        }
    
    # Add details if provided
    if details:
        error_response["details"] = details
    
    return JSONResponse(
        status_code=status_code,
        content=error_response
    )


async def handle_shrimp_counting_error(request: Request, exc: ShrimpCountingError) -> JSONResponse:
    """
    Handle custom shrimp counting errors.
    
    Args:
        request: FastAPI request object
        exc: ShrimpCountingError instance
    
    Returns:
        JSONResponse with error details
    """
    # Log the error
    logger.error(
        f"Shrimp counting error: {exc.error_code} - {exc.message}",
        extra_data={
            "error_code": exc.error_code,
            "status_code": exc.status_code,
            "details": exc.details,
            "request_method": request.method,
            "request_url": str(request.url)
        }
    )
    
    return create_error_response(
        error_code=exc.error_code,
        message=exc.message,
        status_code=exc.status_code,
        details=exc.details,
        request=request
    )


async def handle_validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
    """
    Handle Pydantic validation errors.
    
    Args:
        request: FastAPI request object
        exc: RequestValidationError instance
    
    Returns:
        JSONResponse with validation error details
    """
    # Extract validation errors
    validation_errors = []
    for error in exc.errors():
        validation_errors.append({
            "field": ".".join(str(loc) for loc in error["loc"]),
            "message": error["msg"],
            "type": error["type"]
        })
    
    error_details = {
        "validation_errors": validation_errors,
        "input_data": exc.body if hasattr(exc, 'body') else None
    }
    
    # Log the validation error
    logger.error(
        f"Validation error: {len(validation_errors)} validation errors",
        extra_data={
            "validation_errors": validation_errors,
            "request_method": request.method,
            "request_url": str(request.url)
        }
    )
    
    return create_error_response(
        error_code="validation_error",
        message="Input validation failed",
        status_code=status.HTTP_400_BAD_REQUEST,
        details=error_details,
        request=request
    )


async def handle_http_exception(request: Request, exc: HTTPException) -> JSONResponse:
    """
    Handle FastAPI HTTP exceptions.
    
    Args:
        request: FastAPI request object
        exc: HTTPException instance
    
    Returns:
        JSONResponse with error details
    """
    # Log the HTTP error
    logger.error(
        f"HTTP error: {exc.status_code} - {exc.detail}",
        extra_data={
            "status_code": exc.status_code,
            "detail": exc.detail,
            "request_method": request.method,
            "request_url": str(request.url)
        }
    )
    
    return create_error_response(
        error_code="http_error",
        message=exc.detail,
        status_code=exc.status_code,
        request=request
    )


async def handle_sqlalchemy_error(request: Request, exc: SQLAlchemyError) -> JSONResponse:
    """
    Handle SQLAlchemy database errors.
    
    Args:
        request: FastAPI request object
        exc: SQLAlchemyError instance
    
    Returns:
        JSONResponse with database error details
    """
    error_code = "database_error"
    message = "Database operation failed"
    details = {"original_error": str(exc)}
    
    # Handle specific SQLAlchemy error types
    if isinstance(exc, IntegrityError):
        error_code = "integrity_error"
        message = "Database integrity constraint violation"
        details["constraint_type"] = "integrity"
    elif isinstance(exc, OperationalError):
        error_code = "operational_error"
        message = "Database operational error"
        details["constraint_type"] = "operational"
    
    # Log the database error
    logger.error(
        f"Database error: {error_code} - {message}",
        extra_data={
            "error_code": error_code,
            "original_error": str(exc),
            "request_method": request.method,
            "request_url": str(request.url)
        }
    )
    
    return create_error_response(
        error_code=error_code,
        message=message,
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        details=details,
        request=request
    )


async def handle_redis_error(request: Request, exc: redis.exceptions.RedisError) -> JSONResponse:
    """
    Handle Redis connection errors.
    
    Args:
        request: FastAPI request object
        exc: RedisError instance
    
    Returns:
        JSONResponse with Redis error details
    """
    error_code = "redis_error"
    message = "Redis service unavailable"
    details = {
        "original_error": str(exc),
        "service": "redis"
    }
    
    # Log the Redis error
    logger.error(
        f"Redis error: {message}",
        extra_data={
            "error_code": error_code,
            "original_error": str(exc),
            "request_method": request.method,
            "request_url": str(request.url)
        }
    )
    
    return create_error_response(
        error_code=error_code,
        message=message,
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        details=details,
        request=request
    )


async def handle_pydantic_error(request: Request, exc: ValidationError) -> JSONResponse:
    """
    Handle Pydantic model validation errors.
    
    Args:
        request: FastAPI request object
        exc: ValidationError instance
    
    Returns:
        JSONResponse with validation error details
    """
    # Log the Pydantic error
    logger.error(
        f"Pydantic validation error: {exc}",
        extra_data={
            "original_error": str(exc),
            "request_method": request.method,
            "request_url": str(request.url)
        }
    )
    
    return create_error_response(
        error_code="pydantic_validation_error",
        message="Model validation failed",
        status_code=status.HTTP_400_BAD_REQUEST,
        details={"original_error": str(exc)},
        request=request
    )


async def handle_generic_exception(request: Request, exc: Exception) -> JSONResponse:
    """
    Handle unexpected exceptions.
    
    Args:
        request: FastAPI request object
        exc: Exception instance
    
    Returns:
        JSONResponse with generic error details
    """
    # Log the unexpected error with full traceback
    error_traceback = traceback.format_exc()
    
    logger.critical(
        f"Unexpected error: {type(exc).__name__} - {str(exc)}",
        extra_data={
            "error_type": type(exc).__name__,
            "error_message": str(exc),
            "traceback": error_traceback,
            "request_method": request.method,
            "request_url": str(request.url)
        }
    )
    
    return create_error_response(
        error_code="internal_server_error",
        message="Unexpected error occurred",
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        details={
            "error_type": type(exc).__name__,
            "error_message": str(exc)
        },
        request=request
    )


def setup_error_handlers(app):
    """
    Setup global error handlers for FastAPI application.
    
    Args:
        app: FastAPI application instance
    """
    # Custom shrimp counting errors
    app.add_exception_handler(ShrimpCountingError, handle_shrimp_counting_error)
    
    # FastAPI validation errors
    app.add_exception_handler(RequestValidationError, handle_validation_error)
    
    # HTTP exceptions
    app.add_exception_handler(HTTPException, handle_http_exception)
    
    # SQLAlchemy errors
    app.add_exception_handler(SQLAlchemyError, handle_sqlalchemy_error)
    
    # Redis errors
    app.add_exception_handler(redis.exceptions.RedisError, handle_redis_error)
    
    # Pydantic errors
    app.add_exception_handler(ValidationError, handle_pydantic_error)
    
    # Generic exceptions (must be last)
    app.add_exception_handler(Exception, handle_generic_exception)
    
    logger.info("Global error handlers configured")


def log_api_error(
    error_type: str,
    error_message: str,
    request: Optional[Request] = None,
    context: Optional[str] = None,
    stack_trace: Optional[str] = None
):
    """
    Log API errors with structured format.
    
    Args:
        error_type: Type of error
        error_message: Error message
        request: FastAPI request object (optional)
        context: Context where error occurred
        stack_trace: Stack trace string
    """
    error_data = {
        "error_type": error_type,
        "error_message": error_message,
        "context": context,
        "stack_trace": stack_trace
    }
    
    if request:
        error_data.update({
            "request_method": request.method,
            "request_url": str(request.url),
            "client_ip": request.client.host if request.client else None
        })
    
    logger.error(
        f"API Error: {error_type} - {error_message}",
        extra_data=error_data
    )


def log_database_error(
    operation: str,
    error_message: str,
    table_name: Optional[str] = None,
    request: Optional[Request] = None
):
    """
    Log database operation errors.
    
    Args:
        operation: Database operation name
        error_message: Error message
        table_name: Table name (optional)
        request: FastAPI request object (optional)
    """
    error_data = {
        "operation": operation,
        "table_name": table_name
    }
    
    if request:
        error_data.update({
            "request_method": request.method,
            "request_url": str(request.url)
        })
    
    logger.error(
        f"Database Error: {operation} - {error_message}",
        extra_data=error_data
    )


def log_model_error(
    model_name: str,
    error_message: str,
    input_shape: Optional[tuple] = None,
    request: Optional[Request] = None
):
    """
    Log model inference errors.
    
    Args:
        model_name: Name of the model
        error_message: Error message
        input_shape: Input tensor shape (optional)
        request: FastAPI request object (optional)
    """
    error_data = {
        "model_name": model_name,
        "input_shape": input_shape
    }
    
    if request:
        error_data.update({
            "request_method": request.method,
            "request_url": str(request.url)
        })
    
    logger.error(
        f"Model Error: {model_name} - {error_message}",
        extra_data=error_data
    )


def log_video_error(
    video_path: str,
    error_message: str,
    operation: Optional[str] = None,
    request: Optional[Request] = None
):
    """
    Log video processing errors.
    
    Args:
        video_path: Path to the video file
        error_message: Error message
        operation: Video operation name (optional)
        request: FastAPI request object (optional)
    """
    error_data = {
        "video_path": video_path,
        "operation": operation
    }
    
    if request:
        error_data.update({
            "request_method": request.method,
            "request_url": str(request.url)
        })
    
    logger.error(
        f"Video Error: {operation or 'processing'} - {error_message}",
        extra_data=error_data
    )


def log_storage_error(
    file_path: str,
    error_message: str,
    operation: Optional[str] = None,
    request: Optional[Request] = None
):
    """
    Log file storage errors.
    
    Args:
        file_path: Path to the file
        error_message: Error message
        operation: Storage operation name (optional)
        request: FastAPI request object (optional)
    """
    error_data = {
        "file_path": file_path,
        "operation": operation
    }
    
    if request:
        error_data.update({
            "request_method": request.method,
            "request_url": str(request.url)
        })
    
    logger.error(
        f"Storage Error: {operation or 'file_operation'} - {error_message}",
        extra_data=error_data
    )