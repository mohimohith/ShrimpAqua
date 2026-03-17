"""
Structured logging module for the shrimp counting system.

This module provides centralized logging configuration with rotating log files,
structured log format, and global exception handling for FastAPI.
"""

import logging
import logging.handlers
import sys
import os
import traceback
import json
from datetime import datetime
from pathlib import Path
from typing import Optional, Dict, Any, Union
from functools import wraps
from contextlib import contextmanager

from core.config import config


class ShrimpCountingFormatter(logging.Formatter):
    """
    Custom formatter for shrimp counting system logs.
    
    Format: timestamp | service_name | log_level | module | message
    Example: 2026-03-17 14:22:01 | shrimp-counter | INFO | counting_pipeline | Processed 10 frames
    """
    
    def __init__(self, service_name: str = "shrimp-counter"):
        self.service_name = service_name
        super().__init__()
    
    def format(self, record: logging.LogRecord) -> str:
        """Format log record with structured format."""
        # Get timestamp
        timestamp = datetime.fromtimestamp(record.created).strftime('%Y-%m-%d %H:%M:%S')
        
        # Get module name (remove file extension and path)
        module_name = record.name
        if module_name.startswith('shrimp_counting.'):
            module_name = module_name.replace('shrimp_counting.', '')
        
        # Format message
        formatted_message = super().format(record)
        
        # Create structured log entry
        log_entry = f"{timestamp} | {self.service_name} | {record.levelname} | {module_name} | {formatted_message}"
        
        # Add exception info if present
        if record.exc_info:
            exc_info = self.formatException(record.exc_info)
            log_entry += f"\n{exc_info}"
        
        return log_entry


class JSONFormatter(logging.Formatter):
    """JSON formatter for structured logging."""
    
    def format(self, record: logging.LogRecord) -> str:
        """Format log record as JSON."""
        log_data = {
            'timestamp': datetime.fromtimestamp(record.created).isoformat(),
            'service': 'shrimp-counter',
            'level': record.levelname,
            'module': record.name,
            'message': record.getMessage(),
            'process_id': record.process,
            'thread_id': record.thread
        }
        
        # Add extra fields if present
        if hasattr(record, 'extra_data'):
            log_data['extra_data'] = record.extra_data
        
        # Add exception info if present
        if record.exc_info:
            log_data['exception'] = self.formatException(record.exc_info)
        
        return json.dumps(log_data)


class ShrimpCountingLogger:
    """
    Centralized logger for the shrimp counting system.
    
    Provides structured logging with rotating files and multiple output formats.
    """
    
    def __init__(self):
        self.service_name = config.app_name
        self.log_level = getattr(logging, config.log_level.upper(), logging.INFO)
        self.log_dir = Path(config.storage.temp_dir) / "logs"
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize logger
        self.logger = logging.getLogger('shrimp_counting')
        self.logger.setLevel(self.log_level)
        
        # Remove existing handlers to avoid duplicates
        self.logger.handlers.clear()
        
        # Setup handlers
        self._setup_handlers()
        
        # Performance tracking
        self._performance_metrics = {}
    
    def _setup_handlers(self):
        """Setup log handlers for console and file output."""
        
        # Console handler
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(self.log_level)
        console_formatter = ShrimpCountingFormatter(self.service_name)
        console_handler.setFormatter(console_formatter)
        self.logger.addHandler(console_handler)
        
        # File handler with rotation
        log_file = self.log_dir / "shrimp_counting.log"
        file_handler = logging.handlers.RotatingFileHandler(
            log_file,
            maxBytes=10 * 1024 * 1024,  # 10MB
            backupCount=5,
            encoding='utf-8'
        )
        file_handler.setLevel(self.log_level)
        file_formatter = ShrimpCountingFormatter(self.service_name)
        file_handler.setFormatter(file_formatter)
        self.logger.addHandler(file_handler)
        
        # JSON log file for structured analysis
        json_log_file = self.log_dir / "shrimp_counting.json"
        json_handler = logging.handlers.RotatingFileHandler(
            json_log_file,
            maxBytes=10 * 1024 * 1024,  # 10MB
            backupCount=5,
            encoding='utf-8'
        )
        json_handler.setLevel(self.log_level)
        json_formatter = JSONFormatter()
        json_handler.setFormatter(json_formatter)
        self.logger.addHandler(json_handler)
        
        # Error log file for errors only
        error_log_file = self.log_dir / "shrimp_counting_errors.log"
        error_handler = logging.handlers.RotatingFileHandler(
            error_log_file,
            maxBytes=5 * 1024 * 1024,  # 5MB
            backupCount=3,
            encoding='utf-8'
        )
        error_handler.setLevel(logging.ERROR)
        error_formatter = ShrimpCountingFormatter(self.service_name)
        error_handler.setFormatter(error_formatter)
        self.logger.addHandler(error_handler)
    
    def get_logger(self, name: Optional[str] = None) -> logging.Logger:
        """
        Get a logger instance.
        
        Args:
            name: Logger name (defaults to calling module name)
        
        Returns:
            Logger instance
        """
        if name is None:
            # Get calling module name
            import inspect
            frame = inspect.currentframe().f_back
            module = inspect.getmodule(frame)
            name = module.__name__ if module else 'unknown'
        
        return logging.getLogger(name)
    
    def debug(self, message: str, extra_data: Optional[Dict[str, Any]] = None, **kwargs):
        """Log debug message."""
        self._log_with_extra(logging.DEBUG, message, extra_data, **kwargs)
    
    def info(self, message: str, extra_data: Optional[Dict[str, Any]] = None, **kwargs):
        """Log info message."""
        self._log_with_extra(logging.INFO, message, extra_data, **kwargs)
    
    def warning(self, message: str, extra_data: Optional[Dict[str, Any]] = None, **kwargs):
        """Log warning message."""
        self._log_with_extra(logging.WARNING, message, extra_data, **kwargs)
    
    def error(self, message: str, extra_data: Optional[Dict[str, Any]] = None, exc_info: bool = True, **kwargs):
        """Log error message."""
        self._log_with_extra(logging.ERROR, message, extra_data, exc_info=exc_info, **kwargs)
    
    def critical(self, message: str, extra_data: Optional[Dict[str, Any]] = None, exc_info: bool = True, **kwargs):
        """Log critical message."""
        self._log_with_extra(logging.CRITICAL, message, extra_data, exc_info=exc_info, **kwargs)
    
    def _log_with_extra(self, level: int, message: str, extra_data: Optional[Dict[str, Any]] = None, **kwargs):
        """
        Log message with extra data.
        
        Args:
            level: Log level
            message: Log message
            extra_data: Additional structured data
            **kwargs: Additional log record attributes
        """
        logger = self.get_logger()
        
        # Create extra data dict
        extra = {}
        if extra_data:
            extra['extra_data'] = extra_data
        extra.update(kwargs)
        
        # Log the message
        logger.log(level, message, extra=extra)
    
    @contextmanager
    def performance_timer(self, operation_name: str, extra_data: Optional[Dict[str, Any]] = None):
        """
        Context manager for timing operations.
        
        Args:
            operation_name: Name of the operation being timed
            extra_data: Additional data to log
        
        Yields:
            None
        """
        start_time = datetime.utcnow()
        self.info(f"Starting {operation_name}", extra_data=extra_data)
        
        try:
            yield
        except Exception as e:
            duration = (datetime.utcnow() - start_time).total_seconds()
            error_data = {
                'operation': operation_name,
                'duration_seconds': duration,
                'error': str(e),
                **(extra_data or {})
            }
            self.error(f"Failed {operation_name} after {duration:.2f}s", extra_data=error_data)
            raise
        else:
            duration = (datetime.utcnow() - start_time).total_seconds()
            success_data = {
                'operation': operation_name,
                'duration_seconds': duration,
                **(extra_data or {})
            }
            self.info(f"Completed {operation_name} in {duration:.2f}s", extra_data=success_data)
    
    def log_api_request(self, method: str, url: str, status_code: int, response_time: float, 
                       user_agent: Optional[str] = None, client_ip: Optional[str] = None):
        """
        Log API request details.
        
        Args:
            method: HTTP method
            url: Request URL
            status_code: HTTP status code
            response_time: Response time in seconds
            user_agent: User agent string
            client_ip: Client IP address
        """
        request_data = {
            'method': method,
            'url': url,
            'status_code': status_code,
            'response_time_seconds': response_time,
            'user_agent': user_agent,
            'client_ip': client_ip
        }
        
        level = logging.INFO if status_code < 400 else logging.WARNING if status_code < 500 else logging.ERROR
        message = f"API {method} {url} - {status_code} ({response_time:.3f}s)"
        
        self._log_with_extra(level, message, extra_data=request_data)
    
    def log_model_inference(self, model_name: str, input_shape: tuple, 
                           inference_time: float, confidence_scores: Optional[list] = None):
        """
        Log model inference details.
        
        Args:
            model_name: Name of the model
            input_shape: Input tensor shape
            inference_time: Inference time in seconds
            confidence_scores: List of confidence scores
        """
        inference_data = {
            'model_name': model_name,
            'input_shape': input_shape,
            'inference_time_seconds': inference_time,
            'confidence_scores': confidence_scores
        }
        
        message = f"Model {model_name} inference completed in {inference_time:.3f}s"
        self.info(message, extra_data=inference_data)
    
    def log_counting_result(self, job_id: str, shrimp_count: int, frames_processed: int,
                           processing_time: float, accuracy_metrics: Optional[Dict[str, float]] = None):
        """
        Log shrimp counting results.
        
        Args:
            job_id: Job identifier
            shrimp_count: Total shrimp count
            frames_processed: Number of frames processed
            processing_time: Total processing time in seconds
            accuracy_metrics: Accuracy metrics dictionary
        """
        result_data = {
            'job_id': job_id,
            'shrimp_count': shrimp_count,
            'frames_processed': frames_processed,
            'processing_time_seconds': processing_time,
            'accuracy_metrics': accuracy_metrics or {}
        }
        
        message = f"Job {job_id}: {shrimp_count} shrimp counted in {processing_time:.2f}s ({frames_processed} frames)"
        self.info(message, extra_data=result_data)
    
    def log_error_details(self, error_type: str, error_message: str, 
                         context: Optional[str] = None, stack_trace: Optional[str] = None):
        """
        Log detailed error information.
        
        Args:
            error_type: Type of error
            error_message: Error message
            context: Context where error occurred
            stack_trace: Stack trace string
        """
        error_data = {
            'error_type': error_type,
            'error_message': error_message,
            'context': context,
            'stack_trace': stack_trace
        }
        
        message = f"Error: {error_type} - {error_message}"
        self.error(message, extra_data=error_data)
    
    def get_log_stats(self) -> Dict[str, Any]:
        """Get logging statistics."""
        return {
            'log_level': logging.getLevelName(self.log_level),
            'log_directory': str(self.log_dir),
            'handlers': len(self.logger.handlers),
            'service_name': self.service_name
        }


# Global logger instance
_shrimp_logger = ShrimpCountingLogger()


def get_logger(name: Optional[str] = None) -> logging.Logger:
    """
    Get a logger instance.
    
    Args:
        name: Logger name (defaults to calling module name)
    
    Returns:
        Logger instance
    """
    return _shrimp_logger.get_logger(name)


def log_performance(operation_name: str):
    """
    Decorator for logging function performance.
    
    Args:
        operation_name: Name of the operation
    
    Returns:
        Decorated function
    """
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            with _shrimp_logger.performance_timer(operation_name):
                return func(*args, **kwargs)
        return wrapper
    return decorator


def log_api_request():
    """
    Decorator for logging API requests.
    
    Returns:
        Decorated function
    """
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            start_time = datetime.utcnow()
            try:
                result = func(*args, **kwargs)
                duration = (datetime.utcnow() - start_time).total_seconds()
                _shrimp_logger.info(f"API request completed: {func.__name__} in {duration:.3f}s")
                return result
            except Exception as e:
                duration = (datetime.utcnow() - start_time).total_seconds()
                _shrimp_logger.error(f"API request failed: {func.__name__} after {duration:.3f}s - {str(e)}")
                raise
        return wrapper
    return decorator


def setup_logging():
    """Setup logging configuration."""
    return _shrimp_logger


def get_log_stats() -> Dict[str, Any]:
    """Get logging statistics."""
    return _shrimp_logger.get_log_stats()


# Performance tracking utilities
class PerformanceTracker:
    """Track performance metrics across the application."""
    
    def __init__(self):
        self.metrics = {}
    
    def start_timer(self, operation: str) -> str:
        """Start timing an operation."""
        timer_id = f"{operation}_{datetime.utcnow().timestamp()}"
        self.metrics[timer_id] = {
            'operation': operation,
            'start_time': datetime.utcnow(),
            'end_time': None,
            'duration': None
        }
        return timer_id
    
    def end_timer(self, timer_id: str, extra_data: Optional[Dict[str, Any]] = None) -> float:
        """End timing and return duration."""
        if timer_id not in self.metrics:
            return 0.0
        
        metric = self.metrics[timer_id]
        metric['end_time'] = datetime.utcnow()
        metric['duration'] = (metric['end_time'] - metric['start_time']).total_seconds()
        
        # Log the completion
        operation_name = metric['operation']
        duration = metric['duration']
        
        log_data = {
            'operation': operation_name,
            'duration_seconds': duration,
            **(extra_data or {})
        }
        
        if duration > 10.0:  # Log slow operations as warnings
            _shrimp_logger.warning(f"Slow operation: {operation_name} took {duration:.2f}s", extra_data=log_data)
        else:
            _shrimp_logger.info(f"Operation completed: {operation_name} in {duration:.2f}s", extra_data=log_data)
        
        return duration
    
    def get_metrics(self) -> Dict[str, Any]:
        """Get all performance metrics."""
        return self.metrics.copy()


# Global performance tracker
performance_tracker = PerformanceTracker()


def track_performance(operation: str):
    """
    Decorator for tracking function performance.
    
    Args:
        operation: Name of the operation
    
    Returns:
        Decorated function
    """
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            timer_id = performance_tracker.start_timer(operation)
            try:
                result = func(*args, **kwargs)
                performance_tracker.end_timer(timer_id)
                return result
            except Exception as e:
                performance_tracker.end_timer(timer_id, {'error': str(e)})
                raise
        return wrapper
    return decorator