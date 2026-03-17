"""
Centralized logging configuration for the shrimp counting system.

This module provides structured logging with different levels for development
and production environments, including file rotation and JSON formatting.
"""

import logging
import logging.config
import sys
from pathlib import Path
from typing import Dict, Any, Optional
import json

from core.config import config


class JSONFormatter(logging.Formatter):
    """Custom JSON formatter for structured logging."""
    
    def format(self, record: logging.LogRecord) -> str:
        """Format log record as JSON."""
        log_entry = {
            'timestamp': self.formatTime(record, self.datefmt),
            'level': record.levelname,
            'logger': record.name,
            'message': record.getMessage(),
            'module': record.module,
            'function': record.funcName,
            'line': record.lineno,
        }
        
        # Add extra fields if present
        if hasattr(record, 'job_id'):
            log_entry['job_id'] = record.job_id
        if hasattr(record, 'video_id'):
            log_entry['video_id'] = record.video_id
        if hasattr(record, 'shrimp_count'):
            log_entry['shrimp_count'] = record.shrimp_count
        
        # Add exception info if present
        if record.exc_info:
            log_entry['exception'] = self.formatException(record.exc_info)
        
        # Add stack info if present
        if record.stack_info:
            log_entry['stack_info'] = self.formatStack(record.stack_info)
        
        return json.dumps(log_entry)


def get_logging_config() -> Dict[str, Any]:
    """Get logging configuration based on environment."""
    
    # Create logs directory
    logs_dir = Path("./logs")
    logs_dir.mkdir(exist_ok=True)
    
    # Base handlers
    handlers = {
        'console': {
            'class': 'logging.StreamHandler',
            'level': 'INFO' if config.environment == 'production' else 'DEBUG',
            'stream': sys.stdout,
            'formatter': 'json' if config.environment == 'production' else 'detailed',
        }
    }
    
    # Add file handlers for production
    if config.environment == 'production':
        handlers.update({
            'file_info': {
                'class': 'logging.handlers.RotatingFileHandler',
                'level': 'INFO',
                'filename': logs_dir / 'app.log',
                'maxBytes': 10485760,  # 10MB
                'backupCount': 5,
                'formatter': 'json',
            },
            'file_error': {
                'class': 'logging.handlers.RotatingFileHandler',
                'level': 'ERROR',
                'filename': logs_dir / 'error.log',
                'maxBytes': 10485760,  # 10MB
                'backupCount': 5,
                'formatter': 'json',
            },
            'file_debug': {
                'class': 'logging.handlers.RotatingFileHandler',
                'level': 'DEBUG',
                'filename': logs_dir / 'debug.log',
                'maxBytes': 10485760,  # 10MB
                'backupCount': 3,
                'formatter': 'json',
            }
        })
    
    # Formatters
    formatters = {
        'detailed': {
            'format': '%(asctime)s - %(name)s - %(levelname)s - %(module)s:%(funcName)s:%(lineno)d - %(message)s'
        },
        'json': {
            '()': JSONFormatter,
            'datefmt': '%Y-%m-%d %H:%M:%S',
        }
    }
    
    # Loggers configuration
    loggers = {
        'shrimp_counting': {
            'level': 'DEBUG',
            'handlers': ['console'],
            'propagate': False,
        },
        'uvicorn': {
            'level': 'INFO',
            'handlers': ['console'],
            'propagate': False,
        },
        'uvicorn.error': {
            'level': 'INFO',
            'handlers': ['console'],
            'propagate': False,
        },
        'uvicorn.access': {
            'level': 'WARNING',
            'handlers': ['console'],
            'propagate': False,
        },
        'celery': {
            'level': 'INFO',
            'handlers': ['console'],
            'propagate': False,
        },
        'celery.task': {
            'level': 'INFO',
            'handlers': ['console'],
            'propagate': False,
        },
        'yolov8': {
            'level': 'WARNING',
            'handlers': ['console'],
            'propagate': False,
        },
        'bytetrack': {
            'level': 'WARNING',
            'handlers': ['console'],
            'propagate': False,
        }
    }
    
    # Update handlers for production
    if config.environment == 'production':
        loggers['shrimp_counting']['handlers'] = ['console', 'file_info', 'file_error', 'file_debug']
    
    return {
        'version': 1,
        'disable_existing_loggers': False,
        'formatters': formatters,
        'handlers': handlers,
        'loggers': loggers,
        'root': {
            'level': 'WARNING',
            'handlers': ['console'],
        }
    }


def setup_logging() -> None:
    """Setup logging configuration."""
    logging_config = get_logging_config()
    logging.config.dictConfig(logging_config)


def get_logger(name: str) -> logging.Logger:
    """Get a logger instance with the specified name."""
    return logging.getLogger(f"shrimp_counting.{name}")


# Setup logging on import
setup_logging()

# Create root logger
logger = get_logger(__name__)