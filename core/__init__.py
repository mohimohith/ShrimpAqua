"""
Core module for shrimp counting system.

This module provides configuration management, logging, and constants.
"""

from .config import config
from .logging import get_logger
from .constants import *

__all__ = ['config', 'get_logger'] + [name for name in dir() if not name.startswith('_')]