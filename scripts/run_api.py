#!/usr/bin/env python3
"""
Script to run the shrimp counting API server.

This script provides a command-line interface to start the Flask API server
with configurable options for host, port, and debug mode.
"""

import os
import sys
import logging
import argparse
from pathlib import Path

# Add the project root to Python path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from api import create_app
from core.logging import setup_logging
from core.config import config

# Setup logging
setup_logging()

logger = logging.getLogger(__name__)


def main():
    """Main entry point for running the API server."""
    parser = argparse.ArgumentParser(description='Run the Shrimp Counting API server')
    
    parser.add_argument(
        '--host',
        default=config.api.host,
        help=f'Host to bind the server to (default: {config.api.host})'
    )
    
    parser.add_argument(
        '--port',
        type=int,
        default=config.api.port,
        help=f'Port to bind the server to (default: {config.api.port})'
    )
    
    parser.add_argument(
        '--debug',
        action='store_true',
        help='Enable debug mode'
    )
    
    parser.add_argument(
        '--reload',
        action='store_true',
        help='Enable auto-reload on code changes'
    )
    
    args = parser.parse_args()
    
    try:
        # Create Flask application
        app = create_app()
        
        # Log startup information
        logger.info(f"Starting Shrimp Counting API server")
        logger.info(f"Host: {args.host}")
        logger.info(f"Port: {args.port}")
        logger.info(f"Debug: {args.debug}")
        logger.info(f"Auto-reload: {args.reload}")
        
        # Run the server
        app.run(
            host=args.host,
            port=args.port,
            debug=args.debug,
            use_reloader=args.reload and args.debug
        )
        
    except KeyboardInterrupt:
        logger.info("Server shutdown requested by user")
    except Exception as e:
        logger.error(f"Failed to start server: {e}")
        sys.exit(1)


if __name__ == '__main__':
    main()